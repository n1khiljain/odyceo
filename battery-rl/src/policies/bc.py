"""
Behavioral Cloning: train a policy to imitate the perfect-foresight MILP oracle.

Dataset construction (per training day):
  1. Fetch realized prices for the day.
  2. Solve oracle MILP → optimal actions a*[t].
  3. Synthesize forecasted prices: p_forecast = p_realized + residual_noise.
  4. Build observation o[t] from forecasted prices, lookback, RDR, SoC, calendar.
  5. Store (o[t], a*[t]) pairs.

Loss: weighted MSE — samples weighted by |a*[t]| so large oracle actions
(the high-leverage charge/discharge decisions) get more gradient.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.env.battery import BatteryConfig
from src.env.battery_env import BatteryEnv, OBS_DIM
from src.oracle.milp import solve_oracle
from src.forecasting.error_model import load_residuals
from src.policies.networks import PolicyNet

logger = logging.getLogger(__name__)


# ── Dataset construction ─────────────────────────────────────────────────────

def build_bc_dataset(
    df: pd.DataFrame,
    battery_cfg: BatteryConfig,
    residuals: np.ndarray,
    valid_days: list,
    n_jobs: int = 1,
    cache_path: str = "data/processed/bc_dataset.npz",
    force_rebuild: bool = False,
) -> tuple:
    """
    Generate (observations, actions) pairs by running the oracle on every training day.

    Returns:
        obs   np.ndarray  shape (N, OBS_DIM)
        acts  np.ndarray  shape (N,)
        where N = len(valid_days) * 96
    """
    cache = Path(cache_path)
    if cache.exists() and not force_rebuild:
        logger.info("Loading BC dataset from cache: %s", cache)
        d = np.load(cache)
        return d["obs"], d["acts"]

    logger.info("Building BC dataset for %d days...", len(valid_days))
    t0 = time.time()

    if n_jobs > 1:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(_process_day)(day, df, battery_cfg, residuals)
            for day in valid_days
        )
    else:
        results = [
            _process_day(day, df, battery_cfg, residuals)
            for i, day in enumerate(valid_days)
            if not (i % 100) or True  # always process
        ]

    # Filter out failed days (infeasible MILP)
    results = [r for r in results if r is not None]
    logger.info(
        "%d / %d days solved successfully (%.1f%%) in %.0fs",
        len(results), len(valid_days),
        100 * len(results) / max(len(valid_days), 1),
        time.time() - t0,
    )

    obs_list  = [r[0] for r in results]
    acts_list = [r[1] for r in results]

    obs  = np.concatenate(obs_list,  axis=0).astype(np.float32)
    acts = np.concatenate(acts_list, axis=0).astype(np.float32)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, obs=obs, acts=acts)
    logger.info("Saved BC dataset to %s  (%d samples)", cache, len(obs))

    return obs, acts


def _process_day(
    day: pd.Timestamp,
    df: pd.DataFrame,
    battery_cfg: BatteryConfig,
    residuals: np.ndarray,
) -> Optional[tuple]:
    """Oracle + observation construction for one day. Returns (obs_96, acts_96) or None."""
    rng = np.random.default_rng(int(day.timestamp()) % (2**31))

    # Realized prices for this day
    day_end = day + pd.Timedelta(hours=24) - pd.Timedelta(minutes=15)
    try:
        prices_real = df.loc[day:day_end, "dam_price_eur_mwh"].values.astype(np.float32)
    except Exception:
        return None
    if len(prices_real) != 96:
        return None

    # Solve oracle
    result = solve_oracle(prices_real, battery_cfg)
    if result["status"] not in ("optimal", "optimal_inaccurate"):
        return None

    oracle_actions = result["action"].astype(np.float32)  # shape (96,)

    # Build env observations using forecasted (noisy) prices
    noise_idx = rng.integers(0, len(residuals), size=96)
    episode_noise = residuals[noise_idx]

    # Construct a temporary env snapshot to generate observations for each step
    obs_list = _build_day_observations(day, df, prices_real, episode_noise, battery_cfg,
                                       result["soc"])

    return np.array(obs_list, dtype=np.float32), oracle_actions


def _build_day_observations(
    day: pd.Timestamp,
    df: pd.DataFrame,
    prices_real: np.ndarray,
    episode_noise: np.ndarray,
    cfg: BatteryConfig,
    oracle_soc: np.ndarray,
) -> list:
    """
    Build the 96 observation vectors for a day, replicating BatteryEnv._build_obs logic.
    Uses oracle SoC trajectory so observations are conditioned on optimal state.
    """
    from src.env.battery_env import PRICE_LOOKAHEAD, PRICE_LOOKBACK

    all_prices  = df["dam_price_eur_mwh"].values.astype(np.float32)
    all_rdr     = (df["res_forecast_mw"] / df["load_forecast_mw"].clip(lower=1.0)
                   ).values.astype(np.float32)
    ts_index    = df.index
    ts_to_idx   = {ts: i for i, ts in enumerate(ts_index)}
    day_start_i = ts_to_idx[day]

    price_mean = float(np.mean(all_prices))
    price_std  = max(float(np.std(all_prices)), 1.0)

    obs_list = []
    for t in range(96):
        global_i = day_start_i + t
        soc = float(oracle_soc[t])  # SoC *before* this step

        # Forecasted prices (realised + noise, normalised)
        end = min(global_i + PRICE_LOOKAHEAD, len(all_prices))
        ahead = all_prices[global_i:end]
        if len(ahead) < PRICE_LOOKAHEAD:
            ahead = np.pad(ahead, (0, PRICE_LOOKAHEAD - len(ahead)), mode="edge")
        noise = episode_noise[t:t + PRICE_LOOKAHEAD]
        if len(noise) < PRICE_LOOKAHEAD:
            noise = np.pad(noise, (0, PRICE_LOOKAHEAD - len(noise)))
        price_fcast = (ahead + noise) / price_std

        # Price lookback
        start_lb = max(global_i - PRICE_LOOKBACK, 0)
        lookback = all_prices[start_lb:global_i]
        if len(lookback) < PRICE_LOOKBACK:
            fill = all_prices[start_lb] if len(lookback) > 0 else price_mean
            lookback = np.pad(lookback, (PRICE_LOOKBACK - len(lookback), 0),
                              mode="constant", constant_values=fill)
        price_lb = lookback / price_std

        # RDR forecast
        end_rdr = min(global_i + PRICE_LOOKAHEAD, len(all_rdr))
        rdr = all_rdr[global_i:end_rdr]
        if len(rdr) < PRICE_LOOKAHEAD:
            rdr = np.pad(rdr, (0, PRICE_LOOKAHEAD - len(rdr)), mode="edge")

        # Time features
        ts_local = ts_index[global_i].tz_convert("Europe/Athens")
        hour_frac = ts_local.hour + ts_local.minute / 60.0
        time_enc = np.array([
            np.sin(2 * np.pi * hour_frac / 24),
            np.cos(2 * np.pi * hour_frac / 24),
            np.sin(2 * np.pi * ts_local.dayofweek / 7),
            np.cos(2 * np.pi * ts_local.dayofweek / 7),
        ], dtype=np.float32)

        obs = np.concatenate([[soc], price_fcast, price_lb, rdr, time_enc])
        obs_list.append(obs)

    return obs_list


# ── Training ──────────────────────────────────────────────────────────────────

def train_bc(
    obs: np.ndarray,
    acts: np.ndarray,
    val_obs: Optional[np.ndarray] = None,
    val_acts: Optional[np.ndarray] = None,
    hidden: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    batch_size: int = 512,
    max_epochs: int = 50,
    early_stopping_patience: int = 7,
    action_weight_exponent: float = 1.0,
    device: str = "cpu",
    save_path: str = "models/bc_policy.pt",
    log_dir: str = "runs/bc",
) -> PolicyNet:
    """
    Train BC policy via weighted MSE against oracle actions.

    Sample weights ∝ |a*|^action_weight_exponent so large (high-leverage) actions
    get proportionally more gradient — avoids the pitfall of imitating average behavior.
    """
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir)
    except ImportError:
        writer = None

    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    logger.info("Training BC on %s  (%d samples)", device, len(obs))

    # Sample weights
    weights = (np.abs(acts) ** action_weight_exponent).astype(np.float32)
    weights = np.clip(weights, 0.4, None)  # floor keeps idle steps in the gradient signal

    X = torch.from_numpy(obs).to(device)
    y = torch.from_numpy(acts).unsqueeze(1).to(device)
    w = torch.from_numpy(weights).unsqueeze(1).to(device)

    dataset = TensorDataset(X, y, w)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model = PolicyNet(obs_dim=OBS_DIM, hidden=hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_val_loss = float("inf")
    patience_ctr  = 0
    best_state    = None

    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0
        for xb, yb, wb in loader:
            pred = model(xb)
            loss = (wb * (pred - yb) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(obs)
        scheduler.step()

        # Validation
        val_loss = _eval_bc(model, val_obs, val_acts, device) if val_obs is not None else train_loss
        if writer:
            writer.add_scalar("bc/train_loss", train_loss, epoch)
            writer.add_scalar("bc/val_loss",   val_loss,   epoch)

        if epoch % 5 == 0:
            logger.info("Epoch %3d  train=%.5f  val=%.5f", epoch, train_loss, val_loss)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= early_stopping_patience:
                logger.info("Early stopping at epoch %d (best val=%.5f)", epoch, best_val_loss)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "obs_dim": OBS_DIM, "hidden": hidden},
               save_path)
    logger.info("Saved BC policy to %s  (val_loss=%.5f)", save_path, best_val_loss)

    if writer:
        writer.close()
    return model


def _eval_bc(
    model: PolicyNet,
    obs: np.ndarray,
    acts: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    X = torch.from_numpy(obs).to(device)
    y = torch.from_numpy(acts).unsqueeze(1).to(device)
    with torch.no_grad():
        pred = model(X)
        loss = ((pred - y) ** 2).mean().item()
    return loss


def load_bc_policy(path: str, device: str = "cpu") -> PolicyNet:
    d = torch.load(path, map_location=device)
    model = PolicyNet(obs_dim=d["obs_dim"], hidden=d.get("hidden", 256))
    model.load_state_dict(d["state_dict"])
    model.eval()
    return model
