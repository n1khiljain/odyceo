"""
Script 5: Train behavioral cloning policy.

Usage:
  cd battery-rl
  python scripts/05_train_bc.py

Outputs:
  models/bc_policy.pt          — trained policy weights
  runs/bc/                     — TensorBoard logs
  data/processed/bc_val_plot.png
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("05_train_bc")

import numpy as np
import torch


def main():
    import yaml
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data.align import load_split
    from src.env.battery import BatteryConfig
    from src.env.battery_env import BatteryEnv
    from src.forecasting.error_model import load_residuals
    from src.policies.bc import build_bc_dataset, train_bc, load_bc_policy, _process_day
    from src.oracle.milp import solve_oracle

    with open("configs/bc.yaml") as f:
        bc_cfg = yaml.safe_load(f)

    # ── Load data ─────────────────────────────────────────────────────────────
    df_full  = pd.read_parquet("data/processed/merged_15min.parquet")
    df_train = load_split("train")
    df_val   = load_split("val")
    cfg      = BatteryConfig.from_yaml("configs/battery.yaml")
    residuals = load_residuals("data/processed/forecast_residuals.npy")

    train_days = BatteryEnv._static_valid_days(df_train)
    val_days   = BatteryEnv._static_valid_days(df_val)[:60]  # first 60 val days for BC val

    # ── Build / load oracle dataset ───────────────────────────────────────────
    logger.info("Building oracle dataset (train)...")
    obs_train, acts_train = build_bc_dataset(
        df_full, cfg, residuals, train_days,
        cache_path="data/processed/bc_dataset.npz",
    )

    logger.info("Building oracle dataset (val, %d days)...", len(val_days))
    obs_val, acts_val = build_bc_dataset(
        df_full, cfg, residuals, val_days,
        cache_path="data/processed/bc_dataset_val.npz",
    )

    logger.info("Train: %d samples  |  Val: %d samples", len(obs_train), len(obs_val))
    logger.info("Action |a|>0.1 — train: %.1f%%  val: %.1f%%",
                100 * (np.abs(acts_train) > 0.1).mean(),
                100 * (np.abs(acts_val)   > 0.1).mean())

    # ── Train ─────────────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Training BC on %s...", device)

    model = train_bc(
        obs=obs_train, acts=acts_train,
        val_obs=obs_val, val_acts=acts_val,
        hidden=bc_cfg["hidden_dim"],
        lr=bc_cfg["learning_rate"],
        weight_decay=bc_cfg["weight_decay"],
        batch_size=bc_cfg["batch_size"],
        max_epochs=bc_cfg["max_epochs"],
        early_stopping_patience=bc_cfg["early_stopping_patience"],
        action_weight_exponent=bc_cfg["action_weight_exponent"],
        device=device,
        save_path=bc_cfg["model_save_path"],
        log_dir=bc_cfg["tensorboard_log"],
    )

    # ── Evaluate: run BC policy in env on val days, compare revenue to oracle ─
    logger.info("Evaluating BC policy revenue on val days...")
    bc_revenues, oracle_revenues = _eval_revenue(
        model, df_full, df_val, cfg, residuals, n_days=30, device=device
    )

    pct = 100 * np.mean(bc_revenues) / max(np.mean(oracle_revenues), 1e-6)
    logger.info(
        "BC revenue: %.0f EUR/day  |  Oracle: %.0f EUR/day  |  Capture: %.1f%%",
        np.mean(bc_revenues), np.mean(oracle_revenues), pct,
    )
    if pct < 60:
        logger.warning(
            "BC captures only %.1f%% of oracle — check observation construction.", pct
        )

    # ── Diagnostic plot ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"BC Policy  |  Val revenue capture: {pct:.1f}%  |  Val loss: {_bc_val_loss(model, obs_val, acts_val):.5f}")

    axes[0].scatter(acts_val[::10], _bc_predict(model, obs_val[::10], device),
                    s=2, alpha=0.3, color="steelblue")
    mn, mx = acts_val.min(), acts_val.max()
    axes[0].plot([mn, mx], [mn, mx], "r--", lw=1)
    axes[0].set_title("BC pred vs oracle action")
    axes[0].set_xlabel("Oracle action")
    axes[0].set_ylabel("BC prediction")

    axes[1].bar(["BC", "Oracle"], [np.mean(bc_revenues), np.mean(oracle_revenues)],
                color=["steelblue", "darkorange"])
    axes[1].set_title("Mean daily revenue (EUR)")
    axes[1].set_ylabel("EUR/day")

    axes[2].hist(bc_revenues, bins=20, alpha=0.6, color="steelblue", label="BC")
    axes[2].hist(oracle_revenues, bins=20, alpha=0.6, color="darkorange", label="Oracle")
    axes[2].set_title("Revenue distribution (val)")
    axes[2].legend()

    plt.tight_layout()
    out = Path("data/processed/bc_val_plot.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved BC validation plot to %s", out)


def _bc_predict(model, obs: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(obs).to(device)
        return model(x).squeeze(-1).cpu().numpy()


def _bc_val_loss(model, obs_val, acts_val) -> float:
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(obs_val)
        y = torch.from_numpy(acts_val).unsqueeze(1)
        return ((model(x) - y) ** 2).mean().item()


def _eval_revenue(model, df_full, df_val, cfg, residuals, n_days, device):
    """Simulate BC policy and oracle on n_days from val set."""
    from src.env.battery_env import BatteryEnv
    from src.oracle.milp import solve_oracle

    env = BatteryEnv(
        df=df_full, battery_cfg=cfg, residuals=residuals,
        valid_days=BatteryEnv._static_valid_days(df_val)[:n_days],
        terminal_soc_penalty_coef=0.0,
    )

    model.eval()
    bc_revenues, oracle_revenues = [], []
    rng = np.random.default_rng(0)

    for day_idx in range(n_days):
        # BC rollout
        obs, _ = env.reset(seed=day_idx)
        ep_reward = 0.0
        for _ in range(96):
            with torch.no_grad():
                x = torch.from_numpy(obs).unsqueeze(0).to(device)
                a = model(x).squeeze().cpu().numpy()
            obs, r, terminated, _, _ = env.step(np.array([a]))
            ep_reward += r
        bc_revenues.append(ep_reward)

        # Oracle on same day's prices
        real_prices, _ = env.get_episode_prices()
        result = solve_oracle(real_prices, cfg)
        oracle_revenues.append(result["net_revenue"])

        # Re-reset to the same day for a fair comparison
        env.reset(seed=day_idx)

    return np.array(bc_revenues), np.array(oracle_revenues)


if __name__ == "__main__":
    main()
