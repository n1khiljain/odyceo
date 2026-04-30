"""
Gymnasium environment for battery energy storage dispatch.

One episode = one day = 96 MTUs (15-min steps).

Observation vector (221 dims, float32):
  [0]        SoC fraction [0, 1]
  [1:97]     Forecasted prices for next 96 MTUs, normalised by price_std
  [97:121]   Recent realized prices (last 24 MTUs = 6h lookback), normalised
  [121:217]  Forecasted residual demand ratio (RES/Load) for next 96 MTUs
  [217]      sin(2π * hour / 24)
  [218]      cos(2π * hour / 24)
  [219]      sin(2π * day_of_week / 7)
  [220]      cos(2π * day_of_week / 7)

Action: Box(shape=(1,), float32, low=-1, high=1)
  a < 0 → charge at |a| * P_max
  a > 0 → discharge at a * P_max

Reward (per step, EUR):
  r = price_realized * P_dispatch * dt - λ * |P_dispatch| * dt
  + terminal_soc_penalty at final step

Forecast noise: each episode samples noise ε ~ empirical_residuals and adds it
to realized prices to form the forecast observation. This keeps the forecast
correlated with reality (as a real forecaster would be) while retaining errors.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from src.env.battery import Battery, BatteryConfig

logger = logging.getLogger(__name__)

OBS_DIM = 221   # 1 + 96 + 24 + 96 + 4
PRICE_LOOKAHEAD = 96
PRICE_LOOKBACK  = 24


class BatteryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        battery_cfg: BatteryConfig,
        residuals: np.ndarray,
        valid_days: Optional[list] = None,
        price_mean: float = 100.0,
        price_std: float = 60.0,
        terminal_soc_penalty_coef: float = 10.0,
        render_mode: Optional[str] = None,
    ):
        """
        Args:
            df: full merged dataset with UTC DatetimeIndex at 15-min freq
            battery_cfg: BatteryConfig (Megapack params)
            residuals: 1-D array of forecast residuals for noise injection
            valid_days: list of pd.Timestamp (day boundaries, UTC midnight).
                        If None, derived from df.index.
            price_mean, price_std: for normalising price features
            terminal_soc_penalty_coef: μ in terminal penalty μ*(SoC_final - SoC_init)²
        """
        super().__init__()

        self._df = df
        self._cfg = battery_cfg
        self._residuals = residuals
        self._price_mean = price_mean
        self._price_std = max(price_std, 1.0)
        self._terminal_penalty_coef = terminal_soc_penalty_coef

        self._prices   = df["dam_price_eur_mwh"].values.astype(np.float32)
        self._rdr      = (df["res_forecast_mw"] / df["load_forecast_mw"].clip(lower=1.0)
                          ).values.astype(np.float32)
        self._ts_index = df.index  # DatetimeIndex for calendar features

        # Map UTC timestamp → integer row index for O(1) lookup
        self._ts_to_idx = {ts: i for i, ts in enumerate(self._ts_index)}

        if valid_days is None:
            valid_days = self._compute_valid_days()
        self._valid_days = valid_days

        self._battery = Battery(battery_cfg)
        self._rng = np.random.default_rng()

        # Gym spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

        # Episode state (populated on reset)
        self._day_start_idx: int = 0
        self._step_idx: int = 0
        self._episode_noise: np.ndarray = np.zeros(PRICE_LOOKAHEAD, dtype=np.float32)

    # ── Gymnasium API ────────────────────────────────────────────────────────

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        day = self._rng.choice(self._valid_days)
        self._day_start_idx = self._ts_to_idx[day]
        self._step_idx = 0

        soc_init = options.get("soc_init", None) if options else None
        if soc_init is None:
            soc_init = self._cfg.soc_initial
        self._battery.reset(soc=soc_init)

        # Sample per-episode forecast noise: shape (96,)
        # Independent draw for each of the 96 ahead steps
        if len(self._residuals) > 0:
            noise_idx = self._rng.integers(0, len(self._residuals), size=PRICE_LOOKAHEAD)
            self._episode_noise = self._residuals[noise_idx]
        else:
            self._episode_noise = np.zeros(PRICE_LOOKAHEAD, dtype=np.float32)

        obs = self._build_obs()
        return obs, {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        a = float(np.clip(action[0] if hasattr(action, "__len__") else action, -1.0, 1.0))

        global_idx = self._day_start_idx + self._step_idx
        price = self._prices[global_idx]

        reward_raw, p_charge, p_discharge = self._battery.step(a, price)

        self._step_idx += 1
        terminated = self._step_idx >= 96
        truncated = False

        if terminated:
            penalty = self._terminal_penalty_coef * (
                (self._battery.soc - self._cfg.soc_initial) ** 2
            )
            reward_raw -= penalty

        obs = self._build_obs() if not terminated else np.zeros(OBS_DIM, dtype=np.float32)

        info = {
            "soc":       self._battery.soc,
            "p_charge":  p_charge,
            "p_discharge": p_discharge,
            "price":     price,
            "step":      self._step_idx - 1,
        }
        return obs, float(reward_raw), terminated, truncated, info

    # ── Observation construction ──────────────────────────────────────────────

    def _build_obs(self) -> np.ndarray:
        global_idx = self._day_start_idx + self._step_idx
        n = len(self._prices)

        # ── SoC ──────────────────────────────────────────────────────────────
        soc = np.float32(self._battery.soc)

        # ── Forecasted prices (normalized) ───────────────────────────────────
        end = min(global_idx + PRICE_LOOKAHEAD, n)
        ahead_real = self._prices[global_idx:end]
        if len(ahead_real) < PRICE_LOOKAHEAD:
            ahead_real = np.pad(ahead_real, (0, PRICE_LOOKAHEAD - len(ahead_real)),
                                mode="edge")
        # Add forecast noise: noise was sampled for steps relative to day start,
        # offset by current step so remaining noise aligns to remaining horizon
        noise_offset = self._step_idx
        noise = self._episode_noise[noise_offset:noise_offset + PRICE_LOOKAHEAD]
        if len(noise) < PRICE_LOOKAHEAD:
            noise = np.pad(noise, (0, PRICE_LOOKAHEAD - len(noise)))
        price_forecast = (ahead_real + noise) / self._price_std

        # ── Price lookback (normalized) ───────────────────────────────────────
        start_lb = max(global_idx - PRICE_LOOKBACK, 0)
        lookback = self._prices[start_lb:global_idx]
        if len(lookback) < PRICE_LOOKBACK:
            pad = PRICE_LOOKBACK - len(lookback)
            fill = self._prices[start_lb] if len(lookback) > 0 else self._price_mean
            lookback = np.pad(lookback, (pad, 0), mode="constant", constant_values=fill)
        price_lookback = lookback / self._price_std

        # ── Residual demand ratio (RES/Load forecast) ─────────────────────────
        end_rdr = min(global_idx + PRICE_LOOKAHEAD, n)
        rdr = self._rdr[global_idx:end_rdr]
        if len(rdr) < PRICE_LOOKAHEAD:
            rdr = np.pad(rdr, (0, PRICE_LOOKAHEAD - len(rdr)), mode="edge")

        # ── Time encoding ─────────────────────────────────────────────────────
        ts = self._ts_index[global_idx]
        ts_local = ts.tz_convert("Europe/Athens")
        hour_frac = ts_local.hour + ts_local.minute / 60.0
        time_enc = np.array([
            np.sin(2 * np.pi * hour_frac / 24),
            np.cos(2 * np.pi * hour_frac / 24),
            np.sin(2 * np.pi * ts_local.dayofweek / 7),
            np.cos(2 * np.pi * ts_local.dayofweek / 7),
        ], dtype=np.float32)

        obs = np.concatenate([
            [soc],
            price_forecast.astype(np.float32),
            price_lookback.astype(np.float32),
            rdr.astype(np.float32),
            time_enc,
        ])
        return obs.astype(np.float32)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _compute_valid_days(self) -> list:
        """Days where a full 96-step episode is available."""
        all_days = pd.date_range(
            start=self._ts_index.min().normalize(),
            end=(self._ts_index.max() - pd.Timedelta(hours=24)).normalize(),
            freq="D",
            tz="UTC",
        )
        valid = []
        for day in all_days:
            if day in self._ts_to_idx:
                end = day + pd.Timedelta(hours=24) - pd.Timedelta(minutes=15)
                if end in self._ts_to_idx:
                    valid.append(day)
        return valid

    def get_episode_prices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (realized_prices, forecasted_prices) for the current episode day."""
        s = self._day_start_idx
        real = self._prices[s:s + 96]
        noisy = real + self._episode_noise[:96]
        return real, noisy

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_split(
        cls,
        split: str = "train",
        processed_path: str = "data/processed/merged_15min.parquet",
        splits_dir: str = "data/splits",
        battery_yaml: str = "configs/battery.yaml",
        env_yaml: str = "configs/env.yaml",
        residuals_path: str = "data/processed/forecast_residuals.npy",
    ) -> "BatteryEnv":
        """Convenience constructor — loads everything from standard paths."""
        import yaml
        from src.data.align import load_split
        from src.forecasting.error_model import load_residuals

        df_split = load_split(split, processed_path, splits_dir)
        df_full  = pd.read_parquet(processed_path)
        cfg = BatteryConfig.from_yaml(battery_yaml)

        with open(env_yaml) as f:
            env_cfg = yaml.safe_load(f)

        try:
            residuals = load_residuals(residuals_path)
        except FileNotFoundError:
            logger.warning("No residuals file at %s — using zero noise", residuals_path)
            residuals = np.zeros(1000, dtype=np.float32)

        prices_train = df_split["dam_price_eur_mwh"].values
        price_mean = float(prices_train.mean())
        price_std  = float(prices_train.std())

        valid_days = BatteryEnv._static_valid_days(df_split)

        return cls(
            df=df_full,
            battery_cfg=cfg,
            residuals=residuals,
            valid_days=valid_days,
            price_mean=price_mean,
            price_std=price_std,
            terminal_soc_penalty_coef=env_cfg.get("terminal_soc_penalty_coef", 10.0),
        )

    @staticmethod
    def _static_valid_days(df: pd.DataFrame) -> list:
        ts_to_idx = {ts: i for i, ts in enumerate(df.index)}
        all_days = pd.date_range(
            start=df.index.min().normalize(),
            end=(df.index.max() - pd.Timedelta(hours=24)).normalize(),
            freq="D", tz="UTC",
        )
        valid = []
        for day in all_days:
            if day in ts_to_idx:
                end = day + pd.Timedelta(hours=24) - pd.Timedelta(minutes=15)
                if end in ts_to_idx:
                    valid.append(day)
        return valid
