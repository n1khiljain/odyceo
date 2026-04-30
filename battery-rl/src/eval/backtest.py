"""
Run any policy over a set of days and return per-day revenue + trajectories.

A "policy" is any callable:  obs (np.ndarray, shape OBS_DIM) → action (float in [-1,1])
"""

import logging
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from src.env.battery import Battery, BatteryConfig
from src.env.battery_env import BatteryEnv

logger = logging.getLogger(__name__)


def run_policy_backtest(
    policy_fn: Callable[[np.ndarray], float],
    df_full: pd.DataFrame,
    battery_cfg: BatteryConfig,
    residuals: np.ndarray,
    days: List[pd.Timestamp],
    deterministic: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Roll a policy out over every day in `days` using the BatteryEnv.

    Returns a DataFrame indexed by day with columns:
      revenue, soc_final, n_steps, day
    """
    env = BatteryEnv(
        df=df_full,
        battery_cfg=battery_cfg,
        residuals=residuals,
        valid_days=days,
        terminal_soc_penalty_coef=0.0,  # raw revenue only
    )

    records = []
    for i, day in enumerate(days):
        # Force the env to start on this specific day
        env._valid_days = [day]
        obs, _ = env.reset(seed=seed + i)
        ep_reward = 0.0
        for _ in range(96):
            action = policy_fn(obs)
            a = np.array([action], dtype=np.float32)
            obs, r, terminated, _, info = env.step(a)
            ep_reward += r

        records.append({
            "day":       day,
            "revenue":   ep_reward,
            "soc_final": info["soc"],
        })

    return pd.DataFrame(records).set_index("day")


def load_or_run_backtest(
    policy_fn: Callable,
    policy_name: str,
    df_full: pd.DataFrame,
    cfg: BatteryConfig,
    residuals: np.ndarray,
    days: List[pd.Timestamp],
    cache_dir: str = "data/processed/backtest",
    force: bool = False,
) -> pd.DataFrame:
    """Cache-aware wrapper around run_policy_backtest."""
    cache = Path(cache_dir) / f"{policy_name}.parquet"
    if cache.exists() and not force:
        logger.info("Loading %s backtest from cache", policy_name)
        return pd.read_parquet(cache)

    logger.info("Running %s backtest over %d days...", policy_name, len(days))
    df = run_policy_backtest(policy_fn, df_full, cfg, residuals, days)

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    logger.info("Saved %s backtest to %s", policy_name, cache)
    return df
