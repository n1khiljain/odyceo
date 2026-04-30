"""
Two MILP baselines:
  perfect_milp  — realized prices (upper bound, unachievable in deployment)
  forecast_milp — LightGBM point-forecast prices executed against realized prices
"""

import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.env.battery import Battery, BatteryConfig
from src.oracle.milp import solve_oracle

logger = logging.getLogger(__name__)


def run_perfect_milp(
    df: pd.DataFrame,
    cfg: BatteryConfig,
    days: List[pd.Timestamp],
    cache_dir: str = "data/processed/backtest",
    force: bool = False,
) -> pd.DataFrame:
    """Oracle MILP on realized prices — the unachievable upper bound."""
    cache = Path(cache_dir) / "perfect_milp.parquet"
    if cache.exists() and not force:
        logger.info("Loading perfect_milp from cache")
        return pd.read_parquet(cache)

    records = []
    for i, day in enumerate(days):
        prices = _day_prices(df, day)
        if prices is None:
            continue
        result = solve_oracle(prices, cfg)
        if result["status"] not in ("optimal", "optimal_inaccurate"):
            logger.warning("Oracle infeasible on %s (%s)", day.date(), result["status"])
            continue

        # Simulate against realized prices (same as oracle since it has perfect foresight)
        bat = Battery(cfg)
        sim = bat.simulate_schedule(result["charge"], result["discharge"], prices)
        records.append({
            "day":             day,
            "revenue":         sim["net_revenue"],
            "soc_final":       float(result["soc"][-1]),
            "throughput_mwh":  sim["total_throughput"],
        })
        if (i + 1) % 50 == 0:
            logger.info("  perfect_milp: %d/%d days", i + 1, len(days))

    result_df = pd.DataFrame(records).set_index("day")
    cache.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_parquet(cache)
    logger.info("Saved perfect_milp backtest (%d days)", len(result_df))
    return result_df


def run_forecast_milp(
    df_full: pd.DataFrame,
    cfg: BatteryConfig,
    days: List[pd.Timestamp],
    forecaster,
    cache_dir: str = "data/processed/backtest",
    force: bool = False,
) -> pd.DataFrame:
    """
    Forecast-MILP baseline: solve MILP on point forecasts, execute against realized prices.
    This is what most teams submit.
    """
    cache = Path(cache_dir) / "forecast_milp.parquet"
    if cache.exists() and not force:
        logger.info("Loading forecast_milp from cache")
        return pd.read_parquet(cache)

    records = []
    for i, day in enumerate(days):
        prices_real = _day_prices(df_full, day)
        if prices_real is None:
            continue

        t_obs = day - pd.Timedelta(minutes=15)
        prices_fc = forecaster.predict(t_obs, horizon_steps=96)

        # Solve on forecasted prices
        plan = solve_oracle(prices_fc, cfg)
        if plan["status"] not in ("optimal", "optimal_inaccurate"):
            continue

        # Execute against realized prices
        bat = Battery(cfg)
        sim = bat.simulate_schedule(plan["charge"], plan["discharge"], prices_real)
        records.append({
            "day":             day,
            "revenue":         sim["net_revenue"],
            "soc_final":       float(plan["soc"][-1]),
            "throughput_mwh":  sim["total_throughput"],
        })
        if (i + 1) % 50 == 0:
            logger.info("  forecast_milp: %d/%d days", i + 1, len(days))

    result_df = pd.DataFrame(records).set_index("day")
    cache.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_parquet(cache)
    logger.info("Saved forecast_milp backtest (%d days)", len(result_df))
    return result_df


def _day_prices(df: pd.DataFrame, day: pd.Timestamp):
    day_end = day + pd.Timedelta(hours=24) - pd.Timedelta(minutes=15)
    try:
        p = df.loc[day:day_end, "dam_price_eur_mwh"].values.astype(np.float32)
        return p if len(p) == 96 else None
    except Exception:
        return None
