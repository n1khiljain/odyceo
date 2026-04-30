"""
Load TTF natural gas and EUA carbon prices from manually-exported CSVs.

Expected files (daily resolution, any date range):
  data/raw/ttf_prices.csv   — columns: Date, Price  (EUR/MWh)
  data/raw/eua_prices.csv   — columns: Date, Price  (EUR/tonne)

How to get them:
  TTF: https://www.investing.com/commodities/dutch-ttf-gas-c1-futures-historical-data
       Download → select date range 2022-01-01 to today → Export CSV
  EUA: https://www.investing.com/commodities/carbon-emissions-historical-data
       Same process.

Both are front-month futures prices. Daily resolution is fine — forward-filled to 15-min.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _make_synthetic_fuel(index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Synthetic TTF and EUA prices when CSV files are not yet available.

    TTF: ~30–80 EUR/MWh with 2022 energy crisis peak, falling in 2023-2025.
    EUA: ~55–100 EUR/tonne rising trend with 2024 correction.
    Replace with real data before final evaluation.
    """
    logger.warning(
        "TTF/EUA CSVs not found — using synthetic fuel prices. "
        "Export real data from investing.com (see module docstring)."
    )

    rng = np.random.default_rng(42)
    days = pd.date_range(index.min().date().isoformat(), index.max().date().isoformat(), freq="D")
    n = len(days)
    t = np.arange(n)

    # TTF: spike in 2022, mean-revert
    ttf_base = 80 * np.exp(-t / 500) + 35 * (1 - np.exp(-t / 500))
    ttf = np.clip(ttf_base + rng.normal(0, 5, n), 10, 200)

    # EUA: gradual rise 2022→2024, correction 2025
    eua_base = 60 + 30 * np.sin(np.pi * t / (n * 0.7))
    eua = np.clip(eua_base + rng.normal(0, 3, n), 40, 110)

    daily_df = pd.DataFrame(
        {"ttf_eur_mwh": ttf, "eua_eur_t": eua},
        index=pd.DatetimeIndex(days, tz="UTC"),
    )

    result = daily_df.reindex(index, method="ffill")
    return result.ffill().bfill()


def _load_csv(path: Path, column_name: str) -> Optional[pd.Series]:
    """Load a fuel price CSV exported from investing.com."""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        # investing.com exports: "Date","Price","Open","High","Low","Change %"
        date_col = next((c for c in df.columns if "date" in c.lower()), None)
        price_col = next((c for c in df.columns if "price" in c.lower()), None)
        if date_col is None or price_col is None:
            logger.error("Unexpected CSV format in %s. Expected 'Date' and 'Price' columns.", path)
            return None

        df[date_col] = pd.to_datetime(df[date_col], dayfirst=False, errors="coerce")
        df = df.dropna(subset=[date_col])
        df = df.set_index(date_col).sort_index()
        df.index = df.index.tz_localize("UTC")

        # investing.com uses commas in numbers like "1,234.56"
        series = (
            df[price_col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .astype(float)
        )
        series.name = column_name
        logger.info("Loaded %s from %s (%d days)", column_name, path, len(series))
        return series
    except Exception as e:
        logger.error("Failed to parse %s: %s", path, e)
        return None


def load_gas_carbon_15min(
    start: str = "2022-01-01",
    end: str = "2026-04-30",
    ttf_csv: str = "data/raw/ttf_prices.csv",
    eua_csv: str = "data/raw/eua_prices.csv",
    cache_path: str = "data/raw/gas_carbon_raw.parquet",
) -> pd.DataFrame:
    """
    Load TTF and EUA prices at 15-min UTC resolution (forward-filled from daily).
    """
    cache = Path(cache_path)
    if cache.exists():
        logger.info("Loading gas/carbon from cache: %s", cache)
        return pd.read_parquet(cache)

    idx_15min = pd.date_range(start=start, end=end, freq="15min", tz="UTC", inclusive="left")

    ttf = _load_csv(Path(ttf_csv), "ttf_eur_mwh")
    eua = _load_csv(Path(eua_csv), "eua_eur_t")

    if ttf is None or eua is None:
        result = _make_synthetic_fuel(idx_15min)
    else:
        daily_idx = pd.date_range(start=start, end=end, freq="D", tz="UTC")
        daily_df = pd.DataFrame({"ttf_eur_mwh": ttf, "eua_eur_t": eua})
        daily_df = daily_df.reindex(daily_idx).ffill().bfill()
        result = daily_df.reindex(idx_15min, method="ffill")

    cache.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(cache)
    logger.info("Saved gas/carbon data to %s (%d rows)", cache, len(result))

    return result
