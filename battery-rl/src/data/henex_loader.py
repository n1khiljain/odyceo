"""
Pull Greek Day-Ahead Market prices.

Primary source: ENTSO-E Transparency Platform (entsoe-py library).
HEnEx direct scraping is an alternative; ENTSO-E mirrors the same data with a clean API.

Setup: set ENTSOE_API_KEY in .env
  Register at https://transparency.entsoe.eu/ → My Account → Security Token
  (Approval takes ~1 business day)

Without the key: synthetic prices are generated so the full pipeline can run.
Replace with real data before final evaluation.
"""

import os
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

GREECE_DOMAIN = "10YGR-HTSO-----Y"
MTU_15MIN_START = pd.Timestamp("2025-10-01", tz="UTC")


def _make_synthetic_dam_prices(index: pd.DatetimeIndex) -> pd.Series:
    """
    Synthetic Greek DAM prices calibrated to historical patterns.

    Key features:
    - 2022 energy-crisis spike (~150–250 EUR/MWh)
    - Normalization in 2023–2025 (~80–120 EUR/MWh)
    - Diurnal pattern: peak at 13:00 and 20:00 EET
    - Negative prices during summer midday (RES curtailment)
    - Winter demand peaks
    """
    logger.warning(
        "No ENTSO-E API key — using synthetic DAM prices. "
        "Set ENTSOE_API_KEY in .env and re-run 01_download_data.py for real data."
    )

    rng = np.random.default_rng(42)
    n = len(index)
    hours_utc = np.array([ts.hour + ts.minute / 60.0 for ts in index])
    hours_eet = (hours_utc + 2) % 24  # approximate EET (ignoring DST for synthetic)
    day_of_year = np.array([ts.timetuple().tm_yday for ts in index])
    year_frac = np.array([(ts.year - 2022) + ts.timetuple().tm_yday / 365 for ts in index])

    # Long-run level: energy crisis peak in 2022, normalisation 2023+
    base_level = 180 * np.exp(-year_frac / 1.5) + 90 * (1 - np.exp(-year_frac / 1.5))

    # Seasonal: higher in winter (Jan/Feb, Dec)
    seasonal = 1.0 + 0.15 * np.cos(2 * np.pi * (day_of_year - 15) / 365)

    # Diurnal: two humps at ~13:00 and ~20:00 EET
    diurnal = (
        1.0
        + 0.25 * np.exp(-((hours_eet - 13) ** 2) / 6)
        + 0.20 * np.exp(-((hours_eet - 20) ** 2) / 4)
        - 0.15 * np.exp(-((hours_eet - 3) ** 2) / 8)   # overnight trough
    )

    # Summer midday negative price events (solar curtailment)
    summer = np.clip(np.cos(2 * np.pi * (day_of_year - 172) / 365), 0, None)
    solar_dip = -80 * summer * np.maximum(0, np.exp(-((hours_eet - 13) ** 2) / 3) - 0.7)

    prices = base_level * seasonal * diurnal + solar_dip
    noise = rng.normal(0, 12, n)
    prices = prices + noise

    series = pd.Series(prices, index=index, name="dam_price_eur_mwh")
    return series


def fetch_dam_prices(
    start: str = "2022-01-01",
    end: str = "2026-05-01",
    cache_path: str = "data/raw/dam_prices_raw.parquet",
) -> pd.Series:
    """
    Fetch Greek DAM prices from ENTSO-E.

    Returns a UTC-indexed Series of EUR/MWh prices. Pre-Oct-2025 is hourly;
    post-Oct-2025 is 15-min. Falls back to synthetic data if API key not set.
    """
    cache = Path(cache_path)
    if cache.exists():
        logger.info("Loading DAM prices from cache: %s", cache)
        return pd.read_parquet(cache).squeeze()

    api_key = os.getenv("ENTSOE_API_KEY")
    if not api_key:
        logger.warning("ENTSOE_API_KEY not set — generating synthetic DAM prices.")
        idx = pd.date_range(start=start, end=end, freq="h", tz="UTC", inclusive="left")
        prices = _make_synthetic_dam_prices(idx)
        cache.parent.mkdir(parents=True, exist_ok=True)
        prices.to_frame(name="dam_price_eur_mwh").to_parquet(cache)
        return prices

    try:
        from entsoe import EntsoePandasClient
    except ImportError:
        raise ImportError("pip install entsoe-py")

    client = EntsoePandasClient(api_key=api_key)
    start_ts = pd.Timestamp(start, tz="Europe/Athens")
    end_ts   = pd.Timestamp(end,   tz="Europe/Athens")

    logger.info("Fetching DAM prices from ENTSO-E: %s → %s", start_ts.date(), end_ts.date())
    prices = client.query_day_ahead_prices(GREECE_DOMAIN, start=start_ts, end=end_ts)
    prices = prices.tz_convert("UTC")
    prices.name = "dam_price_eur_mwh"

    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_frame(name="dam_price_eur_mwh").to_parquet(cache)
    logger.info("Saved raw DAM prices to %s (%d rows)", cache, len(prices))

    return prices


def resample_to_15min(prices: pd.Series) -> pd.Series:
    """
    Upsample hourly prices to 15-min by forward-filling (pre-Oct-2025 data).
    Post-Oct-2025 data that's already 15-min is passed through unchanged.
    """
    idx_15min = pd.date_range(
        start=prices.index.min().floor("15min"),
        end=prices.index.max().ceil("15min"),
        freq="15min",
        tz="UTC",
    )
    resampled = prices.reindex(idx_15min).ffill()
    return resampled


def load_dam_prices_15min(
    start: str = "2022-01-01",
    end: str = "2026-04-30",
    cache_path: str = "data/raw/dam_prices_raw.parquet",
) -> pd.Series:
    """Load and upsample DAM prices to 15-min UTC index."""
    prices = fetch_dam_prices(start=start, end=end, cache_path=cache_path)
    prices_15min = resample_to_15min(prices)
    prices_15min.name = "dam_price_eur_mwh"
    return prices_15min
