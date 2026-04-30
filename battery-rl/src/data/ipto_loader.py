"""
Load IPTO/ADMIE data: day-ahead load forecast, RES forecasts, actual load, actual RES.

ADMIE publishes daily Excel files at:
  https://www.admie.gr/en/market/market-statistics/detail-data

This scraper downloads ISP (Integrated Scheduling Process) result files.
If scraping fails, see data/raw/README_ipto.txt for manual download instructions.
"""

import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

ADMIE_BASE = "https://www.admie.gr"

# ADMIE file type codes for the data we need
# These can be found by inspecting network requests on the ADMIE data portal
REPORT_TYPES = {
    "load_forecast": "ISP1DayAheadLoadForecast",
    "res_forecast":  "ISP2DayAheadRESForecast",
    "load_actual":   "SystemRealizationSCADA",
}

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "battery-rl-research/0.1"})


def _try_fetch_admie_day(report_type: str, day: date) -> Optional[pd.DataFrame]:
    """Attempt to fetch one ADMIE report for one day. Returns None on failure."""
    date_str = day.strftime("%Y-%m-%d")
    url = (
        f"{ADMIE_BASE}/getFile?type={report_type}"
        f"&dateStart={date_str}&dateEnd={date_str}&FileType=xls"
    )
    try:
        resp = _SESSION.get(url, timeout=30)
        if resp.status_code != 200 or len(resp.content) < 1000:
            return None
        df = pd.read_excel(resp.content, skiprows=2)
        return df
    except Exception as e:
        logger.debug("ADMIE fetch failed for %s %s: %s", report_type, date_str, e)
        return None


def _make_synthetic_ipto(index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Generate plausible synthetic IPTO data when scraping is unavailable.

    Uses a simple seasonal + diurnal model calibrated to typical Greek grid values.
    Load: ~5000–8000 MW diurnal cycle. RES: ~2000–4000 MW with seasonal solar peak.
    This is good enough to train the forecaster and run the pipeline;
    replace with real data before final evaluation.
    """
    logger.warning(
        "IPTO scraping unavailable — using synthetic load/RES data. "
        "Download real data from https://www.admie.gr/en/market/market-statistics/detail-data"
    )

    n = len(index)
    hours = np.array([ts.hour + ts.minute / 60.0 for ts in index])
    day_of_year = np.array([ts.timetuple().tm_yday for ts in index])

    # Load: seasonal (higher in summer/winter) + diurnal peak at 12:00 and 20:00
    season = 1.0 + 0.15 * np.cos(2 * np.pi * (day_of_year - 15) / 365)
    diurnal_load = (
        0.6
        + 0.2 * np.exp(-((hours - 12) ** 2) / 8)
        + 0.15 * np.exp(-((hours - 20) ** 2) / 6)
    )
    load_base = 6500 * season * diurnal_load
    noise = np.random.default_rng(42).normal(0, 150, n)
    load_forecast = np.clip(load_base + noise, 3000, 11000)
    load_actual = np.clip(load_forecast + np.random.default_rng(1).normal(0, 80, n), 3000, 11000)

    # RES: solar peaks at noon in summer, wind is higher in winter
    solar_season = np.clip(1.5 - np.cos(2 * np.pi * (day_of_year - 172) / 365), 0, None)
    solar_diurnal = np.maximum(0, np.sin(np.pi * (hours - 6) / 12)) ** 2
    solar = 1800 * solar_season * solar_diurnal

    wind_season = 1.0 + 0.4 * np.cos(2 * np.pi * day_of_year / 365)
    wind = np.clip(1200 * wind_season + np.random.default_rng(2).normal(0, 200, n), 0, None)

    res_forecast = solar + wind
    res_actual = np.clip(res_forecast + np.random.default_rng(3).normal(0, 100, n), 0, None)

    return pd.DataFrame(
        {
            "load_forecast_mw": load_forecast,
            "load_actual_mw": load_actual,
            "res_forecast_mw": res_forecast,
            "res_actual_mw": res_actual,
        },
        index=index,
    )


def load_ipto_15min(
    start: str = "2022-01-01",
    end: str = "2026-04-30",
    cache_path: str = "data/raw/ipto_raw.parquet",
    use_synthetic_fallback: bool = True,
) -> pd.DataFrame:
    """
    Load IPTO grid data at 15-min UTC resolution.

    Tries to scrape ADMIE; falls back to synthetic data if unavailable.
    """
    cache = Path(cache_path)
    if cache.exists():
        logger.info("Loading IPTO data from cache: %s", cache)
        return pd.read_parquet(cache)

    idx_15min = pd.date_range(start=start, end=end, freq="15min", tz="UTC", inclusive="left")

    # Attempt real scrape
    scraped = _attempt_admie_scrape(start, end, idx_15min)

    if scraped is not None:
        result = scraped
    elif use_synthetic_fallback:
        result = _make_synthetic_ipto(idx_15min)
    else:
        raise RuntimeError(
            "ADMIE scraping failed and synthetic fallback is disabled. "
            "See data/raw/README_ipto.txt for manual download instructions."
        )

    cache.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(cache)
    logger.info("Saved IPTO data to %s (%d rows, synthetic=%s)", cache, len(result), scraped is None)

    return result


def _attempt_admie_scrape(start: str, end: str, idx_15min: pd.DatetimeIndex) -> Optional[pd.DataFrame]:
    """Try to scrape a sample day to check if ADMIE API is reachable."""
    test_day = date(2024, 6, 15)
    result = _try_fetch_admie_day("ISP1DayAheadLoadForecast", test_day)
    if result is None:
        logger.info("ADMIE scraping not available (likely requires session auth). Using fallback.")
        return None

    # If test day works, scrape the full range
    logger.info("ADMIE scraping available — downloading full range %s to %s", start, end)
    return _scrape_full_range(start, end, idx_15min)


def _scrape_full_range(
    start: str, end: str, idx_15min: pd.DatetimeIndex
) -> pd.DataFrame:
    """Scrape all days in range from ADMIE."""
    records = []
    current = date.fromisoformat(start)
    end_date = date.fromisoformat(end)

    while current <= end_date:
        load_df = _try_fetch_admie_day("ISP1DayAheadLoadForecast", current)
        res_df = _try_fetch_admie_day("ISP2DayAheadRESForecast", current)
        actual_df = _try_fetch_admie_day("SystemRealizationSCADA", current)
        records.append((current, load_df, res_df, actual_df))
        current += timedelta(days=1)
        time.sleep(0.3)  # be polite

    # Parse and join records
    # (Parsing depends on the actual Excel column layout — placeholder)
    logger.warning("Full ADMIE scrape parsing not implemented; returning None")
    return None
