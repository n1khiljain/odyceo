"""
Fetch historical weather data from Open-Meteo (no auth required).

Four locations across Greece, area-weighted average:
  Athens (load center):     37.98°N, 23.73°E  weight=0.35
  Thessaloniki:             40.64°N, 22.94°E  weight=0.25
  Crete (high solar):       35.24°N, 24.81°E  weight=0.20
  Western Greece (wind):    39.07°N, 20.75°E  weight=0.20
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LOCATIONS = [
    {"name": "athens",      "lat": 37.98, "lon": 23.73, "weight": 0.35},
    {"name": "thessaloniki","lat": 40.64, "lon": 22.94, "weight": 0.25},
    {"name": "crete",       "lat": 35.24, "lon": 24.81, "weight": 0.20},
    {"name": "west_greece", "lat": 39.07, "lon": 20.75, "weight": 0.20},
]

VARIABLES = [
    "temperature_2m",
    "wind_speed_100m",
    "cloud_cover",
    "shortwave_radiation",
    "direct_radiation",
]

RENAME = {
    "temperature_2m":    "temperature_c",
    "wind_speed_100m":   "wind_speed_ms",
    "cloud_cover":       "cloud_cover_pct",
    "shortwave_radiation": "solar_radiation_wm2",
}


def fetch_location_weather(
    lat: float,
    lon: float,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Fetch 15-min weather for a single location from Open-Meteo archive API."""
    try:
        import openmeteo_requests
        import requests_cache
        from retry_requests import retry
    except ImportError:
        raise ImportError("pip install openmeteo-requests requests-cache retry-requests")

    cache_session = requests_cache.CachedSession(".openmeteo_cache", expire_after=-1)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    om = openmeteo_requests.Client(session=retry_session)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": VARIABLES,
        "timezone": "UTC",
    }

    url = "https://archive-api.open-meteo.com/v1/archive"
    responses = om.weather_api(url, params=params)
    response = responses[0]

    hourly = response.Hourly()
    timestamps = pd.date_range(
        start=pd.Timestamp(hourly.Time(), unit="s", tz="UTC"),
        end=pd.Timestamp(hourly.TimeEnd(), unit="s", tz="UTC"),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left",
    )

    data = {var: hourly.Variables(i).ValuesAsNumpy() for i, var in enumerate(VARIABLES)}
    df = pd.DataFrame(data, index=timestamps)

    idx_15min = pd.date_range(
        start=df.index.min(),
        end=df.index.max() + pd.Timedelta(hours=1),
        freq="15min",
        tz="UTC",
    )[:-1]
    df = df.reindex(idx_15min).ffill()

    return df


def load_weather_15min(
    start: str = "2022-01-01",
    end: str = "2026-04-30",
    cache_path: str = "data/raw/weather_raw.parquet",
) -> pd.DataFrame:
    """
    Fetch and area-weight weather from all four Greek locations.
    Returns a 15-min UTC-indexed DataFrame with columns: temperature_c,
    wind_speed_ms, cloud_cover_pct, solar_radiation_wm2.
    """
    cache = Path(cache_path)
    if cache.exists():
        logger.info("Loading weather from cache: %s", cache)
        return pd.read_parquet(cache)

    weighted_sum = None
    total_weight = 0.0

    for loc in LOCATIONS:
        logger.info("Fetching weather for %s (%.2f°N, %.2f°E)", loc["name"], loc["lat"], loc["lon"])
        df = fetch_location_weather(loc["lat"], loc["lon"], start, end)
        w = loc["weight"]
        if weighted_sum is None:
            weighted_sum = df * w
        else:
            weighted_sum = weighted_sum.add(df * w, fill_value=0)
        total_weight += w

    result = weighted_sum / total_weight
    result = result.rename(columns=RENAME)
    result = result.drop(columns=["direct_radiation"], errors="ignore")

    cache.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(cache)
    logger.info("Saved weather data to %s (%d rows)", cache, len(result))

    return result
