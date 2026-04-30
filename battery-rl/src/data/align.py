"""
Merge all data sources into a single 15-min UTC-indexed parquet.

Output schema (data/processed/merged_15min.parquet):
  timestamp_utc          datetime64[ns, UTC]  (index)
  dam_price_eur_mwh      float64
  load_forecast_mw       float64
  load_actual_mw         float64
  res_forecast_mw        float64
  res_actual_mw          float64
  temperature_c          float64
  wind_speed_ms          float64
  cloud_cover_pct        float64
  solar_radiation_wm2    float64
  ttf_eur_mwh            float64
  eua_eur_t              float64

Run via: python scripts/02_build_dataset.py
"""

import logging
from pathlib import Path

import pandas as pd
import yaml

from src.data.henex_loader import load_dam_prices_15min
from src.data.weather_loader import load_weather_15min
from src.data.ipto_loader import load_ipto_15min
from src.data.gas_carbon_loader import load_gas_carbon_15min

logger = logging.getLogger(__name__)

TRAIN_START = "2022-01-01"
TRAIN_END   = "2024-12-31"
VAL_START   = "2025-01-01"
VAL_END     = "2025-09-30"
TEST_START  = "2025-10-01"
TEST_END    = "2026-04-30"

FULL_START  = TRAIN_START
FULL_END    = TEST_END

OUTPUT_COLS = [
    "dam_price_eur_mwh",
    "load_forecast_mw",
    "load_actual_mw",
    "res_forecast_mw",
    "res_actual_mw",
    "temperature_c",
    "wind_speed_ms",
    "cloud_cover_pct",
    "solar_radiation_wm2",
    "ttf_eur_mwh",
    "eua_eur_t",
]


def build_merged_dataset(
    output_path: str = "data/processed/merged_15min.parquet",
    splits_dir: str = "data/splits",
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """
    Load all sources, align to a common 15-min UTC index, and save.

    If output already exists and force_rebuild=False, loads from cache.
    """
    out = Path(output_path)
    if out.exists() and not force_rebuild:
        logger.info("Loading merged dataset from cache: %s", out)
        return pd.read_parquet(out)

    logger.info("Building merged dataset %s → %s", FULL_START, FULL_END)

    idx = pd.date_range(
        start=FULL_START,
        end=FULL_END,
        freq="15min",
        tz="UTC",
        inclusive="left",
    )

    prices = load_dam_prices_15min(start=FULL_START, end=FULL_END).reindex(idx)
    weather = load_weather_15min(start=FULL_START, end=FULL_END).reindex(idx)
    ipto    = load_ipto_15min(start=FULL_START, end=FULL_END).reindex(idx)
    fuel    = load_gas_carbon_15min(start=FULL_START, end=FULL_END).reindex(idx)

    df = pd.DataFrame(index=idx)
    df.index.name = "timestamp_utc"

    df["dam_price_eur_mwh"] = prices
    df = df.join(ipto)
    df = df.join(weather)
    df = df.join(fuel)

    df = df[OUTPUT_COLS]

    n_missing = df.isna().sum()
    if n_missing.any():
        logger.warning("Missing values before fill:\n%s", n_missing[n_missing > 0])

    # Forward-fill small gaps (up to 4 hours = 16 MTUs), then back-fill edge
    df = df.ffill(limit=16).bfill(limit=16)

    n_still_missing = df.isna().sum().sum()
    if n_still_missing > 0:
        logger.error("%d values still missing after fill — check data sources", n_still_missing)

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    logger.info("Saved merged dataset to %s (%d rows, %d cols)", out, len(df), len(df.columns))

    _write_splits(splits_dir)
    _validate_dataset(df)

    return df


def _write_splits(splits_dir: str) -> None:
    splits = {
        "train": {"start": TRAIN_START, "end": TRAIN_END},
        "val":   {"start": VAL_START,   "end": VAL_END},
        "test":  {"start": TEST_START,  "end": TEST_END},
    }
    path = Path(splits_dir) / "splits.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(splits, f, default_flow_style=False)
    logger.info("Wrote splits to %s", path)


def _validate_dataset(df: pd.DataFrame) -> None:
    """Sanity checks on the merged dataset."""
    logger.info("=== Dataset Validation ===")
    logger.info("Shape: %s", df.shape)
    logger.info("Date range: %s → %s", df.index.min(), df.index.max())

    freq = df.index.to_series().diff().mode()[0]
    logger.info("Dominant frequency: %s (should be 15min)", freq)

    oct_2025 = pd.Timestamp("2025-10-01", tz="UTC")
    pre = df.loc[df.index < oct_2025, "dam_price_eur_mwh"]
    post = df.loc[df.index >= oct_2025, "dam_price_eur_mwh"]

    if len(pre) > 0 and len(post) > 0:
        # Pre-Oct-2025 prices should be piecewise constant in blocks of 4
        pre_sample = pre.head(8).values
        is_constant_blocks = all(pre_sample[i] == pre_sample[i+1] for i in range(0, 7, 2))
        logger.info(
            "Pre-Oct-2025 price blocks constant (forward-fill check): %s", is_constant_blocks
        )
        logger.info("Post-Oct-2025 has %d rows (15-min DAM active)", len(post))

    logger.info("Price stats (EUR/MWh): mean=%.1f, std=%.1f, min=%.1f, max=%.1f",
                df["dam_price_eur_mwh"].mean(),
                df["dam_price_eur_mwh"].std(),
                df["dam_price_eur_mwh"].min(),
                df["dam_price_eur_mwh"].max())

    logger.info("Missing values:\n%s", df.isna().sum())
    logger.info("=== Validation Done ===")


def load_split(
    split: str,
    processed_path: str = "data/processed/merged_15min.parquet",
    splits_dir: str = "data/splits",
) -> pd.DataFrame:
    """Load train/val/test slice of the merged dataset."""
    with open(Path(splits_dir) / "splits.yaml") as f:
        splits = yaml.safe_load(f)
    cfg = splits[split]
    df = pd.read_parquet(processed_path)
    start = pd.Timestamp(cfg["start"], tz="UTC")
    end   = pd.Timestamp(cfg["end"],   tz="UTC") + pd.Timedelta(days=1)
    return df.loc[start:end]
