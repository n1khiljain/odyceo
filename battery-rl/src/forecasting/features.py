"""
Feature engineering for the LightGBM price forecaster.

Features for predicting DAM price at timestamp τ:
  Calendar   — hour, day-of-week, month (sin/cos encoded), is_weekend, is_holiday
  Price lags — price[τ-96] (yesterday), price[τ-672] (last week), rolling 24h stats
  Load       — load_forecast[τ], day-over-day delta
  RES        — res_forecast[τ], residual demand ratio (critical)
  Curtailment risk
  Weather    — area-weighted temperature, wind, solar
  Fuel       — TTF, EUA, spark spread proxy

All lags are computed so features at τ use only data from before τ
(price lags explicitly shifted; load/RES forecasts are day-ahead, legitimately known).
"""

import numpy as np
import pandas as pd

# Greek national holidays (month, day) — static + Orthodox Easter approximations
_GREEK_FIXED_HOLIDAYS = {
    (1, 1), (1, 6), (3, 25), (5, 1), (8, 15), (10, 28), (12, 25), (12, 26),
}


def _is_greek_holiday(index: pd.DatetimeIndex) -> np.ndarray:
    """Boolean array: True for fixed Greek public holidays."""
    local = index.tz_convert("Europe/Athens")
    is_hol = np.array(
        [(m, d) in _GREEK_FIXED_HOLIDAYS for m, d in zip(local.month, local.day)],
        dtype=bool,
    )
    return is_hol


def build_feature_matrix(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """
    Build feature matrix from merged 15-min dataset.

    Args:
        df: merged_15min.parquet loaded as a DataFrame with UTC DatetimeIndex
        drop_na: if True, drop rows where any lag feature is NaN

    Returns:
        DataFrame with one row per timestamp, columns are feature names.
        Index matches df.index (possibly fewer rows if drop_na=True).
    """
    feat = pd.DataFrame(index=df.index)
    local = df.index.tz_convert("Europe/Athens")

    # ── Calendar ─────────────────────────────────────────────────────────────
    hour_frac = local.hour + local.minute / 60.0
    mtu_idx   = local.hour * 4 + local.minute // 15  # 0..95

    feat["hour_sin"]   = np.sin(2 * np.pi * hour_frac / 24).astype("float32")
    feat["hour_cos"]   = np.cos(2 * np.pi * hour_frac / 24).astype("float32")
    feat["mtu_of_day"] = mtu_idx.astype("int16")
    feat["dow_sin"]    = np.sin(2 * np.pi * local.dayofweek / 7).astype("float32")
    feat["dow_cos"]    = np.cos(2 * np.pi * local.dayofweek / 7).astype("float32")
    feat["month_sin"]  = np.sin(2 * np.pi * local.month / 12).astype("float32")
    feat["month_cos"]  = np.cos(2 * np.pi * local.month / 12).astype("float32")
    feat["is_weekend"] = (local.dayofweek >= 5).astype("int8")
    feat["is_holiday"] = _is_greek_holiday(df.index).astype("int8")

    # ── Price lags ───────────────────────────────────────────────────────────
    p = df["dam_price_eur_mwh"]
    feat["price_lag1d"]          = p.shift(96).astype("float32")    # same time yesterday
    feat["price_lag7d"]          = p.shift(672).astype("float32")   # same time last week
    feat["price_lag2d"]          = p.shift(192).astype("float32")   # 2 days ago
    feat["price_rolling_mean24"] = p.shift(1).rolling(96).mean().astype("float32")
    feat["price_rolling_std24"]  = p.shift(1).rolling(96).std().astype("float32")
    feat["price_rolling_min24"]  = p.shift(1).rolling(96).min().astype("float32")
    feat["price_rolling_max24"]  = p.shift(1).rolling(96).max().astype("float32")
    feat["price_lag1d_delta"]    = (p.shift(96) - p.shift(192)).astype("float32")

    # ── Load ─────────────────────────────────────────────────────────────────
    load = df["load_forecast_mw"]
    feat["load_forecast_mw"]    = load.astype("float32")
    feat["load_lag1d_delta"]    = (load - load.shift(96)).astype("float32")
    feat["load_rolling_mean24"] = load.shift(96).rolling(96).mean().astype("float32")

    # ── RES ──────────────────────────────────────────────────────────────────
    res = df["res_forecast_mw"]
    feat["res_forecast_mw"]    = res.astype("float32")
    feat["res_demand_ratio"]   = (res / load.clip(lower=1.0)).astype("float32")
    feat["curtailment_risk"]   = ((res - load) / load.clip(lower=1.0)).astype("float32")
    feat["res_lag1d"]          = res.shift(96).astype("float32")
    feat["res_rolling_mean24"] = res.shift(96).rolling(96).mean().astype("float32")

    # ── Weather ──────────────────────────────────────────────────────────────
    feat["temperature_c"]       = df["temperature_c"].astype("float32")
    feat["wind_speed_ms"]       = df["wind_speed_ms"].astype("float32")
    feat["solar_radiation_wm2"] = df["solar_radiation_wm2"].astype("float32")
    feat["cloud_cover_pct"]     = df["cloud_cover_pct"].astype("float32")

    # ── Fuel ─────────────────────────────────────────────────────────────────
    feat["ttf_eur_mwh"]   = df["ttf_eur_mwh"].astype("float32")
    feat["eua_eur_t"]     = df["eua_eur_t"].astype("float32")
    feat["spark_spread"]  = (df["ttf_eur_mwh"] + 0.4 * df["eua_eur_t"]).astype("float32")

    if drop_na:
        feat = feat.dropna()

    return feat


FEATURE_COLS = None  # populated after first call to build_feature_matrix
