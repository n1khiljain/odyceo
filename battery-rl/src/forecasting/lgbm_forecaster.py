"""
LightGBM price forecaster.

Global model: predict price at timestamp τ from features at τ.
Features include lags, calendar, load/RES forecasts, weather, fuel.

Usage:
    forecaster = PriceForecaster.train(df_train, df_val)
    forecaster.save("models/lgbm_forecaster.pkl")

    forecaster = PriceForecaster.load("models/lgbm_forecaster.pkl")
    prices_hat = forecaster.predict(t, horizon_steps=96)  # (96,)
    scenarios  = forecaster.sample_with_noise(t, 96, n_samples=50)  # (50, 96)
"""

import logging
import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.forecasting.features import build_feature_matrix

logger = logging.getLogger(__name__)


class PriceForecaster:
    def __init__(
        self,
        model,
        feature_cols: list,
        df_full: pd.DataFrame,
        residuals: Optional[np.ndarray] = None,
        price_mean: float = 100.0,
        price_std: float = 50.0,
    ):
        self._model = model
        self._feature_cols = feature_cols
        self._df = df_full          # full dataset for lag lookups at inference
        self._features = None       # cached feature matrix
        self.residuals = residuals  # shape (N,) — empirical forecast errors
        self.price_mean = price_mean
        self.price_std = price_std

    # ── Inference ────────────────────────────────────────────────────────────

    def _get_features(self) -> pd.DataFrame:
        if self._features is None:
            self._features = build_feature_matrix(self._df, drop_na=False)
        return self._features

    def predict(self, t: pd.Timestamp, horizon_steps: int = 96) -> np.ndarray:
        """
        Return point-forecast prices for [t+1, t+2, ..., t+horizon_steps].

        Args:
            t: current timestamp (UTC-aware)
            horizon_steps: number of 15-min steps to forecast

        Returns:
            np.ndarray of shape (horizon_steps,)
        """
        feats = self._get_features()
        start = t + pd.Timedelta(minutes=15)
        idx = pd.date_range(start=start, periods=horizon_steps, freq="15min", tz="UTC")

        # Restrict to timestamps present in the feature matrix
        valid = idx[idx.isin(feats.index)]
        if len(valid) == 0:
            logger.warning("No feature rows found for forecast window starting %s", start)
            return np.full(horizon_steps, self.price_mean)

        X = feats.loc[valid, self._feature_cols]  # keep as DataFrame to preserve feature names
        preds = self._model.predict(X)

        # Pad missing tail with last known value
        result = np.full(horizon_steps, self.price_mean)
        result[: len(preds)] = preds
        if len(preds) < horizon_steps:
            result[len(preds) :] = preds[-1] if len(preds) > 0 else self.price_mean

        return result.astype(np.float32)

    def sample_with_noise(
        self,
        t: pd.Timestamp,
        horizon_steps: int = 96,
        n_samples: int = 50,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Return n_samples forecast scenarios = point forecast + empirical residual noise.

        Noise is sampled i.i.d. from the empirical residual distribution (horizon-agnostic
        for simplicity; each step draws independently from the same pool of residuals).

        Returns:
            np.ndarray of shape (n_samples, horizon_steps)
        """
        point = self.predict(t, horizon_steps)

        if self.residuals is None or len(self.residuals) == 0:
            return np.tile(point, (n_samples, 1))

        rng = rng or np.random.default_rng()
        noise_idx = rng.integers(0, len(self.residuals), size=(n_samples, horizon_steps))
        noise = self.residuals[noise_idx]

        return (point[None, :] + noise).astype(np.float32)

    # ── Training ─────────────────────────────────────────────────────────────

    @classmethod
    def train(
        cls,
        df_train: pd.DataFrame,
        df_val: pd.DataFrame,
        df_full: pd.DataFrame,
        num_leaves: int = 63,
        learning_rate: float = 0.05,
        n_estimators: int = 2000,
        early_stopping_rounds: int = 100,
    ) -> "PriceForecaster":
        """
        Train a LightGBM price forecaster.

        Args:
            df_train: training split of merged dataset
            df_val:   validation split
            df_full:  full dataset (for lag lookups at inference time)
        """
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("pip install lightgbm")

        logger.info("Building feature matrices...")
        X_train_full = build_feature_matrix(df_train, drop_na=True)
        X_val_full   = build_feature_matrix(df_val,   drop_na=True)

        target = "dam_price_eur_mwh"
        feature_cols = [c for c in X_train_full.columns if c != target]

        y_train = df_train.loc[X_train_full.index, target].values
        y_val   = df_val.loc[X_val_full.index,   target].values
        X_train = X_train_full[feature_cols]
        X_val   = X_val_full[feature_cols]

        price_mean = float(y_train.mean())
        price_std  = float(y_train.std())

        logger.info(
            "Training: %d samples | Val: %d samples | Features: %d",
            len(X_train), len(X_val), len(feature_cols),
        )

        model = lgb.LGBMRegressor(
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="rmse",
            callbacks=[
                lgb.early_stopping(early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=100),
            ],
        )

        # ── Validation metrics ────────────────────────────────────────────────
        val_preds = model.predict(X_val)  # X_val is a DataFrame — no feature-name warning
        residuals = y_val - val_preds
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        mae  = float(np.mean(np.abs(residuals)))

        logger.info("Val RMSE: %.2f EUR/MWh  MAE: %.2f EUR/MWh", rmse, mae)
        if rmse > 25:
            logger.warning("RMSE %.2f > 25 EUR/MWh target — check features and data quality", rmse)

        # ── Feature importance ────────────────────────────────────────────────
        importance = sorted(
            zip(feature_cols, model.feature_importances_),
            key=lambda x: x[1], reverse=True,
        )
        logger.info("Top 10 features: %s", [(n, int(v)) for n, v in importance[:10]])

        return cls(
            model=model,
            feature_cols=feature_cols,
            df_full=df_full,
            residuals=residuals.astype(np.float32),
            price_mean=price_mean,
            price_std=price_std,
        )

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(
                {
                    "model": self._model,
                    "feature_cols": self._feature_cols,
                    "residuals": self.residuals,
                    "price_mean": self.price_mean,
                    "price_std": self.price_std,
                },
                f,
            )
        logger.info("Saved forecaster to %s", p)

    @classmethod
    def load(cls, path: str, df_full: pd.DataFrame) -> "PriceForecaster":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(
            model=d["model"],
            feature_cols=d["feature_cols"],
            df_full=df_full,
            residuals=d.get("residuals"),
            price_mean=d.get("price_mean", 100.0),
            price_std=d.get("price_std", 50.0),
        )


# ── Evaluation helpers ────────────────────────────────────────────────────────

def evaluate_forecaster(
    forecaster: PriceForecaster,
    df_eval: pd.DataFrame,
    stride_days: int = 1,
) -> dict:
    """
    Run day-ahead forecast for each day in df_eval and compute aggregate metrics.

    stride_days: evaluate every Nth day (1 = all days)
    """
    days = pd.date_range(
        start=df_eval.index.min().normalize(),
        end=df_eval.index.max().normalize(),
        freq=f"{stride_days}D",
        tz="UTC",
    )
    rmse_list, mae_list, revenue_capture = [], [], []

    for day in days:
        t_obs = day - pd.Timedelta(minutes=15)  # midnight-ish observation point
        targets = pd.date_range(start=day, periods=96, freq="15min", tz="UTC")
        valid = targets[targets.isin(df_eval.index)]
        if len(valid) < 48:
            continue

        preds = forecaster.predict(t_obs, horizon_steps=96)
        actual = df_eval.loc[valid, "dam_price_eur_mwh"].values
        preds_trimmed = preds[: len(actual)]

        residuals = actual - preds_trimmed
        rmse_list.append(np.sqrt(np.mean(residuals ** 2)))
        mae_list.append(np.mean(np.abs(residuals)))

    return {
        "rmse_mean": float(np.mean(rmse_list)),
        "rmse_std":  float(np.std(rmse_list)),
        "mae_mean":  float(np.mean(mae_list)),
        "n_days":    len(rmse_list),
    }
