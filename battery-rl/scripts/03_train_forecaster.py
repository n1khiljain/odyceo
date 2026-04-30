"""
Script 3: Train LightGBM price forecaster.

Usage:
  cd battery-rl
  python scripts/03_train_forecaster.py

Outputs:
  models/lgbm_forecaster.pkl      — trained model + feature list + residuals
  data/processed/forecast_residuals.npy  — residual array for RL noise injection
  data/processed/forecaster_val_plot.png — diagnostic plots
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("03_train_forecaster")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    # ── Load data ─────────────────────────────────────────────────────────────
    from src.data.align import load_split
    logger.info("Loading splits...")
    df_train = load_split("train")
    df_val   = load_split("val")
    df_full  = pd.read_parquet("data/processed/merged_15min.parquet")
    logger.info("Train: %d rows | Val: %d rows", len(df_train), len(df_val))

    # ── Train ─────────────────────────────────────────────────────────────────
    from src.forecasting.lgbm_forecaster import PriceForecaster, evaluate_forecaster
    forecaster = PriceForecaster.train(df_train, df_val, df_full)

    # ── Save model ────────────────────────────────────────────────────────────
    Path("models").mkdir(exist_ok=True)
    forecaster.save("models/lgbm_forecaster.pkl")

    # ── Save residuals for RL noise injection ─────────────────────────────────
    from src.forecasting.error_model import save_residuals, describe_residuals
    save_residuals(forecaster.residuals, "data/processed/forecast_residuals.npy")
    stats = describe_residuals(forecaster.residuals)
    logger.info("Residual distribution:\n%s",
                "\n".join(f"  {k}: {v:.2f}" for k, v in stats.items()))

    # ── Evaluate on val set ───────────────────────────────────────────────────
    logger.info("Running day-ahead evaluation on val set...")
    metrics = evaluate_forecaster(forecaster, df_val, stride_days=1)
    logger.info(
        "Val day-ahead RMSE: %.2f ± %.2f EUR/MWh  MAE: %.2f  (over %d days)",
        metrics["rmse_mean"], metrics["rmse_std"], metrics["mae_mean"], metrics["n_days"],
    )
    if metrics["rmse_mean"] > 25:
        logger.warning("RMSE exceeds 25 EUR/MWh target. Check feature quality.")

    # ── Diagnostic plots ──────────────────────────────────────────────────────
    _make_diagnostic_plot(forecaster, df_val, metrics)


def _make_diagnostic_plot(forecaster, df_val, metrics):
    from src.forecasting.error_model import describe_residuals

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"Forecaster Diagnostics  —  Val RMSE: {metrics['rmse_mean']:.1f} EUR/MWh",
        fontsize=13,
    )

    # ── Sample forecast vs actual (one week) ─────────────────────────────────
    ax = axes[0, 0]
    sample_start = pd.Timestamp("2025-03-10", tz="UTC")
    sample_end   = pd.Timestamp("2025-03-17", tz="UTC")
    actual = df_val.loc[sample_start:sample_end, "dam_price_eur_mwh"]
    t_obs  = sample_start - pd.Timedelta(minutes=15)
    n_steps = min(len(actual), 96 * 7)
    preds = forecaster.predict(t_obs, horizon_steps=n_steps)
    ax.plot(actual.index[:n_steps], actual.values[:n_steps],
            lw=0.8, color="steelblue", label="Realized")
    ax.plot(actual.index[:n_steps], preds[:len(actual.index[:n_steps])],
            lw=0.8, color="darkorange", alpha=0.8, label="Forecast")
    ax.set_title("Forecast vs Realized (sample week)")
    ax.set_ylabel("EUR/MWh")
    ax.legend(fontsize=8)

    # ── Residual histogram ────────────────────────────────────────────────────
    ax = axes[0, 1]
    res = forecaster.residuals
    ax.hist(res, bins=100, color="steelblue", edgecolor="white", linewidth=0.2)
    ax.axvline(0, color="red", lw=1, linestyle="--")
    stats = describe_residuals(res)
    ax.set_title(f"Residual Distribution  (std={stats['std']:.1f}, p5={stats['p5']:.1f}, p95={stats['p95']:.1f})")
    ax.set_xlabel("Realized − Forecast (EUR/MWh)")
    ax.set_ylabel("Count")

    # ── Residual QQ-ish: show fat tails ──────────────────────────────────────
    ax = axes[1, 0]
    sorted_res = np.sort(res)
    n = len(sorted_res)
    theoretical = np.random.default_rng(42).normal(stats["mean"], stats["std"], n)
    theoretical.sort()
    ax.scatter(theoretical[::50], sorted_res[::50], s=4, alpha=0.5, color="steelblue")
    lo = min(theoretical.min(), sorted_res.min())
    hi = max(theoretical.max(), sorted_res.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_title("Q-Q vs Normal (fat tails visible above diagonal)")
    ax.set_xlabel("Normal quantile")
    ax.set_ylabel("Empirical residual quantile")

    # ── Intra-day residual pattern ────────────────────────────────────────────
    ax = axes[1, 1]
    # Need df_val aligned features to get per-MTU residuals — use forecaster's stored residuals
    # as a proxy (they're from val set)
    # Instead, compute mean abs residual by hour of day using actual val predictions
    try:
        from src.forecasting.features import build_feature_matrix
        from src.forecasting.lgbm_forecaster import build_feature_matrix
        feats = build_feature_matrix(df_val, drop_na=True)
        X = feats[forecaster._feature_cols]
        preds_all = forecaster._model.predict(X)
        actuals_all = df_val.loc[feats.index, "dam_price_eur_mwh"].values
        res_all = actuals_all - preds_all
        mtu = feats["mtu_of_day"].values
        mean_abs_err_by_mtu = [
            np.mean(np.abs(res_all[mtu == m])) if (mtu == m).any() else 0
            for m in range(96)
        ]
        ax.bar(range(96), mean_abs_err_by_mtu, width=1, color="steelblue")
        ax.set_title("Mean |Error| by MTU of Day")
        ax.set_xlabel("MTU (0=00:00, 95=23:45 EET)")
        ax.set_ylabel("EUR/MWh")
    except Exception:
        ax.text(0.5, 0.5, "plot unavailable", transform=ax.transAxes, ha="center")

    plt.tight_layout()
    out = Path("data/processed/forecaster_val_plot.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    logger.info("Saved diagnostic plot to %s", out)
    plt.close()


if __name__ == "__main__":
    main()
