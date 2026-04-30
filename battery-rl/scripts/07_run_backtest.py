"""
Script 7: Full backtest on the test set + dashboard data preparation.

Usage:
  cd battery-rl
  python scripts/07_run_backtest.py

Outputs:
  data/processed/backtest/perfect_milp.parquet
  data/processed/backtest/forecast_milp.parquet
  data/processed/backtest/ppo.parquet
  data/processed/backtest/bc.parquet
  data/processed/backtest/summary.parquet   ← loaded by dashboard
  data/processed/backtest_results_plot.png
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
logger = logging.getLogger("07_run_backtest")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def main():
    from src.data.align import load_split
    from src.env.battery import Battery, BatteryConfig
    from src.env.battery_env import BatteryEnv
    from src.forecasting.lgbm_forecaster import PriceForecaster
    from src.forecasting.error_model import load_residuals
    from src.eval.backtest import load_or_run_backtest
    from src.eval.baselines import run_perfect_milp, run_forecast_milp
    from src.eval.metrics import compute_metrics
    from src.policies.bc import load_bc_policy
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    # ── Load data & models ────────────────────────────────────────────────────
    logger.info("Loading data and models...")
    df_full  = pd.read_parquet("data/processed/merged_15min.parquet")
    df_test  = load_split("test")
    cfg      = BatteryConfig.from_yaml("configs/battery.yaml")
    residuals = load_residuals("data/processed/forecast_residuals.npy")
    forecaster = PriceForecaster.load("models/lgbm_forecaster.pkl", df_full)

    test_days = BatteryEnv._static_valid_days(df_test)
    logger.info("Test days: %d  (%s → %s)",
                len(test_days), test_days[0].date(), test_days[-1].date())

    # ── Perfect-foresight MILP (upper bound) ─────────────────────────────────
    logger.info("=== Perfect-foresight MILP ===")
    df_oracle = run_perfect_milp(df_full, cfg, test_days)
    logger.info("Oracle: %.0f EUR/day mean", df_oracle["revenue"].mean())

    # ── Forecast-MILP baseline ────────────────────────────────────────────────
    logger.info("=== Forecast-MILP ===")
    df_fmilp = run_forecast_milp(df_full, cfg, test_days, forecaster)
    logger.info("Forecast-MILP: %.0f EUR/day mean", df_fmilp["revenue"].mean())

    # ── PPO policy ────────────────────────────────────────────────────────────
    logger.info("=== PPO policy ===")
    best_path = "models/ppo_policy_best/best_model"
    ppo_path  = best_path if Path(best_path + ".zip").exists() else "models/ppo_policy"
    _tmp_env  = DummyVecEnv([lambda: BatteryEnv.from_split("test")])
    ppo_model = PPO.load(ppo_path, env=_tmp_env)
    _tmp_env.close()

    def ppo_policy(obs):
        action, _ = ppo_model.predict(obs[np.newaxis] if obs.ndim == 1 else obs,
                                       deterministic=True)
        return float(action.squeeze())

    df_ppo = load_or_run_backtest(ppo_policy, "ppo", df_full, cfg, residuals, test_days)
    logger.info("PPO: %.0f EUR/day mean", df_ppo["revenue"].mean())

    # ── BC policy ─────────────────────────────────────────────────────────────
    logger.info("=== BC policy ===")
    bc_model = load_bc_policy("models/bc_policy.pt")
    bc_model.eval()

    def bc_policy(obs):
        with torch.no_grad():
            x = torch.from_numpy(obs).unsqueeze(0)
            return float(bc_model(x).squeeze())

    df_bc = load_or_run_backtest(bc_policy, "bc", df_full, cfg, residuals, test_days)
    logger.info("BC: %.0f EUR/day mean", df_bc["revenue"].mean())

    # ── Summary metrics ───────────────────────────────────────────────────────
    common_days = df_oracle.index
    summary = compute_metrics(
        {
            "Perfect MILP":    df_oracle.loc[common_days, "revenue"].values,
            "PPO (ours)":      df_ppo.reindex(common_days)["revenue"].fillna(0).values,
            "BC (ours)":       df_bc.reindex(common_days)["revenue"].fillna(0).values,
            "Forecast-MILP":   df_fmilp.reindex(common_days)["revenue"].fillna(0).values,
        },
        oracle_revenues=df_oracle.loc[common_days, "revenue"].values,
    )

    Path("data/processed/backtest").mkdir(parents=True, exist_ok=True)
    summary.to_parquet("data/processed/backtest/summary.parquet")

    logger.info("\n=== TEST SET RESULTS ===\n%s", summary[[
        "revenue_mean", "revenue_std", "optimality_gap_mean", "pct_of_oracle"
    ]].to_string())

    # ── Save daily series for dashboard ──────────────────────────────────────
    daily = pd.DataFrame({
        "oracle":     df_oracle["revenue"],
        "ppo":        df_ppo.reindex(df_oracle.index)["revenue"],
        "bc":         df_bc.reindex(df_oracle.index)["revenue"],
        "fcst_milp":  df_fmilp.reindex(df_oracle.index)["revenue"],
    })
    daily.to_parquet("data/processed/backtest/daily_revenues.parquet")

    # ── Publication plot ──────────────────────────────────────────────────────
    _make_backtest_plot(daily, summary)


def _make_backtest_plot(daily: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Test Set Backtest — Greek DAM Battery Optimization", fontsize=14)

    colors = {
        "oracle":    "darkorange",
        "ppo":       "steelblue",
        "bc":        "cornflowerblue",
        "fcst_milp": "grey",
    }
    labels = {
        "oracle":    "Perfect MILP (upper bound)",
        "ppo":       "PPO — ours",
        "bc":        "BC — ours",
        "fcst_milp": "Forecast-MILP (baseline)",
    }

    # Revenue accumulation
    ax = axes[0, 0]
    for col in ["oracle", "ppo", "bc", "fcst_milp"]:
        cum = daily[col].cumsum()
        ax.plot(cum.index, cum.values / 1e6, color=colors[col],
                label=labels[col], lw=1.5 if col in ("oracle", "ppo") else 1.0,
                alpha=0.9)
    ax.set_title("Cumulative Revenue (test set)")
    ax.set_ylabel("EUR (millions)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    # Optimality gap distribution
    ax = axes[0, 1]
    oracle = daily["oracle"].values
    for col, lbl in [("ppo", "PPO"), ("bc", "BC"), ("fcst_milp", "Forecast-MILP")]:
        gap = (oracle - daily[col].values) / np.clip(oracle, 1, None)
        ax.hist(gap * 100, bins=30, alpha=0.55, color=colors[col], label=lbl)
    ax.axvline(0, color="k", lw=0.8, linestyle="--")
    ax.set_title("Optimality Gap Distribution (%)")
    ax.set_xlabel("% revenue lost vs oracle")
    ax.legend(fontsize=8)

    # Bar chart of mean revenue
    ax = axes[1, 0]
    names = list(summary.index)
    means = summary["revenue_mean"].values
    stds  = summary["revenue_std"].values
    bar_colors = ["darkorange", "steelblue", "cornflowerblue", "grey"]
    bars = ax.bar(names, means, yerr=stds, capsize=4,
                  color=bar_colors[:len(names)], alpha=0.85)
    for bar, pct in zip(bars, summary["pct_of_oracle"].values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 300,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("Mean Daily Revenue ± std (EUR/day)")
    ax.set_ylabel("EUR / day")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha="right")

    # Monthly heatmap of PPO vs oracle gap
    ax = axes[1, 1]
    ppo_gap = (daily["oracle"] - daily["ppo"]) / daily["oracle"].clip(lower=1) * 100
    monthly = ppo_gap.resample("ME").mean()
    ax.bar(monthly.index, monthly.values, width=20, color="steelblue", alpha=0.75)
    ax.axhline(ppo_gap.mean(), color="red", lw=1, linestyle="--",
               label=f"Mean gap: {ppo_gap.mean():.1f}%")
    ax.set_title("PPO Monthly Avg Optimality Gap (%)")
    ax.set_ylabel("% gap vs oracle")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    out = Path("data/processed/backtest_results_plot.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    logger.info("Saved backtest plot to %s", out)
    plt.close()


if __name__ == "__main__":
    main()
