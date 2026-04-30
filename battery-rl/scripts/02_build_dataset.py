"""
Script 2: Merge raw data into a single 15-min parquet + validation plot.

Usage:
  cd battery-rl
  python scripts/02_build_dataset.py

Validation output:
  data/processed/validation_plot.png
    - Top: full DAM price time series
    - Bottom-left: Oct 2025 zoom (shows transition to 15-min)
    - Bottom-right: price distribution histogram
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
logger = logging.getLogger("02_build_dataset")


def main():
    from src.data.align import build_merged_dataset
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    logger.info("Building merged dataset...")
    df = build_merged_dataset()
    logger.info("Dataset shape: %s", df.shape)

    # ── Validation plot ─────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Greek DAM Price — Data Validation", fontsize=14)

    prices = df["dam_price_eur_mwh"]

    # Full time series
    ax = axes[0, 0]
    ax.plot(prices.index, prices.values, lw=0.4, color="steelblue")
    ax.set_title("DAM Price: Full Range 2022–2026")
    ax.set_ylabel("EUR/MWh")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Zoom: Aug–Dec 2025 to show regime change
    ax = axes[0, 1]
    zoom_start = pd.Timestamp("2025-08-01", tz="UTC")
    zoom_end   = pd.Timestamp("2025-12-01", tz="UTC")
    zoom = prices.loc[zoom_start:zoom_end]
    ax.plot(zoom.index, zoom.values, lw=0.6, color="darkorange")
    ax.axvline(pd.Timestamp("2025-10-01", tz="UTC"), color="red", lw=1.5,
               linestyle="--", label="15-min transition")
    ax.set_title("Oct 2025 Regime Change (hourly → 15-min)")
    ax.set_ylabel("EUR/MWh")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Price distribution
    ax = axes[1, 0]
    ax.hist(prices.values, bins=100, color="steelblue", edgecolor="white", linewidth=0.3)
    ax.set_title("Price Distribution (all data)")
    ax.set_xlabel("EUR/MWh")
    ax.set_ylabel("Count")

    # Monthly average
    ax = axes[1, 1]
    monthly = prices.resample("ME").mean()
    ax.bar(monthly.index, monthly.values, width=20, color="steelblue", alpha=0.7)
    ax.set_title("Monthly Average DAM Price")
    ax.set_ylabel("EUR/MWh")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    plt.tight_layout()
    plot_path = Path("data/processed/validation_plot.png")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    logger.info("Saved validation plot to %s", plot_path)
    plt.close()

    # ── Print summary stats ─────────────────────────────────────────────────
    oct_2025 = pd.Timestamp("2025-10-01", tz="UTC")
    pre  = prices.loc[prices.index < oct_2025]
    post = prices.loc[prices.index >= oct_2025]

    logger.info("\n=== Summary Stats ===")
    logger.info("Total rows: %d", len(df))
    logger.info("Pre-Oct-2025  rows: %d (%.1f%%)", len(pre), 100*len(pre)/len(prices))
    logger.info("Post-Oct-2025 rows: %d (%.1f%%)", len(post), 100*len(post)/len(prices))
    logger.info("Price: mean=%.1f  std=%.1f  min=%.1f  max=%.1f  EUR/MWh",
                prices.mean(), prices.std(), prices.min(), prices.max())
    logger.info("Negative price hours: %d", (prices < 0).sum())
    logger.info("Missing values:\n%s", df.isna().sum())

    # Check forward-fill for pre-Oct data
    if len(pre) > 8:
        sample = pre.iloc[:8].values
        blocks_ok = all(sample[i] == sample[i+1] for i in range(0, 7, 2))
        logger.info("Hourly→15min forward-fill correct: %s", blocks_ok)


if __name__ == "__main__":
    main()
