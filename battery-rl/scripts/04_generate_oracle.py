"""
Script 4: Generate oracle expert dataset for behavioral cloning.

Solves MILP for every training day (~1095 days) and stores
(observation, oracle_action) pairs as a compressed .npz.

Usage:
  cd battery-rl
  python scripts/04_generate_oracle.py

Outputs:
  data/processed/bc_dataset.npz  (obs: float32[N,221], acts: float32[N])

Runtime: ~2-4 min single-threaded (0.07s/day * 1095 days).
         Set --n-jobs N to parallelise with joblib.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("04_generate_oracle")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="Rebuild even if cache exists")
    args = parser.parse_args()

    import pandas as pd
    from src.data.align import load_split
    from src.env.battery import BatteryConfig
    from src.env.battery_env import BatteryEnv
    from src.forecasting.error_model import load_residuals
    from src.policies.bc import build_bc_dataset

    logger.info("Loading data...")
    df_full  = pd.read_parquet("data/processed/merged_15min.parquet")
    df_train = load_split("train")
    cfg      = BatteryConfig.from_yaml("configs/battery.yaml")
    residuals = load_residuals("data/processed/forecast_residuals.npy")

    valid_days = BatteryEnv._static_valid_days(df_train)
    logger.info("Training days available: %d", len(valid_days))

    obs, acts = build_bc_dataset(
        df=df_full,
        battery_cfg=cfg,
        residuals=residuals,
        valid_days=valid_days,
        n_jobs=args.n_jobs,
        cache_path="data/processed/bc_dataset.npz",
        force_rebuild=args.force,
    )

    logger.info("Dataset: obs=%s  acts=%s", obs.shape, acts.shape)
    logger.info("Action stats: mean=%.3f  std=%.3f  |a|>0.1: %.1f%%",
                acts.mean(), acts.std(), 100 * (np.abs(acts) > 0.1).mean())

    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(acts, bins=100, color="steelblue", edgecolor="white", lw=0.2)
    axes[0].set_title("Oracle Action Distribution")
    axes[0].set_xlabel("action (−1=full charge, +1=full discharge)")
    axes[1].hist(np.abs(acts[np.abs(acts) > 1e-3]), bins=80,
                 color="darkorange", edgecolor="white", lw=0.2)
    axes[1].set_title("Non-zero Action Magnitudes")
    axes[1].set_xlabel("|action|")
    plt.tight_layout()
    out = Path("data/processed/oracle_actions_plot.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved action distribution plot to %s", out)


if __name__ == "__main__":
    import numpy as np
    main()
