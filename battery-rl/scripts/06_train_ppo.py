"""
Script 6: PPO fine-tuning from BC initialisation.

Usage:
  cd battery-rl
  python scripts/06_train_ppo.py [--timesteps 2000000] [--n-envs 4]

Outputs:
  models/ppo_policy.zip               — final model
  models/ppo_policy_best/best_model.zip — best val checkpoint
  runs/ppo/                           — TensorBoard logs
  data/processed/ppo_eval_plot.png    — revenue comparison

TensorBoard:
  tensorboard --logdir runs/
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
logger = logging.getLogger("06_train_ppo")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int,   default=2_000_000)
    parser.add_argument("--n-envs",    type=int,   default=4)
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training, just evaluate the saved model")
    args = parser.parse_args()

    import yaml
    import numpy as np
    import torch
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open("configs/ppo.yaml") as f:
        ppo_cfg = yaml.safe_load(f)

    if not args.eval_only:
        from src.policies.ppo_train import train_ppo
        model = train_ppo(
            bc_model_path     = "models/bc_policy.pt",
            total_timesteps   = args.timesteps,
            n_envs            = args.n_envs,
            n_steps           = ppo_cfg["n_steps"],
            batch_size        = ppo_cfg["batch_size"],
            n_epochs          = ppo_cfg["n_epochs"],
            learning_rate     = ppo_cfg["learning_rate"],
            gamma             = ppo_cfg["gamma"],
            gae_lambda        = ppo_cfg["gae_lambda"],
            clip_range        = ppo_cfg["clip_range"],
            ent_coef          = ppo_cfg["ent_coef"],
            vf_coef           = ppo_cfg["vf_coef"],
            max_grad_norm     = ppo_cfg["max_grad_norm"],
            bc_kl_coef_init   = ppo_cfg["bc_kl_coef_init"],
            bc_kl_coef_decay  = ppo_cfg["bc_kl_coef_decay"],
            tensorboard_log   = ppo_cfg["tensorboard_log"],
            model_save_path   = ppo_cfg["model_save_path"],
            device            = "cuda" if torch.cuda.is_available() else "cpu",
        )
    else:
        from stable_baselines3 import PPO
        from src.env.battery_env import BatteryEnv
        from stable_baselines3.common.vec_env import DummyVecEnv
        best = Path("models/ppo_policy_best/best_model.zip")
        path = str(best) if best.exists() else "models/ppo_policy"
        venv = DummyVecEnv([lambda: BatteryEnv.from_split("val")])
        model = PPO.load(path, env=venv)
        logger.info("Loaded model from %s", path)

    # ── Evaluate and compare: BC vs PPO vs Oracle on val ─────────────────────
    logger.info("Evaluating on val set (30 days)...")
    results = _compare_policies(n_days=30)
    logger.info(
        "\n=== Val Revenue (30 days) ===\n"
        "  Oracle:           %.0f ± %.0f EUR/day\n"
        "  BC:               %.0f ± %.0f EUR/day  (%.1f%% of oracle)\n"
        "  PPO:              %.0f ± %.0f EUR/day  (%.1f%% of oracle)\n"
        "  Forecast-MILP:    %.0f ± %.0f EUR/day  (%.1f%% of oracle)",
        results["oracle_mean"], results["oracle_std"],
        results["bc_mean"],     results["bc_std"],     results["bc_pct"],
        results["ppo_mean"],    results["ppo_std"],     results["ppo_pct"],
        results["fmilp_mean"],  results["fmilp_std"],   results["fmilp_pct"],
    )

    _make_eval_plot(results)


def _compare_policies(n_days: int = 30) -> dict:
    import numpy as np
    import pandas as pd
    import torch
    from stable_baselines3 import PPO
    from src.env.battery import BatteryConfig
    from src.env.battery_env import BatteryEnv
    from src.oracle.milp import solve_oracle
    from src.policies.bc import load_bc_policy
    from src.forecasting.lgbm_forecaster import PriceForecaster
    from src.data.align import load_split
    from stable_baselines3.common.vec_env import DummyVecEnv

    df_full = pd.read_parquet("data/processed/merged_15min.parquet")
    df_val  = load_split("val")
    cfg     = BatteryConfig.from_yaml("configs/battery.yaml")

    val_days = BatteryEnv._static_valid_days(df_val)[:n_days]

    # Load policies
    bc_policy = load_bc_policy("models/bc_policy.pt")
    bc_policy.eval()

    best = Path("models/ppo_policy_best/best_model.zip")
    ppo_path = str(best) if best.exists() else "models/ppo_policy"
    env_for_ppo = DummyVecEnv([lambda: BatteryEnv.from_split("val")])
    ppo_model = PPO.load(ppo_path, env=env_for_ppo)

    # Forecaster for forecast-MILP baseline
    forecaster = PriceForecaster.load("models/lgbm_forecaster.pkl", df_full)

    env = BatteryEnv(
        df=df_full, battery_cfg=cfg,
        residuals=np.load("data/processed/forecast_residuals.npy"),
        valid_days=val_days, terminal_soc_penalty_coef=0.0,
    )

    oracle_rev, bc_rev, ppo_rev, fmilp_rev = [], [], [], []

    for i, day in enumerate(val_days):
        real_prices, _ = _get_day_prices(df_full, day)
        if real_prices is None:
            continue

        # Oracle (upper bound)
        oracle_rev.append(solve_oracle(real_prices, cfg)["net_revenue"])

        # Forecast-MILP baseline
        t_obs = day - pd.Timedelta(minutes=15)
        fc_prices = forecaster.predict(t_obs, horizon_steps=96)
        fm = solve_oracle(fc_prices, cfg)
        fm_sim = BatteryConfig()  # use simulate_schedule for realized revenue
        from src.env.battery import Battery
        bat = Battery(cfg)
        sim = bat.simulate_schedule(fm["charge"], fm["discharge"], real_prices)
        fmilp_rev.append(sim["net_revenue"])

        # BC rollout
        obs, _ = env.reset(seed=i)
        ep = 0.0
        for _ in range(96):
            with torch.no_grad():
                x = torch.from_numpy(obs).unsqueeze(0)
                a = bc_policy(x).squeeze().numpy()
            obs, r, done, _, _ = env.step(np.array([a]))
            ep += r
        bc_rev.append(ep)

        # PPO rollout
        obs, _ = env.reset(seed=i)
        ep = 0.0
        for _ in range(96):
            action, _ = ppo_model.predict(obs, deterministic=True)
            obs, r, done, _, _ = env.step(action)
            ep += r
        ppo_rev.append(ep)

    oracle_rev = np.array(oracle_rev)
    bc_rev     = np.array(bc_rev)
    ppo_rev    = np.array(ppo_rev)
    fmilp_rev  = np.array(fmilp_rev)

    def pct(arr): return 100 * arr.mean() / max(oracle_rev.mean(), 1e-6)

    return dict(
        oracle_mean=oracle_rev.mean(), oracle_std=oracle_rev.std(),
        bc_mean=bc_rev.mean(),         bc_std=bc_rev.std(),         bc_pct=pct(bc_rev),
        ppo_mean=ppo_rev.mean(),       ppo_std=ppo_rev.std(),       ppo_pct=pct(ppo_rev),
        fmilp_mean=fmilp_rev.mean(),   fmilp_std=fmilp_rev.std(),   fmilp_pct=pct(fmilp_rev),
        oracle_rev=oracle_rev, bc_rev=bc_rev, ppo_rev=ppo_rev, fmilp_rev=fmilp_rev,
    )


def _get_day_prices(df, day):
    import pandas as pd
    day_end = day + pd.Timedelta(hours=24) - pd.Timedelta(minutes=15)
    try:
        prices = df.loc[day:day_end, "dam_price_eur_mwh"].values.astype("float32")
        return (prices, None) if len(prices) == 96 else (None, None)
    except Exception:
        return None, None


def _make_eval_plot(results: dict) -> None:
    import numpy as np
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("PPO vs Baselines — Val Revenue (30 days)", fontsize=13)

    labels = ["Oracle\n(upper bound)", "PPO\n(ours)", "BC\n(ours)", "Forecast\nMILP"]
    means  = [results["oracle_mean"], results["ppo_mean"],
               results["bc_mean"],    results["fmilp_mean"]]
    stds   = [results["oracle_std"],  results["ppo_std"],
               results["bc_std"],     results["fmilp_std"]]
    colors = ["darkorange", "steelblue", "cornflowerblue", "grey"]

    ax = axes[0]
    bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors, alpha=0.85)
    for bar, m, p_key in zip(bars[1:], means[1:], ["ppo_pct", "bc_pct", "fmilp_pct"]):
        ax.text(bar.get_x() + bar.get_width()/2, m + stds[labels.index(bar.get_label()) if False else 0] + 200,
                f"{results[p_key]:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("EUR / day")
    ax.set_title("Mean Daily Revenue")

    ax = axes[1]
    for arr, label, color in [
        (results["oracle_rev"], "Oracle",    "darkorange"),
        (results["ppo_rev"],    "PPO",       "steelblue"),
        (results["bc_rev"],     "BC",        "cornflowerblue"),
        (results["fmilp_rev"],  "Fcst-MILP", "grey"),
    ]:
        ax.hist(arr, bins=15, alpha=0.55, color=color, label=label)
    ax.set_xlabel("EUR / day")
    ax.set_title("Revenue Distribution")
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = Path("data/processed/ppo_eval_plot.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    logger.info("Saved eval plot to %s", out)
    plt.close()


if __name__ == "__main__":
    main()
