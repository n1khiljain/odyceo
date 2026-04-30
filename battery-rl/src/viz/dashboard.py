"""
Streamlit dashboard — three tabs:
  Tab 1: Single-day viewer
  Tab 2: Aggregate backtest
  Tab 3: Forecast diagnostics

Launch:  streamlit run src/viz/dashboard.py
All heavy computation is pre-cached; the dashboard only reads parquet/pickle files.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Battery-RL | Greek DAM",
    page_icon="⚡",
    layout="wide",
)

# ── Data loading (cached) ─────────────────────────────────────────────────────

@st.cache_resource
def load_everything():
    import torch
    from src.env.battery import Battery, BatteryConfig
    from src.oracle.milp import solve_oracle
    from src.policies.bc import load_bc_policy
    from src.forecasting.lgbm_forecaster import PriceForecaster
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from src.env.battery_env import BatteryEnv

    df_full = pd.read_parquet("data/processed/merged_15min.parquet")
    cfg     = BatteryConfig.from_yaml("configs/battery.yaml")

    best_path = "models/ppo_policy_best/best_model"
    ppo_path  = best_path if Path(best_path + ".zip").exists() else "models/ppo_policy"
    _venv = DummyVecEnv([lambda: BatteryEnv.from_split("test")])
    ppo   = PPO.load(ppo_path, env=_venv)
    _venv.close()

    bc  = load_bc_policy("models/bc_policy.pt")
    bc.eval()

    forecaster = PriceForecaster.load("models/lgbm_forecaster.pkl", df_full)
    residuals  = np.load("data/processed/forecast_residuals.npy")

    summary = pd.read_parquet("data/processed/backtest/summary.parquet")
    daily   = pd.read_parquet("data/processed/backtest/daily_revenues.parquet")

    return dict(df=df_full, cfg=cfg, ppo=ppo, bc=bc,
                forecaster=forecaster, residuals=residuals,
                summary=summary, daily=daily)


data = load_everything()
df, cfg, ppo_model, bc_model, forecaster = (
    data["df"], data["cfg"], data["ppo"], data["bc"], data["forecaster"]
)
summary, daily = data["summary"], data["daily"]

# ── Helpers ───────────────────────────────────────────────────────────────────

COLORS = dict(oracle="orange", ppo="#2196F3", bc="#90CAF9", fcst_milp="#9E9E9E")

def _day_prices(day: pd.Timestamp):
    day_end = day + pd.Timedelta(hours=24) - pd.Timedelta(minutes=15)
    p = df.loc[day:day_end, "dam_price_eur_mwh"].values.astype(np.float32)
    return p if len(p) == 96 else None

def _run_oracle(prices):
    from src.oracle.milp import solve_oracle
    return solve_oracle(prices, cfg)

def _run_milp_on_forecast(day):
    from src.oracle.milp import solve_oracle
    t_obs = day - pd.Timedelta(minutes=15)
    fc = forecaster.predict(t_obs, 96)
    return solve_oracle(fc, cfg)

def _run_ppo(day, prices):
    from src.env.battery_env import BatteryEnv
    import torch
    env = BatteryEnv(df=df, battery_cfg=cfg, residuals=data["residuals"],
                     valid_days=[day], terminal_soc_penalty_coef=0.0)
    obs, _ = env.reset(seed=0)
    soc_traj, actions, rewards = [obs[0]], [], []
    for _ in range(96):
        action, _ = ppo_model.predict(obs, deterministic=True)
        obs, r, done, _, info = env.step(action)
        actions.append(float(action[0]))
        rewards.append(r)
        soc_traj.append(info["soc"])
    return np.array(actions), np.array(soc_traj), sum(rewards)

def _run_bc(day, prices):
    from src.env.battery_env import BatteryEnv
    import torch
    env = BatteryEnv(df=df, battery_cfg=cfg, residuals=data["residuals"],
                     valid_days=[day], terminal_soc_penalty_coef=0.0)
    obs, _ = env.reset(seed=0)
    soc_traj, actions, rewards = [obs[0]], [], []
    for _ in range(96):
        with torch.no_grad():
            x = torch.from_numpy(obs).unsqueeze(0)
            a = float(bc_model(x).squeeze())
        obs, r, done, _, info = env.step(np.array([a]))
        actions.append(a); rewards.append(r)
        soc_traj.append(info["soc"])
    return np.array(actions), np.array(soc_traj), sum(rewards)

# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("⚡ Battery-RL")
st.sidebar.markdown("""
**Greek DAM Battery Optimization**

Imitation learning from a perfect-foresight MILP oracle, fine-tuned with PPO.

**Test set results:**
""")
for method, row in summary.iterrows():
    st.sidebar.markdown(f"- **{method}**: {row['revenue_mean']:,.0f} EUR/day "
                        f"({row['pct_of_oracle']:.1f}%)")

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["📅 Single-Day Viewer", "📊 Aggregate Backtest", "🔍 Forecast Diagnostics"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: Single-day viewer
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Single-Day Analysis")

    test_days_all = daily.index.tolist()
    selected_day = st.select_slider(
        "Select test day",
        options=test_days_all,
        value=test_days_all[0],
        format_func=lambda d: d.strftime("%Y-%m-%d"),
    )

    prices = _day_prices(selected_day)
    if prices is None:
        st.error("No data for this day."); st.stop()

    with st.spinner("Running oracle + policies..."):
        oracle_result   = _run_oracle(prices)
        fmilp_result    = _run_milp_on_forecast(selected_day)
        ppo_acts, ppo_soc, ppo_rev   = _run_ppo(selected_day, prices)
        bc_acts,  bc_soc,  bc_rev    = _run_bc(selected_day, prices)

    bat = __import__("src.env.battery", fromlist=["Battery"]).Battery(cfg)
    fmilp_sim = bat.simulate_schedule(fmilp_result["charge"], fmilp_result["discharge"], prices)

    times = pd.date_range(selected_day, periods=96, freq="15min", tz="UTC")
    times_eet = times.tz_convert("Europe/Athens")

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Oracle (max)", f"€{oracle_result['net_revenue']:,.0f}")
    c2.metric("PPO (ours)", f"€{ppo_rev:,.0f}",
              delta=f"{100*ppo_rev/max(oracle_result['net_revenue'],1):.1f}% of oracle")
    c3.metric("BC (ours)", f"€{bc_rev:,.0f}",
              delta=f"{100*bc_rev/max(oracle_result['net_revenue'],1):.1f}% of oracle")
    c4.metric("Forecast-MILP", f"€{fmilp_sim['net_revenue']:,.0f}",
              delta=f"{100*fmilp_sim['net_revenue']/max(oracle_result['net_revenue'],1):.1f}% of oracle")

    # Price + schedule plot
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("DAM Price & Dispatch Schedules",
                                        "State of Charge Trajectories"),
                        vertical_spacing=0.12,
                        row_heights=[0.6, 0.4])

    fig.add_trace(go.Scatter(x=times_eet, y=prices, name="Realized price",
                             line=dict(color="black", width=1.5), opacity=0.8), row=1, col=1)
    fig.add_trace(go.Scatter(x=times_eet, y=forecaster.predict(
                                 selected_day - pd.Timedelta(minutes=15), 96),
                             name="Forecast price", line=dict(color="grey", dash="dot", width=1)), row=1, col=1)

    def _schedule_bars(actions, color, name):
        charge = np.where(actions < 0, actions * cfg.power_capacity_mw, 0)
        discharge = np.where(actions > 0, actions * cfg.power_capacity_mw, 0)
        return [
            go.Bar(x=times_eet, y=discharge, name=f"{name} discharge",
                   marker_color=color, opacity=0.6, showlegend=True),
            go.Bar(x=times_eet, y=charge, name=f"{name} charge",
                   marker_color=color, opacity=0.3, showlegend=True),
        ]

    for trace in _schedule_bars(oracle_result["action"], "orange", "Oracle"):
        fig.add_trace(trace, row=1, col=1)
    for trace in _schedule_bars(ppo_acts, "#2196F3", "PPO"):
        fig.add_trace(trace, row=1, col=1)
    for trace in _schedule_bars(fmilp_result["action"], "grey", "Fcst-MILP"):
        fig.add_trace(trace, row=1, col=1)

    fig.add_trace(go.Scatter(x=times_eet, y=oracle_result["soc"][:-1],
                             name="Oracle SoC", line=dict(color="orange", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=times_eet, y=ppo_soc[:-1],
                             name="PPO SoC", line=dict(color="#2196F3", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=times_eet, y=bc_soc[:-1],
                             name="BC SoC", line=dict(color="#90CAF9", dash="dash")), row=2, col=1)

    fig.add_hline(y=cfg.soc_min * 100, line_dash="dot", line_color="red",
                  annotation_text="SoC min", row=2, col=1)
    fig.add_hline(y=cfg.soc_max * 100, line_dash="dot", line_color="red",
                  annotation_text="SoC max", row=2, col=1)

    fig.update_yaxes(title_text="EUR/MWh | MW", row=1, col=1)
    fig.update_yaxes(title_text="SoC (%)", row=2, col=1)
    fig.update_layout(height=600, barmode="relative", legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: Aggregate backtest
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Test Set Backtest (Oct 2025 – Apr 2026)")

    # Revenue accumulation
    st.subheader("Cumulative Revenue")
    fig = go.Figure()
    for col, label, color in [
        ("oracle",    "Perfect MILP (upper bound)", "orange"),
        ("ppo",       "PPO — ours",                 "#2196F3"),
        ("bc",        "BC — ours",                  "#90CAF9"),
        ("fcst_milp", "Forecast-MILP (baseline)",   "grey"),
    ]:
        cum = daily[col].cumsum() / 1e6
        fig.add_trace(go.Scatter(x=daily.index, y=cum,
                                 name=label, line=dict(color=color,
                                 width=3 if col in ("oracle","ppo") else 1.5)))
    fig.update_layout(yaxis_title="EUR (millions)", height=350,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)

    # Summary table
    st.subheader("Summary Statistics")
    st.dataframe(summary[["revenue_mean","revenue_std","optimality_gap_mean","pct_of_oracle"]]
                 .rename(columns={"revenue_mean":"Mean EUR/day","revenue_std":"Std EUR/day",
                                   "optimality_gap_mean":"Avg Opt. Gap","pct_of_oracle":"% of Oracle"})
                 .style.format({"Mean EUR/day":"{:,.0f}","Std EUR/day":"{:,.0f}",
                                "Avg Opt. Gap":"{:.2%}","% of Oracle":"{:.1f}%"})
                 .background_gradient(subset=["% of Oracle"], cmap="Blues"))

    # Worst-day analysis
    st.subheader("Worst-Day Analysis: When Does Forecast-MILP Fail?")
    gap_fmilp = (daily["oracle"] - daily["fcst_milp"]).nlargest(5)
    gap_ppo   = (daily["oracle"] - daily["ppo"]).reindex(gap_fmilp.index)
    worst_df = pd.DataFrame({
        "Oracle EUR": daily["oracle"].reindex(gap_fmilp.index).round(0),
        "Fcst-MILP EUR": daily["fcst_milp"].reindex(gap_fmilp.index).round(0),
        "PPO EUR": daily["ppo"].reindex(gap_fmilp.index).round(0),
        "MILP gap EUR": gap_fmilp.round(0),
        "PPO gap EUR": gap_ppo.round(0),
    })
    worst_df.index = worst_df.index.strftime("%Y-%m-%d")
    st.dataframe(worst_df)

    # Optimality gap histogram
    st.subheader("Optimality Gap Distribution")
    fig = go.Figure()
    oracle_arr = daily["oracle"].values
    for col, label, color in [("ppo","PPO","#2196F3"),("fcst_milp","Forecast-MILP","grey")]:
        gap = (oracle_arr - daily[col].values) / np.clip(oracle_arr, 1, None) * 100
        fig.add_trace(go.Histogram(x=gap, name=label, opacity=0.65,
                                   marker_color=color, nbinsx=30))
    fig.add_vline(x=0, line_dash="dash", line_color="black")
    fig.update_layout(barmode="overlay", xaxis_title="% revenue lost vs oracle",
                      yaxis_title="Days", height=320)
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: Forecast diagnostics
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Price Forecast Diagnostics")

    from src.data.align import load_split
    df_val = load_split("val")

    # Sample week forecast vs actual
    st.subheader("Forecast vs Realized (sample week)")
    sample_start = pd.Timestamp("2025-06-02", tz="UTC")
    sample_end   = pd.Timestamp("2025-06-09", tz="UTC")
    actual_week  = df_val.loc[sample_start:sample_end, "dam_price_eur_mwh"]
    t_obs        = sample_start - pd.Timedelta(minutes=15)
    fc_week      = forecaster.predict(t_obs, horizon_steps=len(actual_week))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=actual_week.index, y=actual_week.values,
                             name="Realized", line=dict(color="black", width=1.5)))
    fig.add_trace(go.Scatter(x=actual_week.index, y=fc_week[:len(actual_week)],
                             name="Forecast", line=dict(color="orange", dash="dot", width=1.5)))
    fig.update_layout(yaxis_title="EUR/MWh", height=320,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        # Residual distribution
        st.subheader("Residual Distribution")
        res = data["residuals"]
        fig = px.histogram(x=res, nbins=80, color_discrete_sequence=["steelblue"],
                           labels={"x": "Realized − Forecast (EUR/MWh)"})
        fig.add_vline(x=0, line_color="red", line_dash="dash")
        fig.update_layout(height=280, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"std={res.std():.1f}  p5={np.percentile(res,5):.1f}  "
                   f"p95={np.percentile(res,95):.1f}  (fat tails = energy market ✓)")

    with col2:
        # Feature importance
        st.subheader("LightGBM Feature Importance")
        model_lgbm = forecaster._model
        imp = pd.Series(model_lgbm.feature_importances_,
                        index=forecaster._feature_cols).nlargest(12)
        fig = px.bar(x=imp.values, y=imp.index, orientation="h",
                     color_discrete_sequence=["steelblue"])
        fig.update_layout(height=280, yaxis=dict(autorange="reversed"),
                          xaxis_title="Importance", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
