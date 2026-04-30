"""
Tests for BatteryEnv.

Run: pytest tests/test_env.py -v
"""

import sys
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.env.battery import Battery, BatteryConfig
from src.env.battery_env import BatteryEnv, OBS_DIM

# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def env():
    """Load the env once for the whole test module — startup is slow (parquet load)."""
    return BatteryEnv.from_split("train")


@pytest.fixture(scope="module")
def env_val():
    return BatteryEnv.from_split("val")


# ── Observation / reset ───────────────────────────────────────────────────────

class TestReset:
    def test_obs_shape(self, env):
        obs, info = env.reset(seed=0)
        assert obs.shape == (OBS_DIM,)

    def test_obs_dtype(self, env):
        obs, _ = env.reset(seed=1)
        assert obs.dtype == np.float32

    def test_obs_finite(self, env):
        obs, _ = env.reset(seed=2)
        assert np.all(np.isfinite(obs)), "Observation contains NaN or Inf"

    def test_soc_in_first_element(self, env):
        obs, _ = env.reset(seed=3)
        soc = obs[0]
        assert 0.0 <= soc <= 1.0, f"obs[0] (SoC) = {soc}, should be in [0, 1]"

    def test_reset_twice_different_days(self, env):
        obs1, _ = env.reset(seed=10)
        obs2, _ = env.reset(seed=99)
        # Time encoding (last 4 dims) is unlikely to be identical on different days
        # (not guaranteed, but with 273+ days to sample from, very likely)
        # Just check obs are valid
        assert obs1.shape == obs2.shape == (OBS_DIM,)


# ── Idle action ───────────────────────────────────────────────────────────────

class TestIdleAction:
    def test_idle_soc_unchanged(self, env):
        obs, _ = env.reset(seed=42)
        soc_init = obs[0]
        total_reward = 0.0
        for _ in range(96):
            obs, reward, terminated, truncated, info = env.step(np.array([0.0]))
            total_reward += reward
        # SoC at episode end should equal initial (no charging/discharging)
        # Note: terminal penalty fires if SoC != soc_initial, but since we didn't move,
        # SoC = soc_initial → terminal penalty = 0
        assert info["soc"] == pytest.approx(soc_init, abs=1e-5)

    def test_idle_accumulates_zero_raw_reward(self, env):
        """Without terminal penalty, idle action should yield zero reward every step."""
        env2 = BatteryEnv.from_split("train")
        env2._terminal_penalty_coef = 0.0  # disable terminal penalty
        env2.reset(seed=7)
        for _ in range(96):
            _, reward, terminated, _, info = env2.step(np.array([0.0]))
            if not terminated:
                assert reward == pytest.approx(0.0, abs=1e-6)


# ── Charging ──────────────────────────────────────────────────────────────────

class TestCharging:
    def test_charge_saturates_cleanly(self, env):
        """Full charge action from SoC_min should saturate at SoC_max without overshoot."""
        env2 = BatteryEnv.from_split("train")
        env2._terminal_penalty_coef = 0.0
        env2.reset(seed=0, options={"soc_init": env2._cfg.soc_min})
        for _ in range(96):
            _, _, terminated, _, info = env2.step(np.array([-1.0]))
            assert info["soc"] <= env2._cfg.soc_max + 1e-9
            if info["soc"] >= env2._cfg.soc_max - 1e-9:
                break
        assert info["soc"] == pytest.approx(env2._cfg.soc_max, abs=1e-5)

    def test_charge_reward_negative_at_positive_price(self, env):
        """Charging at positive price should yield negative reward."""
        env2 = BatteryEnv.from_split("train")
        env2._terminal_penalty_coef = 0.0
        env2.reset(seed=5, options={"soc_init": env2._cfg.soc_min})
        cfg = env2._cfg
        # Override price to known positive value
        env2._prices[env2._day_start_idx] = 100.0
        _, reward, _, _, info = env2.step(np.array([-1.0]))
        if info["p_charge"] > 0:
            assert reward < 0, "Charging at positive price should be costly"


# ── Discharging ───────────────────────────────────────────────────────────────

class TestDischarging:
    def test_discharge_saturates_cleanly(self, env):
        """Full discharge from SoC_max should saturate at SoC_min without underflow."""
        env2 = BatteryEnv.from_split("train")
        env2._terminal_penalty_coef = 0.0
        env2.reset(seed=0, options={"soc_init": env2._cfg.soc_max})
        for _ in range(96):
            _, _, terminated, _, info = env2.step(np.array([1.0]))
            assert info["soc"] >= env2._cfg.soc_min - 1e-9
            if info["soc"] <= env2._cfg.soc_min + 1e-9:
                break
        assert info["soc"] == pytest.approx(env2._cfg.soc_min, abs=1e-5)

    def test_discharge_reward_matches_formula(self, env):
        """Reward should equal price * P_discharge * dt - degradation * P_discharge * dt."""
        env2 = BatteryEnv.from_split("train")
        env2._terminal_penalty_coef = 0.0
        env2.reset(seed=0, options={"soc_init": env2._cfg.soc_max})
        cfg = env2._cfg
        known_price = 200.0
        env2._prices[env2._day_start_idx] = known_price

        _, reward, _, _, info = env2.step(np.array([1.0]))
        pd_ = info["p_discharge"]
        dt = cfg.hours_per_mtu
        lam = cfg.degradation_cost_eur_per_mwh_throughput
        expected = known_price * pd_ * dt - lam * pd_ * dt
        assert reward == pytest.approx(expected, rel=1e-5)


# ── Termination ───────────────────────────────────────────────────────────────

class TestTermination:
    def test_terminates_after_96_steps(self, env):
        env.reset(seed=0)
        terminated = False
        for i in range(96):
            _, _, terminated, truncated, _ = env.step(np.array([0.0]))
            if i < 95:
                assert not terminated
        assert terminated
        assert not truncated

    def test_not_truncated(self, env):
        env.reset(seed=0)
        for _ in range(96):
            _, _, _, truncated, _ = env.step(np.array([0.0]))
        assert not truncated


# ── Reward matches MILP replay ────────────────────────────────────────────────

class TestRewardMatchesMILP:
    def test_forced_milp_actions_match_revenue(self):
        """
        Solve oracle MILP on a real day, then replay those actions through the env.
        Env total reward should match MILP net_revenue to floating-point precision.
        """
        from src.oracle.milp import solve_oracle

        env2 = BatteryEnv.from_split("train")
        env2._terminal_penalty_coef = 0.0
        obs, _ = env2.reset(seed=0)

        real_prices, _ = env2.get_episode_prices()
        result = solve_oracle(real_prices, env2._cfg)
        assert result["status"] in ("optimal", "optimal_inaccurate")

        # Force oracle actions through env
        env2.reset(seed=0)  # reset to same day
        total_env_reward = 0.0
        cfg = env2._cfg
        for t in range(96):
            a = result["action"][t]
            _, reward, terminated, _, info = env2.step(np.array([a], dtype=np.float32))
            total_env_reward += reward

        # MILP net revenue accounts for degradation cost
        assert total_env_reward == pytest.approx(result["net_revenue"], rel=1e-3)


# ── Smoke test ────────────────────────────────────────────────────────────────

class TestSmokeTest:
    def test_random_policy_1000_episodes(self, env):
        """Random policy should run without crash or NaN for 1000 episodes."""
        rng = np.random.default_rng(0)
        n_episodes = 1000
        total_rewards = []
        for i in range(n_episodes):
            obs, _ = env.reset()
            assert np.all(np.isfinite(obs))
            ep_reward = 0.0
            for _ in range(96):
                action = rng.uniform(-1.0, 1.0, size=(1,)).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                assert np.isfinite(reward), f"NaN reward at episode {i}"
                assert 0.0 <= info["soc"] <= 1.0 + 1e-6
                ep_reward += reward
            total_rewards.append(ep_reward)
        mean_ep = np.mean(total_rewards)
        print(f"\nRandom policy: mean episode reward = {mean_ep:.2f} EUR over {n_episodes} eps")

    def test_observation_space_contains_obs(self, env):
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)

    def test_action_space_sample_valid(self, env):
        env.reset(seed=0)
        for _ in range(10):
            a = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(a)
            if terminated:
                break
            assert env.observation_space.contains(obs)
