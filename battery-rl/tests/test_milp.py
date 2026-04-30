"""
Sanity checks for the MILP oracle and battery state machine.

Run: pytest tests/test_milp.py -v
"""

import time
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.env.battery import Battery, BatteryConfig
from src.oracle.milp import solve_oracle

CFG = BatteryConfig()  # default Megapack params
T = 96  # one day


# ── Battery state machine ────────────────────────────────────────────────────

class TestBatteryStateMachine:
    def test_idle_action_no_soc_change(self):
        bat = Battery(CFG)
        soc_before = bat.soc
        for _ in range(T):
            reward, pc, pd = bat.step(0.0, price=100.0)
            assert reward == pytest.approx(0.0)
            assert pc == pytest.approx(0.0)
            assert pd == pytest.approx(0.0)
        assert bat.soc == pytest.approx(soc_before)

    def test_charge_saturates_at_soc_max(self):
        bat = Battery(CFG)
        bat.reset(soc=CFG.soc_min)
        prev_soc = bat.soc
        for _ in range(T):
            bat.step(-1.0, price=50.0)
            assert bat.soc <= CFG.soc_max + 1e-9
            if bat.soc >= CFG.soc_max - 1e-9:
                break
        assert bat.soc == pytest.approx(CFG.soc_max, abs=1e-6)

    def test_discharge_saturates_at_soc_min(self):
        bat = Battery(CFG)
        bat.reset(soc=CFG.soc_max)
        for _ in range(T):
            bat.step(1.0, price=200.0)
            assert bat.soc >= CFG.soc_min - 1e-9
            if bat.soc <= CFG.soc_min + 1e-9:
                break
        assert bat.soc == pytest.approx(CFG.soc_min, abs=1e-6)

    def test_reward_formula_discharge(self):
        bat = Battery(CFG)
        bat.reset(soc=CFG.soc_max)
        price = 150.0
        reward, pc, pd = bat.step(1.0, price=price)
        expected_revenue = price * pd * CFG.hours_per_mtu
        expected_degradation = CFG.degradation_cost_eur_per_mwh_throughput * pd * CFG.hours_per_mtu
        assert reward == pytest.approx(expected_revenue - expected_degradation, rel=1e-5)

    def test_soc_dynamics_charge(self):
        """Verify SoC update formula: s_new = s + eta_c * P_c * dt / E."""
        bat = Battery(CFG)
        bat.reset(soc=0.5)
        p_charge = 25.0  # MW (half power)
        a = -(p_charge / CFG.power_capacity_mw)
        soc_before = bat.soc
        bat.step(a, price=50.0)
        expected_delta = CFG.charge_efficiency * p_charge * CFG.hours_per_mtu / CFG.energy_capacity_mwh
        assert bat.soc == pytest.approx(soc_before + expected_delta, rel=1e-5)


# ── MILP oracle ──────────────────────────────────────────────────────────────

class TestMILPOracle:
    def test_constant_prices_zero_net_revenue(self):
        """Constant prices → no profitable arbitrage → actions reduce to 0 or tiny."""
        prices = np.full(T, 100.0)
        result = solve_oracle(prices, CFG)
        assert result["status"] in ("optimal", "optimal_inaccurate")
        # Net revenue should be 0 or negative (degradation cost), never positive
        assert result["net_revenue"] <= 1e-3

    def test_two_price_arbitrage(self):
        """
        Cheap morning (50 EUR/MWh), expensive evening (200 EUR/MWh).
        Oracle should charge fully in morning, discharge fully in evening.

        Expected revenue (gross) ≈ (P_high - P_low) * E_usable * eta_rt
        where E_usable = (soc_max - soc_min) * E_cap = 80 MWh
              eta_rt   = eta_c * eta_d = 0.9025
        """
        prices = np.array([50.0] * 48 + [200.0] * 48)
        result = solve_oracle(prices, CFG)

        assert result["status"] in ("optimal", "optimal_inaccurate")

        E_usable = (CFG.soc_max - CFG.soc_min) * CFG.energy_capacity_mwh  # 80 MWh
        eta_rt = CFG.charge_efficiency * CFG.discharge_efficiency           # 0.9025
        # Gross revenue upper bound: discharge 80 * eta_rt MWh at 200, buy 80 MWh at 50
        expected_max = (200.0 - 50.0) * E_usable * eta_rt
        assert result["revenue"] > 0
        assert result["revenue"] <= expected_max * 1.001  # can't beat physics

    def test_soc_stays_in_bounds(self):
        """SoC must always remain within [soc_min, soc_max]."""
        rng = np.random.default_rng(0)
        prices = 50 + 100 * rng.random(T)
        result = solve_oracle(prices, CFG)

        assert result["status"] in ("optimal", "optimal_inaccurate")
        soc = result["soc"]
        assert np.all(soc >= CFG.soc_min - 1e-6), f"SoC went below soc_min: {soc.min():.4f}"
        assert np.all(soc <= CFG.soc_max + 1e-6), f"SoC exceeded soc_max: {soc.max():.4f}"

    def test_no_simultaneous_charge_discharge(self):
        """MILP binary constraint: never charge and discharge at same time step."""
        rng = np.random.default_rng(1)
        prices = 50 + 100 * rng.random(T)
        result = solve_oracle(prices, CFG)

        assert result["status"] in ("optimal", "optimal_inaccurate")
        both_active = (result["charge"] > 1e-4) & (result["discharge"] > 1e-4)
        assert not np.any(both_active), f"{both_active.sum()} simultaneous charge/discharge steps"

    def test_terminal_soc_constraint(self):
        """Terminal SoC must be >= initial SoC."""
        prices = 50 + 100 * np.random.default_rng(2).random(T)
        result = solve_oracle(prices, CFG)

        assert result["status"] in ("optimal", "optimal_inaccurate")
        assert result["soc"][-1] >= CFG.soc_initial - 1e-6

    def test_negative_prices_charge_opportunity(self):
        """Negative prices → oracle should charge (getting paid to consume)."""
        prices = np.array([-30.0] * 20 + [180.0] * 20 + [80.0] * 56)
        result = solve_oracle(prices, CFG)

        assert result["status"] in ("optimal", "optimal_inaccurate")
        charge_during_negative = result["charge"][:20]
        assert charge_during_negative.sum() > 0, "Should charge during negative prices"
        assert result["net_revenue"] > 0

    def test_real_day_solve_time(self):
        """Oracle should solve a realistic day in under 5 seconds."""
        rng = np.random.default_rng(42)
        prices = 80 + 60 * np.sin(np.linspace(0, 2 * np.pi, T)) + rng.normal(0, 15, T)
        t0 = time.time()
        result = solve_oracle(prices, CFG)
        elapsed = time.time() - t0

        assert result["status"] in ("optimal", "optimal_inaccurate")
        assert elapsed < 5.0, f"Solve took {elapsed:.2f}s (>5s limit)"
        print(f"\nSolve time: {elapsed:.3f}s")

    def test_action_bounds(self):
        """Action (discharge - charge) / P_max must stay in [-1, 1]."""
        prices = 50 + 100 * np.random.default_rng(3).random(T)
        result = solve_oracle(prices, CFG)
        assert np.all(result["action"] >= -1.0 - 1e-6)
        assert np.all(result["action"] <= 1.0 + 1e-6)

    def test_battery_simulate_matches_milp(self):
        """
        Replay MILP schedule through the Battery simulator.
        Realized SoC and revenue should match MILP output.
        """
        rng = np.random.default_rng(5)
        prices = 50 + 150 * rng.random(T)
        result = solve_oracle(prices, CFG)

        assert result["status"] in ("optimal", "optimal_inaccurate")

        sim = Battery(CFG).simulate_schedule(
            result["charge"], result["discharge"], prices
        )

        # SoC trajectories match to floating-point precision
        np.testing.assert_allclose(
            sim["soc_trajectory"], result["soc"], atol=1e-5,
            err_msg="Battery simulator SoC deviates from MILP SoC"
        )

        # Revenue matches (simulator doesn't subtract degradation from gross revenue)
        assert sim["revenue"] == pytest.approx(result["revenue"], rel=1e-4)
