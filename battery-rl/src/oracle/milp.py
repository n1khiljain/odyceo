"""
Perfect-foresight MILP oracle.

For a single day (T MTUs), solve:
  maximize  Σ_t p[t] * dt * (d[t] - c[t]) - λ * Σ_t (c[t] + d[t]) * dt
  subject to battery physics, power limits, SoC bounds, no-simultaneous-operation.

Uses CVXPY with the HiGHS solver (open-source, handles MILP in ~1-2s per day).
"""

import logging
from typing import Optional

import cvxpy as cp
import numpy as np

from src.env.battery import BatteryConfig

logger = logging.getLogger(__name__)


def solve_oracle(
    prices: np.ndarray,
    cfg: BatteryConfig,
    soc_init: Optional[float] = None,
    enforce_terminal_soc: bool = True,
    terminal_soc_penalty_coef: float = 0.0,
) -> dict:
    """
    Solve perfect-foresight MILP for one horizon.

    Args:
        prices: shape (T,), EUR/MWh prices at 15-min resolution
        cfg: BatteryConfig
        soc_init: starting SoC fraction (default: cfg.soc_initial)
        enforce_terminal_soc: if True, hard-constrain s[T] >= s[0]
        terminal_soc_penalty_coef: μ — coefficient for soft terminal penalty
            (only used when enforce_terminal_soc=False)

    Returns:
        dict with keys:
            charge (T,), discharge (T,), soc (T+1,) — normalized [0,1]
            action (T,) — (discharge - charge) / P_max, ∈ [-1, 1]
            revenue (float), net_revenue (float), status (str)
    """
    if soc_init is None:
        soc_init = cfg.soc_initial

    T = len(prices)
    dt = cfg.hours_per_mtu
    E = cfg.energy_capacity_mwh
    P = cfg.power_capacity_mw
    eta_c = cfg.charge_efficiency
    eta_d = cfg.discharge_efficiency
    lam = cfg.degradation_cost_eur_per_mwh_throughput

    c = cp.Variable(T, nonneg=True)  # charge power (MW)
    d = cp.Variable(T, nonneg=True)  # discharge power (MW)
    s = cp.Variable(T + 1)           # energy stored (MWh)
    z = cp.Variable(T, boolean=True) # 1 = charging at t

    revenue = cp.sum(cp.multiply(prices, d - c)) * dt
    degradation = lam * cp.sum(c + d) * dt
    objective_expr = revenue - degradation

    if not enforce_terminal_soc and terminal_soc_penalty_coef > 0:
        terminal_penalty = terminal_soc_penalty_coef * cp.abs(s[T] - soc_init * E)
        objective_expr = objective_expr - terminal_penalty

    objective = cp.Maximize(objective_expr)

    constraints = [
        s[0] == soc_init * E,
        s >= cfg.soc_min * E,
        s <= cfg.soc_max * E,
        c <= P * z,
        d <= P * (1 - z),
    ]

    for t in range(T):
        constraints.append(
            s[t + 1] == s[t] + (eta_c * c[t] - d[t] / eta_d) * dt
        )

    if enforce_terminal_soc:
        constraints.append(s[T] >= soc_init * E)

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.HIGHS, verbose=False)
    except cp.error.SolverError as e:
        logger.error("HiGHS solver error: %s", e)
        return _infeasible_result(T, prob.status)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        logger.warning("MILP status: %s — returning zeros", prob.status)
        return _infeasible_result(T, prob.status)

    c_val = np.maximum(c.value, 0.0)
    d_val = np.maximum(d.value, 0.0)
    s_val = s.value / E  # normalize to SoC fraction

    gross_revenue = float(np.sum(prices * (d_val - c_val)) * dt)
    throughput = float(np.sum(c_val + d_val) * dt)
    net_revenue = gross_revenue - lam * throughput

    return {
        "charge":      c_val,
        "discharge":   d_val,
        "soc":         s_val,
        "action":      (d_val - c_val) / P,
        "revenue":     gross_revenue,
        "net_revenue": net_revenue,
        "throughput":  throughput,
        "status":      prob.status,
    }


def _infeasible_result(T: int, status: str) -> dict:
    return {
        "charge":      np.zeros(T),
        "discharge":   np.zeros(T),
        "soc":         np.full(T + 1, np.nan),
        "action":      np.zeros(T),
        "revenue":     0.0,
        "net_revenue": 0.0,
        "throughput":  0.0,
        "status":      status,
    }
