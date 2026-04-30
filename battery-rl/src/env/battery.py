"""
Battery state machine: SoC dynamics and feasibility clipping.

Used by both the Gym environment (step-by-step) and to validate MILP solutions.

SoC update (per MTU, MWh stored):
    s[t+1] = s[t] + (eta_c * P_charge[t] - P_discharge[t] / eta_d) * dt
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import yaml


@dataclass
class BatteryConfig:
    energy_capacity_mwh: float = 100.0
    power_capacity_mw: float = 50.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_initial: float = 0.50
    max_cycles_per_day: float = 2.0
    degradation_cost_eur_per_mwh_throughput: float = 5.0
    mtu_minutes: int = 15
    hours_per_mtu: float = 0.25

    @classmethod
    def from_yaml(cls, path: str) -> "BatteryConfig":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @property
    def e_min(self) -> float:
        return self.soc_min * self.energy_capacity_mwh

    @property
    def e_max(self) -> float:
        return self.soc_max * self.energy_capacity_mwh

    @property
    def e_initial(self) -> float:
        return self.soc_initial * self.energy_capacity_mwh

    @property
    def round_trip_efficiency(self) -> float:
        return self.charge_efficiency * self.discharge_efficiency


class Battery:
    """
    Stateful battery simulator.

    Action convention (matches RL policy output):
        a ∈ [-1, 1]
        a < 0 → charge at |a| * P_max
        a > 0 → discharge at a * P_max
        a = 0 → idle

    All power in MW, energy in MWh, time in hours.
    """

    def __init__(self, config: BatteryConfig):
        self.cfg = config
        self.soc: float = config.soc_initial  # normalized [0, 1]

    def reset(self, soc: float = None) -> None:
        self.soc = soc if soc is not None else self.cfg.soc_initial

    def clip_action(self, a: float) -> Tuple[float, float]:
        """
        Clip action a ∈ [-1, 1] to the feasible range given current SoC.

        Returns:
            p_charge, p_discharge  (MW, both >= 0, mutually exclusive)
        """
        cfg = self.cfg
        dt = cfg.hours_per_mtu
        E = cfg.energy_capacity_mwh

        if a < 0:  # charge
            p_charge_max = min(
                cfg.power_capacity_mw,
                (cfg.soc_max - self.soc) * E / (cfg.charge_efficiency * dt),
            )
            p_charge = min(abs(a) * cfg.power_capacity_mw, p_charge_max)
            p_charge = max(p_charge, 0.0)
            return p_charge, 0.0
        elif a > 0:  # discharge
            p_discharge_max = min(
                cfg.power_capacity_mw,
                (self.soc - cfg.soc_min) * E * cfg.discharge_efficiency / dt,
            )
            p_discharge = min(a * cfg.power_capacity_mw, p_discharge_max)
            p_discharge = max(p_discharge, 0.0)
            return 0.0, p_discharge
        else:
            return 0.0, 0.0

    def step(self, a: float, price: float) -> Tuple[float, float, float]:
        """
        Execute one MTU.

        Args:
            a: action ∈ [-1, 1]
            price: realized DAM price (EUR/MWh)

        Returns:
            reward (EUR), p_charge (MW), p_discharge (MW)
        """
        cfg = self.cfg
        dt = cfg.hours_per_mtu

        p_charge, p_discharge = self.clip_action(a)

        energy_in  = cfg.charge_efficiency * p_charge * dt
        energy_out = p_discharge * dt / cfg.discharge_efficiency

        self.soc = self.soc + (energy_in - energy_out) / cfg.energy_capacity_mwh
        self.soc = float(np.clip(self.soc, cfg.soc_min, cfg.soc_max))

        throughput = (p_charge + p_discharge) * dt
        reward = (
            price * p_discharge * dt
            - price * p_charge * dt
            - cfg.degradation_cost_eur_per_mwh_throughput * throughput
        )

        return reward, p_charge, p_discharge

    def simulate_schedule(
        self,
        charges: np.ndarray,
        discharges: np.ndarray,
        prices: np.ndarray,
        soc_init: float = None,
    ) -> dict:
        """
        Replay a fixed charge/discharge schedule (e.g. from MILP).

        Args:
            charges:    shape (T,), MW
            discharges: shape (T,), MW
            prices:     shape (T,), EUR/MWh
            soc_init:   starting SoC fraction (default: cfg.soc_initial)

        Returns:
            dict with keys: soc_trajectory, revenue, total_throughput
        """
        cfg = self.cfg
        dt = cfg.hours_per_mtu
        T = len(prices)
        soc = soc_init if soc_init is not None else cfg.soc_initial
        soc_traj = np.empty(T + 1)
        soc_traj[0] = soc
        revenue = 0.0
        throughput = 0.0

        for t in range(T):
            p_c = charges[t]
            p_d = discharges[t]
            energy_in  = cfg.charge_efficiency * p_c * dt
            energy_out = p_d * dt / cfg.discharge_efficiency
            soc = float(np.clip(
                soc + (energy_in - energy_out) / cfg.energy_capacity_mwh,
                cfg.soc_min,
                cfg.soc_max,
            ))
            soc_traj[t + 1] = soc
            revenue += (prices[t] * p_d - prices[t] * p_c) * dt
            throughput += (p_c + p_d) * dt

        return {
            "soc_trajectory": soc_traj,
            "revenue": revenue,
            "total_throughput": throughput,
            "net_revenue": revenue - cfg.degradation_cost_eur_per_mwh_throughput * throughput,
        }
