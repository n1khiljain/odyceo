"""Evaluation metrics: revenue, optimality gap, cycles, SoC stats."""

import numpy as np
import pandas as pd
from typing import Dict


def compute_metrics(
    daily_results: Dict[str, list],
    oracle_revenues: np.ndarray,
) -> pd.DataFrame:
    """
    Aggregate per-day results into a summary DataFrame.

    daily_results: {method_name: [revenue_day0, revenue_day1, ...]}
    oracle_revenues: perfect-foresight revenues for the same days

    Returns a DataFrame with one row per method, columns:
      revenue_total, revenue_mean, revenue_std, revenue_p5, revenue_p95,
      optimality_gap_mean, optimality_gap_std
    """
    rows = []
    oracle_mean = float(np.mean(oracle_revenues))

    for method, revenues in daily_results.items():
        rev = np.array(revenues)
        gap = (oracle_revenues - rev) / np.clip(oracle_revenues, 1, None)
        rows.append({
            "method":              method,
            "revenue_total":       float(rev.sum()),
            "revenue_mean":        float(rev.mean()),
            "revenue_std":         float(rev.std()),
            "revenue_p5":          float(np.percentile(rev, 5)),
            "revenue_p95":         float(np.percentile(rev, 95)),
            "optimality_gap_mean": float(gap.mean()),
            "optimality_gap_std":  float(gap.std()),
            "pct_of_oracle":       float(rev.mean() / max(oracle_mean, 1e-6) * 100),
        })

    return pd.DataFrame(rows).set_index("method")


def cycle_count(charges: np.ndarray, cfg_energy_mwh: float, dt: float = 0.25) -> float:
    """Number of equivalent full cycles (total throughput / 2*E_cap)."""
    throughput = np.sum(charges) * dt
    return throughput / (2 * cfg_energy_mwh)


def soc_stats(soc_trajectory: np.ndarray) -> dict:
    return {
        "soc_mean":     float(np.mean(soc_trajectory)),
        "soc_std":      float(np.std(soc_trajectory)),
        "pct_at_min":   float(np.mean(soc_trajectory <= 0.11)),
        "pct_at_max":   float(np.mean(soc_trajectory >= 0.89)),
    }
