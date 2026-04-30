"""
Empirical forecast residual distribution.

Residuals e[t] = price_realized[t] - price_forecast[t] computed on the training set
are saved and used to inject realistic noise during PPO training.

The distribution has fat tails (energy markets always do) — we store the raw
empirical samples and draw from them directly rather than fitting a parametric model.
"""

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def save_residuals(residuals: np.ndarray, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, residuals.astype(np.float32))
    logger.info(
        "Saved %d residuals to %s  (mean=%.2f, std=%.2f, p5=%.1f, p95=%.1f)",
        len(residuals), p,
        float(np.mean(residuals)), float(np.std(residuals)),
        float(np.percentile(residuals, 5)), float(np.percentile(residuals, 95)),
    )


def load_residuals(path: str) -> np.ndarray:
    return np.load(path).astype(np.float32)


def sample_noise(
    residuals: np.ndarray,
    shape: tuple,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Draw i.i.d. noise samples from the empirical residual distribution.

    Args:
        residuals: 1-D array of historical forecast errors
        shape: output shape e.g. (96,) or (n_samples, 96)
        rng: numpy Generator (or None → default)

    Returns:
        np.ndarray of requested shape
    """
    rng = rng or np.random.default_rng()
    idx = rng.integers(0, len(residuals), size=shape)
    return residuals[idx]


def describe_residuals(residuals: np.ndarray) -> dict:
    """Summary statistics useful for validating the noise model."""
    return {
        "n":    len(residuals),
        "mean": float(np.mean(residuals)),
        "std":  float(np.std(residuals)),
        "p1":   float(np.percentile(residuals, 1)),
        "p5":   float(np.percentile(residuals, 5)),
        "p25":  float(np.percentile(residuals, 25)),
        "p50":  float(np.percentile(residuals, 50)),
        "p75":  float(np.percentile(residuals, 75)),
        "p95":  float(np.percentile(residuals, 95)),
        "p99":  float(np.percentile(residuals, 99)),
        "min":  float(np.min(residuals)),
        "max":  float(np.max(residuals)),
    }
