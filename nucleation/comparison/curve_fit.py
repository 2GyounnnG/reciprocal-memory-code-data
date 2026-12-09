#!/usr/bin/env python3
"""Logistic fit and parent-level intervals copied from the round-four analysis."""

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ENDPOINTS = ("mc10", "mc100", "near10", "near100")


def wilson(successes, total, z=1.959963984540054):
    if total == 0:
        return [None, None]
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator
    return [max(0.0, centre - half), min(1.0, centre + half)]


def proportion(count, n):
    return {
        "count": int(count), "n": int(n), "fraction": float(count / n) if n else None,
        "wilson95": wilson(count, n),
    }


def stat(point, draws):
    available = np.asarray(draws, dtype=float)
    available = available[np.isfinite(available)]
    value = float(point) if point is not None and np.isfinite(point) else None
    interval = np.quantile(available, [0.025, 0.975]).tolist() if available.size and value is not None else None
    return {"value": value, "ci95": interval, "bootstrap_valid": int(available.size)}


def logistic(x, hits, n):
    """Return log ell50 and slope on log ell, or NaN when not identified."""
    failures = np.flatnonzero(hits < n)
    successes = np.flatnonzero(hits)
    if not len(successes) or not len(failures) or failures[-1] <= successes[0]:
        return np.nan, np.nan
    centre = x.mean()
    scale = np.ptp(x)
    z = (x - centre) / scale
    design = np.array([np.ones_like(z), z])

    def objective(beta):
        linear = beta @ design
        value = hits @ np.logaddexp(0.0, -linear) + (n - hits) @ np.logaddexp(0.0, linear)
        gradient = design @ (n * expit(linear) - hits)
        return value, gradient

    fit = minimize(objective, [0.0, 10.0], jac=True, method="L-BFGS-B",
                   bounds=[(None, None), (1e-8, None)], options={"ftol": 1e-13})
    intercept, slope = fit.x
    if not fit.success or slope <= 1e-7:
        return np.nan, np.nan
    return centre - scale * intercept / slope, slope / scale

