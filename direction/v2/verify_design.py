#!/usr/bin/env python3
"""Deterministically regenerate and check the directional drift design."""

import json
import math
import argparse
from pathlib import Path

import numpy as np
from mpmath import iv
from scipy.optimize import brentq, minimize_scalar


HERE = Path(__file__).resolve().parent
KP, KM = 1.2, 1.0
SUPPORT_FRACTION = 0.05
GRID_SIZE = 200_001


def f0(x):
    z = np.tanh(x)
    return KP * np.exp(z) - KM * np.exp(-z)


def a0(x):
    z = np.tanh(x)
    return KP * np.exp(z) + KM * np.exp(-z)


def f0_prime(x):
    z = np.tanh(x)
    return a0(x) * (1 - z * z)


ROOTS = np.array(
    [
        brentq(lambda x: float(f0(x) - x), left, right, xtol=1e-14)
        for left, right in ((-4, -1), (-1, 0), (2, 4))
    ]
)
J1, JU, J2 = ROOTS


def cutoff(x, left, right):
    """C-infinity bump on (left, right), normalized to one at its center."""
    x = np.asarray(x, dtype=float)
    u = (x - left) / (right - left)
    value = np.zeros_like(x)
    inside = (u > 0) & (u < 1)
    v = u[inside]
    value[inside] = np.exp(4 - 1 / (v * (1 - v)))
    return value


def cutoff_prime(x, left, right):
    width = right - left
    x = np.asarray(x, dtype=float)
    u = (x - left) / width
    b = cutoff(x, left, right)
    derivative = np.zeros_like(x)
    inside = (u > 0) & (u < 1)
    v = u[inside]
    derivative[inside] = b[inside] * (1 - 2 * v) / (
        width * v**2 * (1 - v) ** 2
    )
    return derivative


def parameters(direction, epsilon=0.0, support_override=None):
    if support_override is not None:
        return tuple(map(float, support_override))
    if direction == "1_to_2":
        if epsilon >= 0:
            left, right = JU + 0.03, 1.5
        else:
            left, right = JU + SUPPORT_FRACTION * (J2 - JU), J2 - SUPPORT_FRACTION * (
                J2 - JU
            )
    else:
        left, right = J1 + SUPPORT_FRACTION * (JU - J1), JU - SUPPORT_FRACTION * (
            JU - J1
        )
    return float(left), float(right)


def drift(x, direction, epsilon, support_override=None):
    left, right = parameters(direction, epsilon, support_override)
    base = f0(x)
    return base + epsilon * (base - x) * cutoff(x, left, right)


def drift_prime(x, direction, epsilon, support_override=None):
    left, right = parameters(direction, epsilon, support_override)
    base = f0(x)
    bump = cutoff(x, left, right)
    return f0_prime(x) + epsilon * (
        (f0_prime(x) - 1) * bump + (base - x) * cutoff_prime(x, left, right)
    )


def local_minima(direction, epsilon, target_direction, support_override=None):
    if target_direction == "1_to_2":
        left, right = JU, J2
        ratio = lambda x: (x - J1) / (
            drift(x, direction, epsilon, support_override) - J1
        )
    else:
        left, right = J1, JU
        ratio = lambda x: (J2 - x) / (
            J2 - drift(x, direction, epsilon, support_override)
        )
    grid = np.linspace(left + 1e-9, right - 1e-9, GRID_SIZE)
    values = ratio(grid)
    candidates = []
    for index in np.flatnonzero(
        (values[1:-1] < values[:-2]) & (values[1:-1] < values[2:])
    ) + 1:
        result = minimize_scalar(
            lambda x: float(ratio(x)),
            bounds=(grid[index - 1], grid[index + 1]),
            method="bounded",
            options={"xatol": 1e-14},
        )
        candidates.append({"mc": float(result.x), "y": float(result.fun)})
    return sorted(candidates, key=lambda item: item["mc"])


def exponents(direction, epsilon, target_direction=None, support_override=None):
    target_direction = target_direction or direction
    candidates = local_minima(direction, epsilon, target_direction, support_override)
    if not candidates:
        raise RuntimeError(f"No interior minimum found for {direction}, {epsilon}")
    return min(candidates, key=lambda item: item["y"])


def epsilon_for_y(direction, target, support_override=None):
    def difference(epsilon):
        return exponents(
            direction, epsilon, support_override=support_override
        )["y"] - target

    if direction == "1_to_2":
        bracket = (-0.999, 0.8) if target > exponents(
            direction, 0, support_override=support_override
        )["y"] else (0, 0.8)
    else:
        bracket = (0, 0.4)
    return float(brentq(difference, *bracket, xtol=1e-13))


def rates(x, direction, epsilon, support_override=None):
    value = drift(x, direction, epsilon, support_override)
    total = a0(x)
    return (total + value) / 2, (total - value) / 2


def interval_checks(direction, epsilon, support_override=None):
    """Outward-rounded interval enclosures on a partition of the support."""
    left, right = parameters(direction, epsilon, support_override)
    iv.dps = 30
    width = right - left
    edge_fraction = 1e-5
    cells = 3000
    derivative_lower = math.inf
    rate_lower = math.inf
    rate_upper = -math.inf

    def interval_base(x):
        exp2x = iv.exp(2 * x)
        z = (exp2x - 1) / (exp2x + 1)
        p = iv.mpf("1.2") * iv.exp(z)
        m = iv.exp(-z)
        return p - m, (p + m) * (1 - z**2)

    def record(x, bump, bump_prime):
        base, base_prime = interval_base(x)
        perturbation = iv.mpf(str(epsilon)) * (base - x) * bump
        value = base + perturbation
        derivative = base_prime + iv.mpf(str(epsilon)) * (
            (base_prime - 1) * bump + (base - x) * bump_prime
        )
        total = iv.mpf("1.2") * iv.exp(
            (iv.exp(2 * x) - 1) / (iv.exp(2 * x) + 1)
        ) + iv.exp(-(iv.exp(2 * x) - 1) / (iv.exp(2 * x) + 1))
        plus = (total + value) / 2
        minus = (total - value) / 2
        return derivative, plus, minus

    def absorb(derivative, plus, minus):
        nonlocal derivative_lower, rate_lower, rate_upper
        derivative_lower = min(derivative_lower, float(derivative.a))
        rate_lower = min(rate_lower, float(plus.a), float(minus.a))
        rate_upper = max(rate_upper, float(plus.b), float(minus.b))

    # The endpoint strips use the analytic fact that exp(-1/u)/u^2 is
    # increasing for u < 1/2; this bounds both the bump and its derivative.
    delta = edge_fraction
    edge_bump = math.exp(4 - 1 / (delta * (1 - delta)))
    edge_bump_prime = edge_bump / (width * delta**2 * (1 - delta) ** 2)
    edge_perturbation = abs(epsilon) * (4 + abs(left) + abs(right) + 3) * edge_bump
    edge_derivative_perturbation = abs(epsilon) * (
        4 * edge_bump + (4 + abs(left) + abs(right) + 3) * edge_bump_prime
    )
    for start, end in ((left, left + delta * width), (right - delta * width, right)):
        x = iv.mpf([start, end])
        _, base_derivative = interval_base(x)
        derivative_lower = min(
            derivative_lower,
            float(base_derivative.a) - edge_derivative_perturbation,
        )
        p, m = rates(np.array([start, end]), direction, 0)
        rate_lower = min(rate_lower, float(min(p.min(), m.min())) - edge_perturbation / 2)
        rate_upper = max(rate_upper, float(max(p.max(), m.max())) + edge_perturbation / 2)

    u_left, u_right = edge_fraction, 1 - edge_fraction
    for index in range(cells):
        u0 = u_left + (u_right - u_left) * index / cells
        u1 = u_left + (u_right - u_left) * (index + 1) / cells
        u = iv.mpf([u0, u1])
        x = left + width * u
        bump = iv.exp(4 - 1 / (u * (1 - u)))
        bump_prime = bump * (1 - 2 * u) / (width * u**2 * (1 - u) ** 2)
        absorb(*record(x, bump, bump_prime))

    if derivative_lower <= 0 or rate_lower <= 0:
        raise AssertionError((direction, epsilon, derivative_lower, rate_lower))
    return {
        "support": [left, right],
        "partition_cells": cells,
        "derivative_lower_bound": derivative_lower,
        "rate_lower_bound": rate_lower,
        "rate_upper_bound": rate_upper,
        "global_rate_lower_bound": min(rate_lower, math.exp(-1)),
        "global_rate_upper_bound": max(rate_upper, KP * math.e),
        "derivative_sample_minimum": float(
            np.min(
                drift_prime(
                    np.linspace(left, right, 40_001), direction, epsilon
                )
            )
        ),
    }


def make_member(name, direction, target, support_override=None):
    epsilon = epsilon_for_y(direction, target, support_override)
    minima_1to2 = local_minima(
        direction, epsilon, "1_to_2", support_override
    )
    minima_2to1 = local_minima(
        direction, epsilon, "2_to_1", support_override
    )
    if not minima_1to2 or not minima_2to1:
        raise RuntimeError(f"Missing directional minimum for {name}")
    minimum_1to2 = min(minima_1to2, key=lambda item: item["y"])
    minimum_2to1 = min(minima_2to1, key=lambda item: item["y"])
    assert JU < minimum_1to2["mc"] < J2
    assert J1 < minimum_2to1["mc"] < JU
    assert all(JU < item["mc"] < J2 for item in minima_1to2)
    assert all(J1 < item["mc"] < JU for item in minima_2to1)
    slopes = drift_prime(ROOTS, direction, epsilon, support_override)
    checks = interval_checks(direction, epsilon, support_override)
    member = {
        "name": name,
        "changed_direction": direction,
        "epsilon": epsilon,
        "support": checks.pop("support"),
        "roots": ROOTS.tolist(),
        "root_slopes": slopes.tolist(),
        "unstable_root_slope_change": float(slopes[1] - f0_prime(JU)),
        "mc_1to2": minimum_1to2["mc"],
        "y_1to2": minimum_1to2["y"],
        "mc_2to1": minimum_2to1["mc"],
        "y_2to1": minimum_2to1["y"],
        "local_minima_1to2": minima_1to2,
        "local_minima_2to1": minima_2to1,
        "verification": checks,
    }
    if name == "right_4":
        member["single_minimum_design_status"] = (
            "numeric: exactly one local minimum detected by the deterministic "
            "dense-grid bracket scan; not an interval-certified critical-point count"
        )
        assert len(minima_1to2) == 1
    return member


def old_shapes():
    designs = json.loads(
        (HERE.parent.parent / "nucleation/drift/model_design.json").read_text()
    )
    variants = (
        ("E3.s_pos", designs["E3"]["s_pos"]),
        ("E3.baseline", designs["E3"]["baseline"]),
        ("E3.s_neg_single", designs["E3"]["s_neg_single"]),
        ("E3.s_neg", designs["E3"]["s_neg"]),
    )
    entries = []
    x = np.linspace(J1, JU, GRID_SIZE)
    for name, model in variants:
        s, xc, sigma = (model[key] for key in ("s", "xc", "sigma_b"))
        bump = np.exp(-0.5 * ((x - xc) / sigma) ** 2)
        base = f0(x)
        value = base + s * (base - x) * bump
        plus_delta = (value - base) / 2
        minus_delta = -plus_delta
        root_slope = f0_prime(JU) + s * math.exp(
            -0.5 * ((JU - xc) / sigma) ** 2
        ) * (
            f0_prime(JU)
            - 1
            - (f0(JU) - JU) * (JU - xc) / sigma**2
        )
        entries.append(
            {
                "name": name,
                "drift_sup_abs_change_on_j1_ju": float(np.max(np.abs(value - base))),
                "k_plus_sup_abs_change_on_j1_ju": float(np.max(np.abs(plus_delta))),
                "k_minus_sup_abs_change_on_j1_ju": float(np.max(np.abs(minus_delta))),
                "unstable_root_slope_change": float(root_slope - f0_prime(JU)),
            }
        )
    return entries


def generate():
    right_targets = (0.68, 0.71, 0.77)
    right4_support = [float(JU + 0.001), 2.3]
    left_targets = (0.86, 0.84)
    return {
        "model": {
            "Phi0": 1,
            "k_plus0": KP,
            "k_minus0": KM,
            "f0": "1.2*exp(tanh(x)) - exp(-tanh(x))",
            "a0": "1.2*exp(tanh(x)) + exp(-tanh(x))",
            "roots": ROOTS.tolist(),
            "outer_root_slopes": [float(f0_prime(J1)), float(f0_prime(J2))],
            "unstable_root_slope": float(f0_prime(JU)),
            "support_fraction_of_interval": SUPPORT_FRACTION,
            "bump": "exp(4 - 1/(u*(1-u))) for 0<u<1; zero otherwise",
            "perturbation": "f_epsilon = f0 + epsilon*(f0-x)*bump",
            "rates": "k_plus=(a0+f_epsilon)/2; k_minus=(a0-f_epsilon)/2",
        },
        "right_supported_family": [
            make_member(f"right_{index}", "1_to_2", target)
            for index, target in enumerate(right_targets, 1)
        ] + [make_member("right_4", "1_to_2", 0.79, right4_support)],
        "left_supported_mirror_family": [
            make_member(f"left_{index}", "2_to_1", target)
            for index, target in enumerate(left_targets, 1)
        ],
        "figure3_four_shape_differences_on_j1_ju": old_shapes(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write",
        action="store_true",
        help="regenerate and replace the compact design JSON",
    )
    args = parser.parse_args()
    expected = generate()
    destination = HERE / "model_design_compact.json"
    rendered = json.dumps(expected, indent=2, sort_keys=True) + "\n"
    if args.write:
        destination.write_text(rendered)
        print("wrote", destination)
        return
    stored = json.loads(destination.read_text())
    if stored != expected:
        raise SystemExit("design JSON does not match deterministic regeneration")
    print("verified", destination)


if __name__ == "__main__":
    main()
