#!/usr/bin/env python3
"""Deterministic roots, frozen Poisson bounds, and training constants."""

import json
import math
from fractions import Fraction
from pathlib import Path


LN10 = math.log(10)


def bisect(function, left, right):
    f_left = function(left)
    f_right = function(right)
    if f_left == 0:
        return left
    if f_right == 0:
        return right
    if f_left * f_right > 0:
        raise ValueError(f"Missing sign change on [{left}, {right}]")
    for _ in range(80):
        middle = (left + right) / 2
        if middle in (left, right):
            break
        f_middle = function(middle)
        if f_middle == 0:
            return middle
        if f_left * f_middle < 0:
            right = middle
        else:
            left = middle
            f_left = f_middle
    return (left + right) / 2


def rates(x, plus, minus, g):
    field = (g / 2) * math.tanh(x)
    return plus * math.exp(field), minus * math.exp(-field)


def drift(x, plus, minus, g):
    a_plus, a_minus = rates(x, plus, minus, g)
    return a_plus - a_minus


def slope(x, plus, minus, g):
    activity = sum(rates(x, plus, minus, g))
    return (g / 2) * activity / math.cosh(x) ** 2


def activity_upper_bound(plus, minus, g):
    factor = math.exp(g / 2)
    return max(plus * factor + minus / factor, plus / factor + minus * factor)


def slope_peak(plus, minus, g):
    bias = math.log(plus / minus) / 2

    def log_slope_derivative(z):
        return -2 * z / (1 - z * z) + (g / 2) * math.tanh(bias + (g / 2) * z)

    z = bisect(log_slope_derivative, -0.999, 0.999)
    return math.atanh(z)


def unit_slope_points(plus, minus, g):
    peak = slope_peak(plus, minus, g)
    return (
        bisect(lambda x: slope(x, plus, minus, g) - 1, -8, peak),
        bisect(lambda x: slope(x, plus, minus, g) - 1, peak, 8),
    )


def fixed_points(plus, minus, g):
    left, right = unit_slope_points(plus, minus, g)
    brackets = ((-8, left), (left, right), (right, 8))
    return [bisect(lambda x: drift(x, plus, minus, g) - x, a, b) for a, b in brackets]


def exp_bounds(x):
    if x < 0:
        lower, upper = exp_bounds(-x)
        return 1 / upper, 1 / lower
    term = Fraction(1)
    partial = term
    for n in range(1, 41):
        term *= x / n
        partial += term
    tail = term * x / 41 / (1 - x / 42)
    return partial, partial + tail


def check_root_brackets(plus, minus):
    points = ("-2.3", "-2.1", "-0.2", "-0.1", "2.8", "3") if plus != minus else ("2.2", "2.4")
    expected = (1, -1, -1, 1, 1, -1) if plus != minus else (1, -1)
    a, b = Fraction(str(plus)), Fraction(str(minus))
    intervals = {}
    for text, sign in zip(points, expected):
        x = Fraction(text)
        e_low, e_high = exp_bounds(2 * x)
        z_low, z_high = (e_low - 1) / (e_low + 1), (e_high - 1) / (e_high + 1)
        low = exp_bounds(z_low)[0]
        high = exp_bounds(z_high)[1]
        f_low, f_high = a * low - b / low - x, a * high - b / high - x
        assert (f_low > 0 if sign > 0 else f_high < 0), text
        intervals[text] = [float(f_low), float(f_high)]
    return intervals


def critical_secant(plus, minus, g, roots):
    start, unstable, terminal = roots

    def tangency(x):
        return drift(x, plus, minus, g) - start - (x - start) * slope(x, plus, minus, g)

    cut = bisect(tangency, unstable, terminal)
    flux = drift(cut, plus, minus, g)
    return {"m_c": cut, "q_c": flux, "y_c": (cut - start) / (flux - start)}


def frozen_sigma(t, activity, recent_lag=0):
    variance = activity * (1 / (1 + recent_lag) - 1 / (1 + t))
    return math.sqrt(variance) / (math.log1p(t) - math.log1p(recent_lag))


def poisson_kernel_cumulant_series(value):
    """Return integral_0^1 (exp(value*z)-1-value*z)/z**2 dz and its derivative."""
    term = value * value / 2
    derivative_term = value
    terms = []
    derivative_terms = []
    for n in range(2, 101):
        terms.append(term / (n - 1))
        derivative_terms.append(derivative_term / (n - 1))
        term *= value / (n + 1)
        derivative_term *= value / n
    return math.fsum(terms), math.fsum(derivative_terms)


def frozen_grid_bound(plus, minus, radius, start, end, dt):
    """Upper bound on frozen continuous exit, with a relative shot-noise envelope."""
    blocks = math.ceil((end - start) / dt)
    drift_abs = abs(plus - minus)

    def one_sign(directional, opposite):
        threshold = (
            radius * math.log1p(start)
            - opposite * math.log1p(dt)
            - drift_abs * dt / (1 + start)
        )

        def cumulant(lam):
            positive, positive_derivative = poisson_kernel_cumulant_series(lam)
            negative, negative_derivative = poisson_kernel_cumulant_series(-lam)
            exponent = (
                directional * positive
                + opposite * negative
                + directional * dt * math.expm1(lam)
                - lam * threshold
            )
            derivative = (
                directional * positive_derivative
                - opposite * negative_derivative
                + directional * dt * math.exp(lam)
                - threshold
            )
            return exponent, derivative

        if cumulant(0)[1] >= 0:
            return 0
        lam = bisect(lambda x: cumulant(x)[1], 0, 8)
        return cumulant(lam)[0]

    log_positive = one_sign(plus, minus)
    log_negative = one_sign(minus, plus)
    return min(1, blocks * (math.exp(log_positive) + math.exp(log_negative)))


def narrow_frozen_sufficiency(plus, minus, radius=0.02):
    dt, lam = 0.01, 51
    exponent = lam * radius
    activity = plus + minus
    drift_abs = abs(plus - minus)

    def one_sign(directional, opposite):
        return (
            lam * (opposite * math.log1p(dt) + drift_abs * dt)
            + activity * (math.expm1(lam) - lam)
            + directional * dt * math.expm1(lam)
        )

    constant = max(one_sign(plus, minus), one_sign(minus, plus))
    grid_sum_factor = 1 + 1 / (dt * (exponent - 1))
    required_log_start = (constant + math.log(4 * grid_sum_factor)) / (exponent - 1)
    return required_log_start / 2


def burst_exclusion(plus, minus, g, radius=0.02):
    dt = 0.05
    bound = activity_upper_bound(plus, minus, g)
    min_rate = min(plus, minus) * math.exp(-g / 2)
    log_s_endpoints = [10, 1e9]

    def log_exit_trials_lower(x):
        max_count = 2 * radius * (1 + dt) * (x + math.log(3)) + 1
        return x - math.log(2 * dt) - bound * dt - max_count * math.log(
            max_count / (min_rate * dt)
        )

    return {
        "dt": dt,
        "log_s_interval": log_s_endpoints,
        "endpoint_lower_bounds_log_n_times_p": [
            log_exit_trials_lower(x) for x in log_s_endpoints
        ],
    }


def phase_numbers(j, unstable, turning, peak, params, cut, source_orientation):
    plus, minus, g = params
    a_plus, a_minus = rates(j, *params)
    activity = a_plus + a_minus
    sigma_prefactor = math.sqrt(activity)
    radius = 1.5
    unit_pipe_peak = min(j + 1, max(j - 1, peak))
    wide_pipe_peak = min(j + radius, max(j - radius, peak))
    basin_facing_edge = j + source_orientation * radius
    contraction = abs((drift(basin_facing_edge, *params) - j) / radius)
    if not (j + radius <= peak or j - radius >= peak):
        raise ValueError("Chord calculation needs the whole tube on one side of the peak")
    max_drift_offset = max(abs(drift(x, *params) - j) for x in (j - radius, j + radius))
    noise_margin = (radius - max_drift_offset) / 2
    bound = activity_upper_bound(*params)
    gamma = 2 / noise_margin
    log_c_gamma = math.log(4) + 2 * gamma * bound + bound * math.expm1(3 * gamma)
    log_training_start = max(
        math.log(16), 8 * contraction / (1 - contraction), math.log(8) + log_c_gamma
    )
    history_bound = 8 * math.sqrt(bound) * (
        (1 + contraction) / (1 - contraction) + 1 + 2 / math.sqrt(3)
    )
    physical_flux_difference = abs(cut["q_c"] - j)
    times = (10_000, 100_000, 1_000_000)
    narrow_log_t = 3 * sigma_prefactor / 0.02

    return {
        "j": j,
        "rates": [a_plus, a_minus],
        "activity": activity,
        "sigma_times_log_t": sigma_prefactor,
        "frozen_sigma": {t: frozen_sigma(t, activity) for t in times},
        "frozen_sigma_lag_25": {t: frozen_sigma(t, activity, 25) for t in times},
        "frozen_sigma_at_old_s_for_T_1e6": frozen_sigma(math.log(2 + 1e6) ** 2, activity),
        "radius_1_max_slope": slope(unit_pipe_peak, *params),
        "strict_derivative_radius_supremum": abs(turning - j),
        "strict_basin_chord_radius_supremum": abs(unstable - j),
        "radius_1_5_max_slope": slope(wide_pipe_peak, *params),
        "radius_1_5_max_chord": contraction,
        "radius_1_5_max_drift_offset": max_drift_offset,
        "radius_1_5_edge_restoring_gap": radius - max_drift_offset,
        "narrow_three_sigma_log_t_approx": narrow_log_t,
        "narrow_three_sigma_log10_log10_T_at_old_s_approx": narrow_log_t / (2 * LN10)
        - math.log10(LN10),
        "narrow_frozen_continuous_sufficient_loglog_T_at_old_s": narrow_frozen_sufficiency(
            a_plus, a_minus
        ),
        "frozen_exit_bound_on_0_2T_to_0_6T": {
            tube_radius: {
                t: min(
                    frozen_grid_bound(a_plus, a_minus, tube_radius, 0.2 * t, 0.6 * t, dt)
                    for dt in (0.05, 0.1, 0.2, 0.5)
                )
                for t in times
            }
            for tube_radius in (1, radius)
        },
        "training_bound_radius_1_5": {
            "fixed_noise_margin": noise_margin,
            "sufficient_loglog_S": math.log(log_training_start),
            "entropy_coefficient_of_S_for_p_ge_3_over_4": bound * (1 + 4 * g / 3),
            "A_for_old_history": history_bound,
            "log_C0_for_freeze": (history_bound + 2) / physical_flux_difference,
        },
    }


def model_numbers(plus, minus):
    g = 2
    params = (plus, minus, g)
    roots = fixed_points(*params)
    j1, ju, j2 = roots
    left, right = unit_slope_points(*params)
    peak = slope_peak(*params)
    up = critical_secant(*params, roots)
    reflected = critical_secant(minus, plus, g, [-j2, -ju, -j1])
    down = {"m_c": -reflected["m_c"], "q_c": -reflected["q_c"], "y_c": reflected["y_c"]}
    return {
        "params_kplus_kminus_g": params,
        "roots": roots,
        "root_bracket_drift_residuals": check_root_brackets(plus, minus),
        "slope_peak": peak,
        "unit_slope_points": [left, right],
        "up": up,
        "down": down,
        "low_phase": phase_numbers(j1, ju, left, peak, params, up, 1),
        "high_phase": phase_numbers(j2, ju, right, peak, params, down, -1),
        "narrow_burst_exclusion": burst_exclusion(*params),
    }


def saddle_node():
    def at_left_minimum(g):
        x, _ = unit_slope_points(1.2, 1, g)
        return drift(x, 1.2, 1, g) - x

    return bisect(at_left_minimum, 1.33, 1.36)


def main():
    radius = 0.02
    jump_threshold = 1 / (2 * radius)
    result = {
        "status": "数值",
        "method": "Deterministic bisection, Poisson power series and analytic bounds",
        "asymmetric_saddle_node_g": saddle_node(),
        "narrow_single_jump_log_t_threshold_total_width": jump_threshold,
        "narrow_single_jump_log_t_threshold_radius": 1 / radius,
        "narrow_single_jump_log10_T_at_old_s": math.sqrt(math.expm1(jump_threshold)) / LN10,
        "asymmetric_g2": model_numbers(1.2, 1),
        "symmetric_g2": model_numbers(1, 1),
    }
    target = Path(__file__).resolve().parent / "generated_numbers.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
