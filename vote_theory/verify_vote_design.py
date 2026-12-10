"""Recompute vote_design.json using deterministic scalar arithmetic."""

import argparse
import json
import math
from pathlib import Path


DESIGN_PATH = Path(__file__).with_name("vote_design.json")
GRID_INTERVALS = 20_000
CORE_RADIUS_FRACTION = 0.25
OCCUPATION_FRACTION = 0.75
LEVEL_FRACTIONS = {"below_separator": 0.75, "separator": 1.0, "above_separator": 1.25}
SYMMETRIC_PARAMETERS = {"lambda": 4.0, "p_herder": 1.0, "q_independent": 0.5}
ASYMMETRIC_PARAMETERS = {"lambda": 4.0, "p_herder": 0.9, "q_independent": 0.9}
FAMILY_CENTER = 0.73
FAMILY_HALF_WIDTH = 0.20
FAMILY_AMPLITUDES = (0.0, 0.02, 0.04, 0.06)


def response(parameters, shift=None):
    """Return Q and Q' for the published mixture, optionally composed with a bump."""
    slope = parameters["lambda"]
    herder = parameters["p_herder"]
    independent = parameters["q_independent"]

    def evaluate(x):
        input_x, input_slope = x, 1.0
        if shift is not None:
            center = shift["center"]
            width = shift["half_width"]
            amplitude = shift["amplitude"]
            u = (x - center) / width
            if abs(u) < 1.0:
                inverse = 1.0 / (1.0 - u * u)
                bump = math.exp(1.0 - inverse)
                input_x += amplitude * bump
                input_slope -= amplitude * 2.0 * u * inverse**2 * bump / width
        t = math.tanh(slope * (input_x - 0.5))
        value = (1.0 - herder) * independent + 0.5 * herder * (1.0 + t)
        derivative = 0.5 * herder * slope * (1.0 - t * t) * input_slope
        return value, derivative

    return evaluate


def bisect(function, left, right):
    a, b = function(left), function(right)
    if a == 0.0:
        return left
    if b == 0.0:
        return right
    if a * b > 0.0:
        raise ValueError("Root bracket must straddle zero")
    for _ in range(60):
        middle = 0.5 * (left + right)
        value = function(middle)
        if value == 0.0 or middle in (left, right):
            return middle
        if (value > 0.0) == (a > 0.0):
            left, a = middle, value
        else:
            right = middle
    return 0.5 * (left + right)


def find_roots(parameters, evaluate):
    # The unmodified tanh mixture has at most three fixed points. Its
    # two derivative-one points give monotonicity brackets for Q(x)-x.
    slope = parameters["lambda"]
    height = parameters["p_herder"] * slope / 2.0
    turning_offset = math.acosh(math.sqrt(height)) / slope
    turning = (0.0, 0.5 - turning_offset, 0.5 + turning_offset, 1.0)
    return tuple(bisect(lambda x: evaluate(x)[0] - x, left, right)
                 for left, right in zip(turning, turning[1:]))


def directional_metrics(evaluate, source, separator, target, sign):
    # Reflect the downward problem to an upward problem.
    def coordinate(x):
        return x if sign == 1 else 1.0 - x

    start = coordinate(source)
    lo, hi = coordinate(separator), coordinate(target)

    def derivative_numerator(x):
        value, slope = evaluate(coordinate(x))
        return coordinate(value) - start - (x - start) * slope

    minima = []
    previous_x = lo
    previous_sign = derivative_numerator(lo)
    for index in range(1, GRID_INTERVALS + 1):
        x = lo + (hi - lo) * index / GRID_INTERVALS
        current_sign = derivative_numerator(x)
        if current_sign:
            if previous_sign < 0.0 < current_sign:
                minima.append(bisect(derivative_numerator, previous_x, x))
            previous_x, previous_sign = x, current_sign
    if len(minima) != 1:
        raise ValueError(f"Expected one grid-detected minimum, got {len(minima)}")
    cut = minima[0]
    m_c = coordinate(cut)
    q_c = evaluate(m_c)[0]
    levels = {}
    for name, fraction in LEVEL_FRACTIONS.items():
        level = start + fraction * (lo - start)
        if not start < level < hi:
            raise ValueError(f"Level outside the source-to-target interval: {name}")
        levels[name] = {
            "b": separator if name == "separator" else coordinate(level),
            "z_b": (level - start) / (1.0 - start),
        }
    return {
        "m_c": m_c,
        "q_c": q_c,
        "y": (cut - start) / (coordinate(q_c) - start),
        "grid_local_minima": len(minima),
        "source_reset_threshold": (source + separator) / 2.0,
        "thresholds": levels,
    }


def build_model(parameters, shift=None):
    base = response(parameters)
    roots = find_roots(parameters, base)
    low, separator, high = roots
    if shift is not None:
        center, width = shift["center"], shift["half_width"]
        amplitude = shift["amplitude"]
        if not separator < center - width < center + width < high:
            raise ValueError("Bump support must be strictly in the upper interval")
        if not 0.0 <= amplitude < width * math.e / 8.0:
            raise ValueError("Bump amplitude violates monotonicity bound")
    evaluate = response(parameters, shift)
    return {
        "parameters": parameters,
        "input_bump": shift,
        "roots": dict(zip(("x_minus", "x_u", "x_plus"), roots)),
        "root_slopes": dict(zip(("x_minus", "x_u", "x_plus"),
                               (evaluate(root)[1] for root in roots))),
        "core_half_widths": {
            "minus": CORE_RADIUS_FRACTION * (separator - low),
            "plus": CORE_RADIUS_FRACTION * (high - separator),
        },
        "minus_to_plus": directional_metrics(evaluate, low, separator, high, 1),
        "plus_to_minus": directional_metrics(evaluate, high, separator, low, -1),
    }


def build_design():
    family = {
        name: build_model(SYMMETRIC_PARAMETERS, {
            "amplitude": amplitude, "center": FAMILY_CENTER, "half_width": FAMILY_HALF_WIDTH,
        })
        for name, amplitude in zip(("reference", "upper_a", "upper_b", "upper_c"), FAMILY_AMPLITUDES)
    }
    upward = [model["minus_to_plus"]["y"] for model in family.values()]
    if any(left <= right for left, right in zip(upward, upward[1:])):
        raise ValueError("Upper modifications must strictly decrease the upward secant share")
    if len({model["plus_to_minus"]["y"] for model in family.values()}) != 1:
        raise ValueError("Lower direction must stay unchanged")
    return {
        "settings": {
            "grid_intervals_per_direction": GRID_INTERVALS,
            "core_radius_fraction": CORE_RADIUS_FRACTION,
            "occupation_fraction": OCCUPATION_FRACTION,
            "threshold_fractions_of_source_to_separator_gap": LEVEL_FRACTIONS,
        },
        "symmetric": build_model(SYMMETRIC_PARAMETERS),
        "asymmetric": build_model(ASYMMETRIC_PARAMETERS),
        "upper_support_family": family,
    }


def check(actual, expected, path="design"):
    if type(actual) is not type(expected):
        raise ValueError(f"{path}: expected {type(expected).__name__}")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{path}: keys differ: {actual.keys() ^ expected.keys()}")
        for key in expected:
            check(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=2e-12, abs_tol=2e-13):
            raise ValueError(f"{path}: got {actual}, recomputed {expected}")
    elif actual != expected:
        raise ValueError(f"{path}: got {actual}, recomputed {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="Print a fresh design to stdout")
    args = parser.parse_args()
    design = build_design()
    if args.print:
        print(json.dumps(design, indent=2, allow_nan=False))
    else:
        check(json.loads(DESIGN_PATH.read_text(encoding="utf-8")), design)
        print(f"Verified every field of {DESIGN_PATH.name}")


if __name__ == "__main__":
    main()
