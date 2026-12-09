"""Deterministic selection and verification of the round-six rate functions."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, differential_evolution, minimize_scalar


HERE = Path(__file__).resolve().parent
KP, KM = 1.2, 1.0
SUP_ABS_F0 = max(KP * math.e - KM / math.e, KM * math.e - KP / math.e)


def base(x):
    force = np.exp(np.tanh(x))
    plus, minus = KP * force, KM / force
    return plus - minus, plus + minus


def slope0(x):
    return base(x)[1] / np.cosh(x)**2


ROOTS = np.array([brentq(lambda x: base(x)[0] - x, lo, hi)
                  for lo, hi in [(-4, -1), (-1, 0), (2, 4)]])
J1, JU, J2 = ROOTS
ROOT_SLOPES = slope0(ROOTS)
BOUND_A0 = max(KP * math.e + KM / math.e, KP / math.e + KM * math.e)


def bump(x, xc, sigma):
    return np.exp(-0.5 * ((x - xc) / sigma)**2)


def drift(x, s, xc, sigma):
    f, _ = base(x)
    return f + s * (f - x) * bump(x, xc, sigma)


def derivative(x, s, xc, sigma):
    f, _ = base(x)
    df = slope0(x)
    return df + s * bump(x, xc, sigma) * (df - 1 - (f - x) * (x - xc) / sigma**2)


def rate_model(name, s=0.0, xc=0.0, sigma=1.0, multiplier=1.0, constant=0.0):
    x = np.linspace(JU, J2, 6001)
    ratios = (x - J1) / (drift(x, s, xc, sigma) - J1)
    minima = []
    for i in np.flatnonzero((ratios[1:-1] < ratios[:-2]) & (ratios[1:-1] < ratios[2:])) + 1:
        result = minimize_scalar(lambda v: (v - J1) / (drift(v, s, xc, sigma) - J1),
                                 bounds=(x[i - 1], x[i + 1]), method="bounded",
                                 options={"xatol": 1e-14})
        minima.append([float(result.x), float(result.fun)])
    mc, y = min(minima, key=lambda p: p[1])
    return {
        "name": name, "s": s, "xc": xc, "sigma_b": sigma,
        "a": {"a0_multiplier": multiplier, "constant": constant},
        "thinning_bound": constant if constant else multiplier * BOUND_A0,
        "roots": ROOTS.tolist(),
        "root_slopes": derivative(ROOTS, s, xc, sigma).tolist(),
        "relative_root_slope_changes": (derivative(ROOTS, s, xc, sigma) / ROOT_SLOPES - 1).tolist(),
        "secant_local_minima": minima, "mc": mc, "y": y,
        "one_minus_inverse_unstable_slope": float(1 - 1 / derivative(JU, s, xc, sigma)),
        "f_mc": float(drift(mc, s, xc, sigma)),
        "a_j1": float(constant or multiplier * base(J1)[1]),
        "a_mc": float(constant or multiplier * base(mc)[1]),
    }


def choose_shapes(y0):
    # Use the same Gaussian for both signs. For each centre and width, solve
    # the linear-in-s constraints on a grid before optimizing the secant gap.
    x = np.linspace(-8.0, 8.0, 4801)
    f, a = base(x)
    df = slope0(x)
    z = np.linspace(JU, J2, 2401)
    fz = base(z)[0]
    margin = 0.985

    def amplitudes(xc, sigma):
        gaussian = bump(x, xc, sigma)
        h = (f - x) * gaussian
        dh = gaussian * (df - 1 - (f - x) * (x - xc) / sigma**2)
        rel_root = abs(1 - 1 / ROOT_SLOPES) * bump(ROOTS, xc, sigma)
        root_limit = 0.01 / max(rel_root)
        with np.errstate(divide="ignore", over="ignore"):
            s_low = margin * min(root_limit, np.min(df / np.maximum(-dh, 0)),
                                 np.min((a - f) / np.maximum(h, 0)),
                                 np.min((a + f) / np.maximum(-h, 0)))
            s_high = margin * min(1.0, root_limit, np.min(df / np.maximum(dh, 0)),
                                  np.min((a - f) / np.maximum(-h, 0)),
                                  np.min((a + f) / np.maximum(h, 0)))
        return float(s_low), -float(s_high)

    def gap(params, kind):
        xc, sigma = params
        left, right = amplitudes(xc, sigma)
        hz = (fz - z) * bump(z, xc, sigma)
        lower = y0 - float(np.min((z - J1) / (fz - J1 + left * hz)))
        upper = float(np.min((z - J1) / (fz - J1 + right * hz))) - y0
        return {"joint": min(lower, upper), "down": lower, "up": upper}[kind]

    bounds = [(float(JU + 1e-5), float(J2 - 1e-5)), (0.035, 2.0)]
    optima = {}
    for index, kind in enumerate(("joint", "down", "up")):
        search = differential_evolution(lambda p: -gap(p, kind), bounds,
                                        seed=61208310 + index, tol=1e-8, popsize=10,
                                        maxiter=210)
        xc, sigma = map(float, search.x)
        left, right = amplitudes(xc, sigma)
        optima[kind] = {
            "xc": xc, "sigma_b": sigma, "s_y_low": left, "s_y_high": right,
            "down": gap((xc, sigma), "down"), "up": gap((xc, sigma), "up"),
            "converged": bool(search.success), "evaluations": int(search.nfev),
        }
    best = optima["joint"]
    xc, sigma = best["xc"], best["sigma_b"]
    # Keep shifts near the requested scales when a larger shift is available.
    s_low = best["s_y_low"]
    s_high = best["s_y_high"]
    if best["down"] > 0.07:
        s_low = brentq(lambda s: rate_model("tmp", s, xc, sigma)["y"] - y0 + 0.07, 0, s_low)
    if best["up"] > 0.07:
        s_high = brentq(lambda s: rate_model("tmp", s, xc, sigma)["y"] - y0 - 0.07, s_high, 0)
    return (rate_model("s_pos", s_low, xc, sigma), rate_model("s_neg", s_high, xc, sigma),
            dict(bounds=bounds, amplitude_margin=margin, optima=optima))


def verify_shape(model):
    """Use interval endpoint bounds on [-8,8] and an analytic Gaussian tail."""
    s, xc, sigma = (model[key] for key in ("s", "xc", "sigma_b"))
    edge = 8.0
    grid = np.linspace(-edge, edge, 32001)
    left, right = grid[:-1], grid[1:]
    tl, tr = np.tanh(left), np.tanh(right)
    plus_l, plus_r = KP * np.exp(tl), KP * np.exp(tr)
    minus_l, minus_r = KM * np.exp(-tr), KM * np.exp(-tl)
    fl, fr = plus_l - minus_r, plus_r - minus_l
    nearest_zero = np.where(left * right <= 0, 0.0, np.minimum(abs(left), abs(right)))
    dl = (plus_l + minus_l) / np.cosh(np.maximum(abs(left), abs(right)))**2
    dr = (plus_r + minus_r) / np.cosh(nearest_zero)**2
    bmax = bump(np.clip(xc, left, right), xc, sigma)
    bmin = np.minimum(bump(left, xc, sigma), bump(right, xc, sigma))
    hl, hr = fl - right, fr - left
    products = np.array([h * d for h in (hl, hr) for d in (left - xc, right - xc)]) / sigma**2
    gl, gr = dl - 1 - products.max(axis=0), dr - 1 - products.min(axis=0)
    bump_slopes = np.array([s * g * b for g in (gl, gr) for b in (bmin, bmax)])
    bump_drifts = np.array([s * h * b for h in (hl, hr) for b in (bmin, bmax)])
    derivative_lb = float(np.min(dl + bump_slopes.min(axis=0)))
    rate_lb = float(min(np.min(plus_l + bump_drifts.min(axis=0) / 2),
                        np.min(minus_l - bump_drifts.max(axis=0) / 2)))
    # For u=|x|>=8, bound |(hB)'|/f0' by a degree-two polynomial
    # times exp(2u-(u-|xc|)^2/(2*sigma^2)). Each term decreases past 8.
    u = edge
    assert 2 / u + 2 < (u - abs(xc)) / sigma**2
    tail_ratio = (abs(s) * (1 + BOUND_A0 + (SUP_ABS_F0 + u) * (u + abs(xc)) / sigma**2)
                  * math.exp(2 * u - 0.5 * ((u - abs(xc)) / sigma)**2) / (2 * math.sqrt(KP * KM)))
    tail_df = abs(s) * (SUP_ABS_F0 + u) * math.exp(-0.5 * ((u - abs(xc)) / sigma)**2)
    assert derivative_lb > 0 and rate_lb > 0 and tail_ratio < 1 and tail_df < 2 / math.e
    assert s > -1 and max(map(abs, model["relative_root_slope_changes"])) < 0.01
    return dict(interval_radius=edge, interval_count=len(left), derivative_lower_bound=derivative_lb,
                rate_lower_bound=rate_lb, tail_relative_derivative_bound=tail_ratio,
                tail_max_drift_perturbation=tail_df, Gaussian_bracket_lower_bound=min(1, 1 + s))


def design(filename):
    reference = rate_model("baseline")
    positive, negative, search = choose_shapes(reference["y"])
    for model in (positive, reference, negative):
        model["verification"] = verify_shape(model)
    e2 = {m["name"]: m for m in (
        rate_model("a2", multiplier=2), rate_model("a4", multiplier=4),
        rate_model("a_const4", constant=4), rate_model("a3", multiplier=3),
        rate_model("a1p5", multiplier=1.5),
    )}
    assert 4 > SUP_ABS_F0
    result = dict(base=dict(k_plus0=KP, k_minus0=KM, Phi0=1, g=2, sup_abs_f0=SUP_ABS_F0,
                            a0_bound=BOUND_A0),
                  E3={m["name"]: m for m in (positive, reference, negative)},
                  E3_search=search, E2=e2)
    with Path(filename).open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for model in (positive, reference, negative):
        print(model["name"], "s", model["s"], "xc", model["xc"], "sigma", model["sigma_b"],
              "y", model["y"], "mc", model["mc"], "relative root slopes",
              model["relative_root_slope_changes"])
    print(json.dumps(search, indent=2))


if __name__ == "__main__":
    import sys

    design(sys.argv[1])
