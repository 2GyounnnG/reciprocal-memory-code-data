"""Isolate the stationary point of P3's secant ratio using interval arithmetic."""

import json

from mpmath import iv

from model_design import HERE, J1, J2, JU, verify_shape


def bounds(left, right, model):
    x = iv.mpf([left, right])
    xp = iv.exp(2 * x)
    tanh = (xp - 1) / (xp + 1)
    force = iv.exp(tanh)
    a = iv.mpf("1.2") * force + 1 / force
    f = iv.mpf("1.2") * force - 1 / force
    sech2 = 1 - tanh**2
    df = a * sech2
    ddf = f * sech2**2 - 2 * tanh * df
    sigma = iv.mpf(str(model["sigma_b"]))
    dx = x - iv.mpf(str(model["xc"]))
    g = iv.mpf(str(model["s"])) * iv.exp(-dx**2 / (2 * sigma**2))
    dg = -dx * g / sigma**2
    ddg = ((dx / sigma)**2 - 1) * g / sigma**2
    shifted = x - iv.mpf([J1 - 1e-12, J1 + 1e-12])
    first = df + (df - 1) * g + (f - x) * dg
    second = ddf * (1 + g) + 2 * (df - 1) * dg + (f - x) * ddg
    numerator = f + (f - x) * g - x + shifted * (1 - first)
    return numerator, -shifted * second


def verify(model):
    iv.dps = 30
    centre = model["mc"]
    left_root, right_root = centre - .01, centre + .01
    queue = [(JU - 1e-12, left_root, -1), (right_root, J2 + 1e-12, 1)]
    accepted = 0
    while queue:
        left, right, sign = queue.pop()
        numerator, _ = bounds(left, right, model)
        if (numerator.b < 0 if sign < 0 else numerator.a > 0):
            accepted += 1
            continue
        assert right - left > 1e-8, (left, right)
        mid = (left + right) / 2
        queue += [(left, mid, sign), (mid, right, sign)]
    derivative = bounds(left_root, right_root, model)[1]
    assert derivative.a > 0
    assert model["y"] - .743442616770936 >= .04
    return {
        "r_prime_sign_left": -1, "r_prime_sign_right": 1,
        "root_bracket": [left_root, right_root], "signed_intervals": accepted,
        "r_prime_numerator_derivative_interval": [float(derivative.a), float(derivative.b)],
        "rate_and_root_checks": verify_shape(model),
    }


if __name__ == "__main__":
    model = json.loads((HERE / "model_design.json").read_text())["E3"]["s_neg_single"]
    data = verify(model)
    (HERE / "single_minimum_shape_validation.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data))
