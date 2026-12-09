"""Compute the kernel and secant quantities in task M using the standard library."""

import json
import math


Q_VALUES = (0.25, 0.5, 1.0, 2.0, 3.0)
EXP_OFFSET = math.e - 1
INTEGRATION_END = 50.0
PANELS = 8192


def bisect(function, lower, upper):
    lower_value = function(lower)
    upper_value = function(upper)
    if lower_value * upper_value >= 0:
        raise ValueError(f"Missing sign change on [{lower}, {upper}]")

    for _ in range(100):
        middle = (lower + upper) / 2
        middle_value = function(middle)
        if middle_value == 0 or middle in (lower, upper):
            return middle
        if lower_value * middle_value > 0:
            lower, lower_value = middle, middle_value
        else:
            upper = middle
    return (lower + upper) / 2


def simpson(integrand, lower, upper, panels):
    step = (upper - lower) / panels
    odd_sum = math.fsum(integrand(lower + i * step) for i in range(1, panels, 2))
    even_sum = math.fsum(integrand(lower + i * step) for i in range(2, panels, 2))
    return step * (integrand(lower) + 4 * odd_sum + 2 * even_sum + integrand(upper)) / 3


def kernel_values(q, panels):
    def mass_remainder(u):
        offset = EXP_OFFSET * math.exp(-u)
        return u ** (q - 1) * offset / (1 - offset)

    def kernel_squared(u):
        exponential = math.exp(-u)
        return u ** (2 * q - 2) * exponential / (1 - EXP_OFFSET * exponential) ** 2

    def mass(time):
        upper = math.log(math.e + time)
        power_term = math.expm1(q * math.log(upper)) / q
        return power_term + simpson(mass_remainder, 1, upper, panels)

    time = 1e6
    total_mass = mass(time)
    return {
        "C_q": simpson(mass_remainder, 1, INTEGRATION_END, panels) - 1 / q,
        "D_q_at_T": total_mass,
        "D_q_at_T_power_z_over_D_q_at_T": mass(math.sqrt(time)) / total_mass,
        "leading_D_q_at_T": math.log(time) ** q / q,
        "integral_K_q_squared": simpson(kernel_squared, 1, INTEGRATION_END, panels),
        "z_power_q": 0.5**q,
    }


def kernel_table():
    rows = []
    for q in Q_VALUES:
        coarse = kernel_values(q, PANELS)
        fine = kernel_values(q, 2 * PANELS)
        rows.append(
            {
                "q": q,
                **fine,
                "max_absolute_change_on_panel_doubling": max(
                    abs(fine[key] - coarse[key]) for key in fine
                ),
            }
        )
    return rows


def secant_geometry(positive_rate, negative_rate):
    def drift(x):
        field = math.tanh(x)
        return positive_rate * math.exp(field) - negative_rate * math.exp(-field)

    def drift_slope(x):
        field = math.tanh(x)
        total_rate = positive_rate * math.exp(field) + negative_rate * math.exp(-field)
        return (1 - field * field) * total_rate

    def root_residual(x):
        return drift(x) - x

    j_1 = bisect(root_residual, -2.5, -2)
    j_u = bisect(root_residual, -0.5, 0.5)
    j_2 = bisect(root_residual, 2, 3.2)

    def up_stationary(x):
        return drift(x) - j_1 - (x - j_1) * drift_slope(x)

    def down_stationary(x):
        return (j_2 - x) * drift_slope(x) - (j_2 - drift(x))

    up_cut = bisect(up_stationary, j_u, j_2)
    down_cut = bisect(down_stationary, j_1, j_u)
    up_y = (up_cut - j_1) / (drift(up_cut) - j_1)
    down_y = (j_2 - down_cut) / (j_2 - drift(down_cut))
    return {
        "k_plus_0": positive_rate,
        "k_minus_0": negative_rate,
        "roots": {"j_1": j_1, "j_u": j_u, "j_2": j_2},
        "up": {"m_c": up_cut, "y": up_y},
        "down": {"m_c": down_cut, "y": down_y},
    }


def main():
    def monotonicity_stationary(x):
        return x - EXP_OFFSET * (1 + math.log(x))

    x_min = bisect(monotonicity_stationary, math.e, 8)
    models = {
        "asymmetric": secant_geometry(1.2, 1.0),
        "symmetric": secant_geometry(1.0, 1.0),
    }
    exponent_table = []
    for q in Q_VALUES:
        predictions = {
            f"{name}_{direction}": model[direction]["y"] ** (1 / q)
            for name, model in models.items()
            for direction in ("up", "down")
        }
        exponent_table.append({"q": q, **predictions})

    result = {
        "status": "数值",
        "method": "bisection and composite Simpson quadrature, Python standard library",
        "monotonicity": {
            "v_min": x_min - math.e,
            "F_min": x_min / EXP_OFFSET,
            "q_mon": 1 + x_min / EXP_OFFSET,
            "stationarity_residual": monotonicity_stationary(x_min),
        },
        "kernel_integration": {
            "T": 1e6,
            "z": 0.5,
            "tail_cutoff_in_log_age": INTEGRATION_END,
            "coarse_panels": PANELS,
            "fine_panels": 2 * PANELS,
            "rows": kernel_table(),
        },
        "models_g_2_phi_0_1": models,
        "secant_exponents_y_power_one_over_q": exponent_table,
        "event_scope": "For q<1 these values apply to switching with sufficient time exceptions. Strict joint costs have exponent 1.",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
