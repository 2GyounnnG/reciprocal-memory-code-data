"""Resolve the two-readout discrepancy for the archived s_neg shape."""

import csv
import time

import numpy as np
from scipy.integrate import solve_ivp

from plan_ba import (
    HERE, J1, RELEASE, changes, length_for, mesh, model_drift, pilot, read_json, readout_lags,
    shaped_solve, utc, write_csv, write_json,
)


def mode_readouts(age, ell, drift, v, tolerance):
    decay, weights, _ = pilot.load_kernel(1)
    mass_old = -np.expm1(-decay*(age+ell))/decay
    mass_pulse = -np.expm1(-decay*ell)/decay
    state = J1*mass_old + (v-J1)*mass_pulse
    lags = np.asarray(readout_lags(age, ell))

    def deriv(t, z):
        phi = (weights @ z)/np.log1p(age+ell+t)
        return -decay*z + drift(phi)

    sol = solve_ivp(deriv, (0, lags.max()), state, method="Radau",
                    rtol=tolerance, atol=tolerance/100, t_eval=np.unique(lags))
    assert sol.success
    fields = (weights @ sol.y)/np.log1p(age+ell+sol.t)
    return np.interp(lags, sol.t, fields).tolist()


def dense_thresholds(age, v, mc, shape):
    began, stamp = time.perf_counter(), utc()
    coarse = np.linspace(.775, .825, 251)
    rows, thresholds = [], []
    for step in (.01, .005, .0025):
        times, weights = mesh(age, step)

        def field(w):
            ell = length_for(age, w)
            lags = readout_lags(age, ell)
            n = np.searchsorted(times, max(lags)) + 1
            phi = shaped_solve(age, ell, v, J1, 1, shape, times[:n], weights[:n, :n])
            return np.interp(lags, times[:n], phi)

        for w in coarse:
            ell = length_for(age, w)
            phi10, phi100 = field(w)
            rows.append(dict(step=step, w=w, ell=ell, mc=mc, phi10=phi10, phi100=phi100))
        for i, endpoint in enumerate(("T10", "T100")):
            roots = changes(lambda w: field(w)[i]-mc, coarse)
            thresholds.append(dict(step=step, endpoint=endpoint, changes=roots))
    write_csv(HERE / "C_s_neg_dense.csv", rows)
    write_json(HERE / "C_s_neg_dense.json",
               dict(start_utc=stamp, end_utc=utc(), wall_seconds=time.perf_counter()-began,
                    thresholds=thresholds))


def main():
    model = read_json(RELEASE / "nucleation" / "drift" / "model_design.json")["E3"]["s_neg"]
    shape = (1, model["s"], model["xc"], model["sigma_b"])
    age, v, mc = 1_000_000, model["f_mc"], model["mc"]
    if not (HERE / "C_s_neg_dense.json").exists():
        dense_thresholds(age, v, mc, shape)
    began, stamp = time.perf_counter(), utc()
    with (HERE / "C_thresholds.csv").open() as handle:
        archived = {row["endpoint"]: float(row["ell50"]) for row in csv.DictReader(handle)
                    if row["model"] == "s_neg"}
    modes = []
    for endpoint, ell in archived.items():
        values = [mode_readouts(age, ell, lambda phi: model_drift(phi, *shape), v, tolerance)
                  for tolerance in (1e-7, 1e-9)]
        modes.append(dict(archived_endpoint=endpoint, ell=ell, rtol=[1e-7, 1e-9], phi10_phi100=values))
    write_json(HERE / "C_s_neg_modes.json",
               dict(start_utc=stamp, end_utc=utc(), wall_seconds=time.perf_counter()-began,
                    mode_ode_at_archived_half_lengths=modes))


if __name__ == "__main__":
    main()
