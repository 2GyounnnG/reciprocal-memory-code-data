# BA protocol comparison

`work/release/nucleation/comparison/nucleation.py` provides the parent, thinning and branch primitives reused in this run. Source files are read-only. The convolution uses the released 32 exponential modes and reciprocal normalization.

| Item | Released 1→2 protocol | A | B |
|---|---|---|---|
| Parent preparation | Empty history; constant `k±(j1)` to `t0/2`; original feedback to `t0` | Same | Empty history with source rates `k±(j1)` for 1→2 or `k±(j2)` for 2→1 to `t0/2`; member feedback to `t0` |
| Tube | Centre `j1`, radius 1; inclusive boundaries | Same | Centre at the source root (`j1` or `j2`); same radius and inclusive boundaries |
| Checks | Start, each 0.25 time grid, before each thinning proposal, after each accepted jump; through `t0` | Same | Same |
| Retention / cutoff | First monitored tube exit rejects the parent; otherwise retain to `t0` | Same | Same |
| Pulse and release | Frozen `k±(mc)` to `t0+ell`, then feedback | Fixed total `a(mc)` and drift `v` to `t0+ell`, then feedback | Frozen member rates at its secant minimizer, then original member feedback |
| Readout / end | Record release field; read at `T10=t0+min(t0,10ell)` and `T100=t0+min(t0,100ell)`; stop at T100 | Same | Same |

Monitoring starts at `t0/2` and covers the listed checks. Rejected parents are recorded without branches. Readout success is `Phi>mc` for 1→2/A and `Phi<mc` for 2→1. Parent seed is `seed_base+300*rep`. The branch seed adds the arm index. `B_v2_plan.json` records the v2 input hash, the direction-specific secant minimizers, and the independent seed bases. `B_v2_raw.sqlite` holds v2 paths. `B_raw.sqlite` holds the earlier partial run with the original compact-design file, whose hash is in `plan.json`.
