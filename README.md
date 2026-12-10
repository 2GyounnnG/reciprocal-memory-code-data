# Code and data for the reciprocal-memory manuscripts

- **Microscopic Fluctuations and Geometric Activation in Bistable Systems with Memory** (Letter), Ruiqi Wang and Jingtong Hu.
- **Escape times and prescribed-event costs in bistable jump processes with reciprocal memory** (PRE), Ruiqi Wang and Jingtong Hu.

## Figures and tables

From the archive root, run `python3 -B figures/make_figures.py`. The five PDFs and plot numbers are written under `figures/generated/`. The archived PDFs are in `figures/pdf/` and the reference numbers are in `figures/figure_numbers.json`. `inputs_sha256` keys in the reference JSON use the source paths listed in `PROVENANCE.md`. The keys in the regenerated JSON use archive paths.

In version 1.1 of the manuscripts, the figures called "Letter Fig. 2", "Letter Fig. 3" and "Letter Fig. 4" below are Figs. 3, 4 and 5 of the PRE paper, and "PRE Table I/II/III" are PRE Tables II/III/IV.

| Manuscript item | Archive files | Regeneration command or output |
|---|---|---|
| Letter Fig. 1 and PRE geometry figure | `figures/pdf/fig1_geometry.pdf` | `python3 -B figures/make_figures.py` |
| Letter Fig. 2 | `nucleation/baseline/`, `nucleation/comparison/results.json`, `figures/pdf/fig2_nucleation_age.pdf` | `python3 -B figures/make_figures.py` |
| Letter Fig. 3 | `nucleation/comparison/results.json`, `nucleation/drift/{model_design,single_minimum_results}.json`, `figures/pdf/fig3_geometry_vs_noise.pdf` | `python3 -B figures/make_figures.py` |
| Letter Fig. 4 | `windows/stationary/tables/{recip_sym,equal_sym}.csv`, `windows/prepared/tables/prepared_stationary.csv`, `figures/pdf/fig4_finite_windows.pdf` | `python3 -B figures/make_figures.py` |
| Letter End Matter and PRE prescribed-event costs figure | `figures/pdf/figEM_three_costs.pdf` | `python3 -B figures/make_figures.py` |
| PRE Table I, controlled nucleation by age | `figures/figure_numbers.json`, `fig2` | Run the figure command, then `python3 -B -c 'import json; print(json.load(open("figures/generated/figure_numbers.json"))["fig2"])'`. Display precision is set in the manuscript. |
| PRE Table II, drift shapes | `figures/figure_numbers.json`, `fig3` entries `s_pos`, `baseline`, `s_neg_single`, `s_neg` | Run the figure command, then `python3 -B -c 'import json; d=json.load(open("figures/generated/figure_numbers.json"))["fig3"]; print(*(d[k] for k in ("s_pos","baseline","s_neg_single","s_neg")), sep="\n")'`. |
| PRE Table III, fixed drift | `figures/figure_numbers.json`, `fig3.noise_w50`, `fig3.noise_W` | Run the figure command, then `python3 -B -c 'import json; d=json.load(open("figures/generated/figure_numbers.json"))["fig3"]; print(d["noise_w50"], d["noise_W"], sep="\n")'`. |
| Letter End Matter, paired phase labels | `checks/phase_labels/data/{paired_paths,paired_ratio}.csv` | `(cd checks/phase_labels && python3 -B bootstrap.py)` regenerates the paired ratio and its bootstrap interval. The underlying per-path times are in `paired_paths.csv`. |
| Letter End Matter, effective sample size | `windows/effective_noise/tables/{neff,aligned_linear}.csv` | `python3 -B windows/effective_noise/analysis/replot.py` |
| PRE Appendix B, roots and secants | `checks/roots/numbers.json` | `python3 -B checks/roots/check_roots.py` writes `checks/roots/generated_numbers.json`. |
| PRE Appendix D, \(q_{\rm mon}\) | `checks/kernel_monotonicity/numbers.json` | `python3 -B checks/kernel_monotonicity/check_kernel.py` emits JSON on stdout. |

Run `shasum -a 256 -c SHA256SUMS` before generating additional outputs.

## Numerical protocols

The benchmark rates are \(k_\pm(x)=k_\pm^0\exp[\pm\tanh(x/\Phi_0)]\). The asymmetric benchmark uses \((k_+^0,k_-^0,\Phi_0)=(1.2,1,1)\) and the symmetric benchmark uses \((1,1,1)\). Each jump changes the current by \(\pm1\).

**Letter Fig. 2.** The feedback uses the unlimited-history reciprocal kernel with a finite exponential-mode approximation to the convolution. Independent parent paths start empty with rates fixed at \(k_\pm(j_1)\) until \(t_0/2\), then evolve with the original feedback until \(t_0\). A parent is retained for branching only if its field stays within distance 1 of \(j_1\) at all checks after feedback resumes, including the grid of spacing 0.25, each proposed jump, and each accepted jump after the jump. Branches run with rates fixed at \(k_\pm(m_c)\) for \(\ell\), then return to the original feedback. Success means \(\Phi>m_c\) at \(t_0+\min(t_0,10\ell)\). The later readout is \(t_0+\min(t_0,100\ell)\). The half-success duration \(\ell_{50}\) comes from a logistic fit against \(\log\ell\), with uncertainty from resampling parents. Each age has 165–202 retained parents out of 180–250 attempts. The reference curve solves \(D(\ell_*)/D(t_0+\ell_*)=y\).

**Letter Fig. 3.** The four drift shapes use \(f_s(x)=f_0(x)+s[f_0(x)-x]\exp[-(x-x_c)^2/(2\sigma_b^2)]\). They share the benchmark fixed points and total rate. Panel (b) shows both readouts for the shape with \(y\approx0.813\). The fixed-drift comparison varies \(k_++k_-\) at fixed \(k_+-k_-=f\) and measures the width \(\log(\ell_{90}/\ell_{10})\). The \(1.5a_0\) rate was measured at three ages because retention was below 20% at the two youngest ages.

The parameters for the single-minimum shape `s_neg_single` were selected by a parameter scan. The scan script and the command that wrote the entry to JSON were not archived. The parameter values are in `nucleation/drift/model_design.json`. `nucleation/drift/model_design.py` provides `rate_model` and `verify_shape`. `nucleation/drift/verify_shape.py` uses `mpmath` to check the archived shape, with its recorded output in `nucleation/drift/single_minimum_shape_validation.json`. The figure script also recalculates the secant minimum from the stored parameters.

**Letter Fig. 4.** Both windows use the original rates. Stationary runs start empty, burn in, and label phases at grid times by comparing the smoothed field to the cores. The label changes when the smoothed field enters the other core. The stationary statistic pools the two directions and divides total labeled exposure by the number of observed exits. Its interval comes from resampling paths. The figure omits the first-segment-dominated reciprocal \(M=80\) and equal-weight \(M=48\) cells. Prepared runs start from the departing phase's lattice history, evolve at the original rates for at least \(3M\), and begin observation when the smoothed field is in the departing core. A preparation that changes phase is redrawn. Source exposure ends at the first phase change. Once the nominal span has elapsed, a return to the departing core also ends exposure. There are eight independent repeats of 512 source paths. Where plotted stationary and prepared estimates overlap, their difference is at most 1.5 combined standard errors.

**Letter End Matter.** The occupation and simulation labels define different switching times. The paired check used eight paths per cell at \(M\le20\). In the 56 comparisons with an agreed starting phase and two uncensored times, the occupation rule gave a time 0–20.5 units later than the simulation rule, with a median delay of 8.5. In a frozen reference state the effective sample size scales as \(L^2\) for the reciprocal window and as \(M\) for the equal-weight window. In the archived symmetric-window comparison, the difference at equal effective sample size has opposite signs for the pointwise and smoothed fields at the eligible depths \(M\ge10\), and the same sign at \(M=5\) and 7. The manuscripts draw no conclusion from the matching.

## Version 1.1 additions

| Manuscript item | Archive files |
|---|---|
| Letter Fig. 1; PRE Table V (failed crossings, jump process) | `clocks/full/crossing_count_summaries.csv`, `clocks/full/time_summaries.csv`; simulation `clocks/full/two_clocks_full.cpp`, `run_full.py`; analysis `analyze_full.py` |
| Letter Fig. 3(a); PRE Table VI (pulses at a prescribed release field) | `pulse2/full/A_curves.csv`, `A_fits.csv` |
| Letter Fig. 3(b); PRE Table II, column w_c (noiseless critical share by age) | `pulse2/full/C_thresholds.csv` |
| Letter Fig. 3(c); PRE Table VII (one-sided drift deformations) | `pulse2/full/B_v2_fits.csv`, `B_v2_plan.json` (`deterministic_anchors`), `direction/v2/model_design_compact.json` |
| Letter Fig. 4(a); PRE Table VIII (failed crossings, voting model) | `vote_sim/full/C_failures.csv`, `C_times.csv` |
| Letter Fig. 4(b); PRE Tables IX and X (voting-model pulses) | `vote_sim/full/B1_thresholds.csv`, `B2_thresholds.csv`, `B3_thresholds.csv`, `B_arm_proportions.csv`; design `vote_theory/vote_design.json` |

Run python3 -B figures/make_figures_v2.py from the archive root; it rewrites figures/pdf/figL*.pdf and figures/figure_numbers_v2.json.

The simulation and analysis scripts under clocks/, pulse2/ and vote_sim/ are archived as they were run in the authors' workspace. Some of them import modules or read inputs by workspace paths (for example work/release/nucleation/..., which is nucleation/... in this archive) and write reports in Chinese. From the archive root, the checked entry points are figures/make_figures_v2.py, vote_theory/verify_vote_design.py and direction/v2/verify_design.py; in the last one the path of one input file was changed to the archive layout.

## Environment

The verified Python, packages, operating system and compiler are listed in `environment.txt`. The numerical Python scripts use NumPy, SciPy and Numba. Plotting uses Matplotlib. The three finite-window binaries use C++17 and can be built with `c++ -O2 -std=c++17 -pthread SOURCE -o BINARY`. The paired-label and deterministic checks use the Python standard library.

## Historical simulation configurations

| Data | Simulation source and configuration | Recorded original wall time |
|---|---|---|
| First five baseline ages, including replay for added pulse lengths | `nucleation/baseline/initial/simulate.py n1 --config CONFIG --prefix PREFIX --workers 12`. The four `formal*_config.json` files specify cohorts and the replay. | 284.73 s for formal cohorts and refinement (`REPORT_E.md`). |
| Two additional baseline ages | `nucleation/baseline/extension/nucleation.py simulate formal_extension_config.json --prefix formal_extension`, with the accompanying kernel validation JSON. | 1293.54 s summed over the two formal jobs (`NUMERICS_v3.md`). |
| Drift and total-rate comparisons | `nucleation/comparison/nucleation.py CONFIG PREFIX`, with the formal, refinement, model and kernel JSON files in the same directory. | Drift initial 255.31 s and refinement 127.03 s, total-rate 397.03 s, additional kernel block in the same `results.json` 87.99 s (`NUMERICS_v4.md`). |
| Additional single-minimum drift shape | `nucleation/drift/nucleation.py CONFIG PREFIX`, with `single_minimum_config.json` and `single_minimum_refinement_config.json`. | 142.293 s including refinement (`REPORT_P.md`). |
| Historical reciprocal-window paths | `windows/stationary/historical/sims/finite.cpp` and `schedule.py`. The formal and supplemental job JSON files list command arguments. | 114.93 s for the initial batch and 459.03 s for supplements and reflection combined (`REPORT_U.md`). |
| Additional reciprocal and equal-weight stationary paths | `windows/stationary/sims/finite.cpp` and `run.py`, with `reciprocal_plan*.json` and `equal_plan*.json`. Build the executable as `finite` and run the launcher from its `sims/` directory. | Reciprocal 120.56 s, equal weight 156.29 s (`REPORT_Z.md`). |
| Prepared paths | `windows/prepared/sims/rare.cpp` and `plan.json`. The plan gives the kernel, direction, seed stride, source count, interface count and observation-span rule. | 102.149199 s for the validation stage (`REPORT_AM.md`). |
| Paired labels | From `checks/phase_labels`, `python3 -B simulate.py --seed 26022026 --reps 8 --horizon 5000 --alphas .6 .8`. The grid, rates and burn-in are in the script. | Unrecorded in the reviewed reports. |

## Reanalysis of archived paths

Use a writable copy for these commands. Some historical analysis programs replace their outputs or compare existing outputs byte for byte.

```sh
python3 -B nucleation/baseline/extension/reanalyze.py n1
python3 -B nucleation/comparison/analyze.py
python3 -B nucleation/drift/analyze_drift.py nucleation/drift/single_minimum_config.json \
  --refinement nucleation/drift/single_minimum_refinement_config.json
python3 -B windows/stationary/sims/analyze.py full
python3 -B windows/prepared/sims/analyze.py summary
python3 -B -c 'import sys; sys.path.insert(0,"windows/prepared/sims"); import finalize; finalize.status_tables(finalize.read_csv(finalize.ROOT/"tables/validation.csv"))'
OPENBLAS_NUM_THREADS=1 python3 -B windows/effective_noise/analysis/replot.py
```

## Checks performed for the release

- The figure script generated all five PDFs. All 119 numerical entries matched `figure_numbers.json`, and all six input SHA-256 values matched after mapping source paths to archive paths. The Appendix B and D checks matched all 194 and 95 JSON leaf values, respectively.
- Small runs checked the output formats of eight simulation entry points. The initial and extended baseline runs each wrote a parent and one branch. The drift and total-rate comparison runner and the single-minimum runner each wrote one rejected parent and an empty branch list. The historical stationary, current stationary, and prepared-window binaries each wrote one JSONL record, and the paired-label runner wrote three CSVs. The prepared-window compilation emitted an existing `-Wreturn-type` warning for the included, macro-renamed stationary entry point.
- Reanalysis of archived paths reproduced the extended baseline analysis, comparison and single-minimum JSON results, both symmetric stationary CSVs, the prepared-versus-stationary CSV, the paired bootstrap table, and the effective-sample-size and linear-alignment tables byte for byte.
- Continuous exits from the low-phase tube between monitoring points were not tested. The release checks used archived formal data and small smoke-test configurations. Formal simulations and manuscript compilation were not rerun.

## Use of AI tools

Large language models wrote and ran the code under the authors' direction. Tools used in the work were GPT-6.2 (through Codex), Claude (through Claude Code and the Claude application), Kimi K3.1 Pro, GLM-5.4, and Gemini 4 Carbon.

License: to be chosen by the authors
