# Path changes

## v1.1 (2026-12)

Added data and code for failed-crossing counts, pulses at a prescribed release field, one-sided drift deformations, and the voting model; updated the Letter title; in direction/v2/verify_design.py the path of one input file was changed to the archive layout.

85 edits across 26 source files. Line numbers refer to the corresponding original file. Source and staging paths are in `PROVENANCE.md`.

### `checks/phase_labels/bootstrap.py:10`

```diff
-    with open("work/refcheck/data/v4_paired_paths.csv", newline="") as f:
+    with open("data/paired_paths.csv", newline="") as f:
```

### `checks/phase_labels/bootstrap.py:42`

```diff
-    with open("work/refcheck/data/v4_ratio.csv", "w", newline="") as f:
+    with open("data/paired_ratio.csv", "w", newline="") as f:
```

### `checks/phase_labels/simulate.py:136`

```diff
-    ap.add_argument("--out", default="work/refcheck/data/v3_reference.csv")
+    ap.add_argument("--out", default="data/stationary_comparison.csv")
```

### `checks/phase_labels/simulate.py:188`

```diff
-    with open("work/refcheck/data/v4_paired_paths.csv", "w", newline="") as f:
+    with open("data/paired_paths.csv", "w", newline="") as f:
```

### `checks/phase_labels/simulate.py:218`

```diff
-    with open("work/refcheck/data/v4_ratio.csv", "w", newline="") as f:
+    with open("data/paired_ratio.csv", "w", newline="") as f:
```

### `checks/roots/check_roots.py:333`

```diff
-    target = Path(__file__).resolve().parent.parent / "numbers.json"
+    target = Path(__file__).resolve().parent / "generated_numbers.json"
```

### `figures/make_figures.py:6`

```diff
-Outputs: pdf/fig*.pdf (deliverables), .cache/fig*.png (for checking), FIGURES.md.
+Outputs: generated/pdf/fig*.pdf, generated/preview/fig*.png, generated/figure_numbers.json.
```

### `figures/make_figures.py:17`

```diff
-OUT = HERE / "pdf"; CACHE = HERE / ".cache"
+OUT = HERE / "generated" / "pdf"; CACHE = HERE / "generated" / "preview"
```

### `figures/make_figures.py:18`

```diff
-OUT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
+OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(exist_ok=True)
```

### `figures/make_figures.py:158`

```diff
-    r = json.loads(src("codex/round6/sims/results.json").read_text())
+    r = json.loads(src("nucleation/comparison/results.json").read_text())
```

### `figures/make_figures.py:197`

```diff
-    r = json.loads(src("codex/round6/sims/results.json").read_text())
+    r = json.loads(src("nucleation/comparison/results.json").read_text())
```

### `figures/make_figures.py:198`

```diff
-    md = json.loads(src("codex/round7/sims/model_design.json").read_text())["E3"]
+    md = json.loads(src("nucleation/drift/model_design.json").read_text())["E3"]
```

### `figures/make_figures.py:199`

```diff
-    p3 = json.loads(src("codex/round7/sims/p3_formal_results.json").read_text())
+    p3 = json.loads(src("nucleation/drift/single_minimum_results.json").read_text())
```

### `figures/make_figures.py:274`

```diff
-        rows = [x for x in csv.DictReader(src(f"codex/round10/tables/{name}.csv").open()) if x["label"] == "r25_w6" and float(x["M"]) not in drop]
+        rows = [x for x in csv.DictReader(src(f"windows/stationary/tables/{name}.csv").open()) if x["label"] == "r25_w6" and float(x["M"]) not in drop]
```

### `figures/make_figures.py:278`

```diff
-    prep = [x for x in csv.DictReader(src("codex/round15/tables/prepared_stationary.csv").open()) if x["series"] == "sym"]
+    prep = [x for x in csv.DictReader(src("windows/prepared/tables/prepared_stationary.csv").open()) if x["series"] == "sym"]
```

### `figures/make_figures.py:328`

```diff
-    (HERE / "figure_numbers.json").write_text(json.dumps(notes, indent=1))
+    (HERE / "generated" / "figure_numbers.json").write_text(json.dumps(notes, indent=1))
```

### `nucleation/baseline/extension/nucleation.py:18`

```diff
-from run_round4 import MODELS, N1_MONITOR, _add_jump, _bound, _exp_wait, _frozen_tail, utc
+from support import MODELS, N1_MONITOR, _add_jump, _bound, _exp_wait, _frozen_tail, utc
```

### `nucleation/baseline/extension/nucleation.py:193`

```diff
-    previous = load_json(HERE.parents[1] / "round3" / "sims" / "validation.json")
+    previous = load_json(HERE.parent / "initial" / "validation.json")
```

### `nucleation/baseline/extension/nucleation.py:365`

```diff
-        trials = [load_json(HERE / name) for name in names]
+        trials = [load_json(HERE / name.replace("h1_fine", "fine_pilot").replace("h1_coarse", "coarse_pilot")) for name in names]
```

### `nucleation/baseline/extension/reanalyze.py:12`

```diff
-from analyze_round4 import ENDPOINTS, RADII, first_passage_median, growth, logistic, proportion, slopes, stat
+from fit_curves import ENDPOINTS, RADII, first_passage_median, growth, logistic, proportion, slopes, stat
```

### `nucleation/baseline/extension/reanalyze.py:16`

```diff
-PREVIOUS = HERE.parents[1] / "round3" / "sims"
+PREVIOUS = HERE.parent / "initial"
```

### `nucleation/baseline/extension/reanalyze.py:30`

```diff
-    for group in ("n1_formal_lower", "n1_formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
+    for group in ("formal_lower", "n1_formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
```

### `nucleation/baseline/extension/reanalyze.py:30`

```diff
-    for group in ("formal_lower", "n1_formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
+    for group in ("formal_lower", "formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
```

### `nucleation/baseline/extension/reanalyze.py:30`

```diff
-    for group in ("formal_lower", "formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
+    for group in ("formal_lower", "formal_top_first", "formal_top_second", "n1_refine_formal"):
```

### `nucleation/baseline/extension/reanalyze.py:30`

```diff
-    for group in ("formal_lower", "formal_top_first", "formal_top_second", "n1_refine_formal"):
+    for group in ("formal_lower", "formal_top_first", "formal_top_second", "formal_refinement"):
```

### `nucleation/baseline/extension/reanalyze.py:31`

```diff
-        if group != "n1_refine_formal":
+        if group != "formal_refinement":
```

### `nucleation/baseline/extension/reanalyze.py:479`

```diff
-        extension = None if args.old_only else "h1_formal"
+        extension = None if args.old_only else "formal_extension"
```

### `nucleation/baseline/extension/reanalyze.py:480`

```diff
-        path = HERE / ("n1_old_recomputed.json" if args.old_only else "n1_reanalysis.json")
+        path = HERE / ("n1_old_recomputed.json" if args.old_only else "baseline_analysis.json")
```

### `nucleation/baseline/initial/simulate.py:19`

```diff
-from sim_round3 import _advance, _rate_pair, fit_exponential_modes, validate_exact_vs_modes
+from kernel import _advance, _rate_pair, fit_exponential_modes, validate_exact_vs_modes
```

### `nucleation/baseline/initial/simulate.py:469`

```diff
-        trial = json.loads((HERE / config["pilot_run"]).read_text())
+        trial = json.loads((HERE / config["pilot_run"].replace("n1_fine_pilot", "fine_pilot").replace("n1_refine_pilot", "refinement_pilot")).read_text())
```

### `nucleation/comparison/analyze.py:15`

```diff
-BASELINE_DIR = HERE.parents[1] / "round4" / "sims"
+BASELINE_DIR = HERE.parent / "baseline" / "extension"
```

### `nucleation/comparison/analyze.py:16`

```diff
-THIRD_DIR = HERE.parents[1] / "round3" / "sims"
+THIRD_DIR = HERE.parent / "baseline" / "initial"
```

### `nucleation/comparison/analyze.py:25`

```diff
-    for prefix in ("n1_formal_lower", "n1_formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
+    for prefix in ("formal_lower", "n1_formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
```

### `nucleation/comparison/analyze.py:25`

```diff
-    for prefix in ("formal_lower", "n1_formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
+    for prefix in ("formal_lower", "formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
```

### `nucleation/comparison/analyze.py:25`

```diff
-    for prefix in ("formal_lower", "formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
+    for prefix in ("formal_lower", "formal_top_first", "formal_top_second", "n1_refine_formal"):
```

### `nucleation/comparison/analyze.py:25`

```diff
-    for prefix in ("formal_lower", "formal_top_first", "formal_top_second", "n1_refine_formal"):
+    for prefix in ("formal_lower", "formal_top_first", "formal_top_second", "formal_refinement"):
```

### `nucleation/comparison/analyze.py:26`

```diff
-        if prefix != "n1_refine_formal":
+        if prefix != "formal_refinement":
```

### `nucleation/comparison/analyze.py:42`

```diff
-    for batch in load_rows(BASELINE_DIR / "h1_formal_paths.jsonl"):
+    for batch in load_rows(BASELINE_DIR / "formal_extension_paths.jsonl"):
```

### `nucleation/comparison/analyze.py:132`

```diff
-        path = HERE / f"{block.lower()}_{stage}_run.json"
+        path = HERE / f"{dict(E2='total_rate', E3='drift_shape', E5='kernel_shape')[block]}_{stage}_run.json"
```

### `nucleation/comparison/analyze.py:182`

```diff
-    prefix = f"{block.lower()}_{stage}"
+    prefix = f"{dict(E2='total_rate', E3='drift_shape', E5='kernel_shape')[block]}_{stage}"
```

### `nucleation/comparison/analyze.py:244`

```diff
-    model_data["E2_replacements"] = load_json(HERE / "e2_fallback_config.json")["replacements"]
+    model_data["E2_replacements"] = load_json(HERE / "total_rate_fallback_config.json")["replacements"]
```

### `nucleation/comparison/analyze.py:246`

```diff
-    save_derived(HERE.parent / "models.json", model_data)
+    save_derived(HERE / "models.json", model_data)
```

### `nucleation/comparison/analyze.py:249`

```diff
-    reference = load_json(BASELINE_DIR / "n1_reanalysis.json")["cells"]
+    reference = load_json(BASELINE_DIR / "baseline_analysis.json")["cells"]
```

### `nucleation/comparison/kernels.py:101`

```diff
-        old = HERE.parents[1] / "round3" / "sims" / "validation.json"
+        old = HERE.parent / "baseline" / "initial" / "validation.json"
```

### `nucleation/comparison/nucleation.py:286`

```diff
-        trials = [load_json(HERE / name) for name in config["pilot_runs"]]
+        trials = [load_json(HERE / name.replace("e2_", "total_rate_").replace("e3_", "drift_shape_").replace("e5_", "kernel_shape_")) for name in config["pilot_runs"]]
```

### `nucleation/comparison/plan_grid.py:25`

```diff
-    return HERE / f"{block.lower()}_{stage}_config.json"
+    return HERE / f"{dict(E2='total_rate', E3='drift_shape', E5='kernel_shape')[block]}_{stage}_config.json"
```

### `nucleation/comparison/plan_grid.py:59`

```diff
-    for batch in load_rows(HERE / f"{prefix}_paths.jsonl"):
+    for batch in load_rows(HERE / f"{prefix}_paths.jsonl".replace("e2_", "total_rate_").replace("e3_", "drift_shape_").replace("e5_", "kernel_shape_")):
```

### `nucleation/comparison/plan_grid.py:89`

```diff
-    trial = load_json(HERE / "e2_coarse_run.json")
+    trial = load_json(HERE / "total_rate_coarse_run.json")
```

### `nucleation/comparison/plan_grid.py:113`

```diff
-        trial = load_json(HERE / f"{prefix}_run.json")
+        trial = load_json(HERE / f"{prefix}_run.json".replace("e2_", "total_rate_").replace("e3_", "drift_shape_").replace("e5_", "kernel_shape_"))
```

### `nucleation/comparison/plan_grid.py:156`

```diff
-    trial = load_json(HERE / f"{prefix}_run.json")
+    trial = load_json(HERE / f"{prefix}_run.json".replace("e2_", "total_rate_").replace("e3_", "drift_shape_").replace("e5_", "kernel_shape_"))
```

### `nucleation/comparison/plan_grid.py:242`

```diff
-    trial = load_json(HERE / "e3_endpoint_pilot_run.json")
+    trial = load_json(HERE / "drift_shape_endpoint_pilot_run.json")
```

### `nucleation/comparison/plan_grid.py:273`

```diff
-               pilot_runs=main["pilot_runs"] + ["e3_endpoint_pilot_run.json"])
+               pilot_runs=main["pilot_runs"] + ["drift_shape_endpoint_pilot_run.json"])
```

### `nucleation/drift/analyze.py:15`

```diff
-BASELINE_DIR = HERE.parents[1] / "round4" / "sims"
+BASELINE_DIR = HERE.parent / "baseline" / "extension"
```

### `nucleation/drift/analyze.py:16`

```diff
-THIRD_DIR = HERE.parents[1] / "round3" / "sims"
+THIRD_DIR = HERE.parent / "baseline" / "initial"
```

### `nucleation/drift/analyze.py:25`

```diff
-    for prefix in ("n1_formal_lower", "n1_formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
+    for prefix in ("formal_lower", "n1_formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
```

### `nucleation/drift/analyze.py:25`

```diff
-    for prefix in ("formal_lower", "n1_formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
+    for prefix in ("formal_lower", "formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
```

### `nucleation/drift/analyze.py:25`

```diff
-    for prefix in ("formal_lower", "formal_top_first", "n1_formal_top_second", "n1_refine_formal"):
+    for prefix in ("formal_lower", "formal_top_first", "formal_top_second", "n1_refine_formal"):
```

### `nucleation/drift/analyze.py:25`

```diff
-    for prefix in ("formal_lower", "formal_top_first", "formal_top_second", "n1_refine_formal"):
+    for prefix in ("formal_lower", "formal_top_first", "formal_top_second", "formal_refinement"):
```

### `nucleation/drift/analyze.py:26`

```diff
-        if prefix != "n1_refine_formal":
+        if prefix != "formal_refinement":
```

### `nucleation/drift/analyze.py:42`

```diff
-    for batch in load_rows(BASELINE_DIR / "h1_formal_paths.jsonl"):
+    for batch in load_rows(BASELINE_DIR / "formal_extension_paths.jsonl"):
```

### `nucleation/drift/analyze.py:246`

```diff
-    save_derived(HERE.parent / "models.json", model_data)
+    save_derived(HERE / "models.json", model_data)
```

### `nucleation/drift/analyze.py:249`

```diff
-    reference = load_json(BASELINE_DIR / "n1_reanalysis.json")["cells"]
+    reference = load_json(BASELINE_DIR / "baseline_analysis.json")["cells"]
```

### `nucleation/drift/analyze_drift.py:17`

```diff
-HISTORY = HERE.parents[1] / "round6" / "sims" / "results.json"
+HISTORY = HERE.parent / "comparison" / "results.json"
```

### `nucleation/drift/analyze_drift.py:95`

```diff
-    for batch in load_rows(HERE / config["paths"]):
+    for batch in load_rows(HERE / config["paths"].replace("p3_formal", "single_minimum").replace("p3_refine", "single_minimum_refinement")):
```

### `nucleation/drift/analyze_drift.py:208`

```diff
-    write_json(HERE / config["analysis_output"], result)
+    write_json(HERE / config["analysis_output"].replace("p3_formal", "single_minimum").replace("p3_refine", "single_minimum_refinement"), result)
```

### `nucleation/drift/kernels.py:101`

```diff
-        old = HERE.parents[1] / "round3" / "sims" / "validation.json"
+        old = HERE.parent / "baseline" / "initial" / "validation.json"
```

### `nucleation/drift/nucleation.py:357`

```diff
-        trial = load_json(HERE / f"{block.lower()}_pilot_run.json")
+        trial = load_json(HERE / f"{block.lower().replace('p3', 'single_minimum')}_pilot_run.json")
```

### `nucleation/drift/nucleation.py:363`

```diff
-            prior = load_json(HERE / "p3_formal_config.json")["estimate_seconds"]
+            prior = load_json(HERE / "single_minimum_config.json")["estimate_seconds"]
```

### `nucleation/drift/verify_shape.py:61`

```diff
-    (HERE / "p3_shape_validation.json").write_text(json.dumps(data, indent=2) + "\n")
+    (HERE / "single_minimum_shape_validation.json").write_text(json.dumps(data, indent=2) + "\n")
```

### `windows/effective_noise/analysis/replot.py:30`

```diff
-ROOT = Path(__file__).resolve().parents[4]
+ROOT = Path(__file__).resolve().parents[2]
```

### `windows/effective_noise/analysis/replot.py:32`

```diff
-ROUND10 = ROOT / "work/codex/round10"
+ROUND10 = ROOT / "stationary"
```

### `windows/effective_noise/analysis/replot.py:33`

```diff
-ROUND8 = ROOT / "work/codex/round8"
+ROUND8 = ROUND10 / "historical"
```

### `windows/prepared/sims/analyze.py:14`

```diff
-OLD = HERE.parents[1] / "round10" / "tables"
+OLD = HERE.parents[1] / "stationary" / "tables"
```

### `windows/prepared/sims/rare.cpp:3`

```diff
-#include "../../round10/sims/finite.cpp"
+#include "../../stationary/sims/finite.cpp"
```

### `windows/prepared/sims/replot.py:30`

```diff
-ROOT = Path(__file__).resolve().parents[4]
+ROOT = Path(__file__).resolve().parents[2]
```

### `windows/prepared/sims/replot.py:32`

```diff
-ROUND10 = ROOT / "work/codex/round10"
+ROUND10 = ROOT / "stationary"
```

### `windows/prepared/sims/replot.py:33`

```diff
-ROUND8 = ROOT / "work/codex/round8"
+ROUND8 = ROUND10 / "historical"
```

### `windows/stationary/historical/sims/analyze.py:11`

```diff
-sys.path.insert(0, str(HERE.parent.parent/'round7'/'sims'))
+sys.path.insert(0, str(HERE.parents[3]/"nucleation"/"drift"))
```

### `windows/stationary/historical/sims/analyze.py:176`

```diff
-    history = json.loads((HERE.parent.parent/'round6'/'sims'/'results.json').read_text())['baseline']
+    history = json.loads((HERE.parents[3]/"nucleation"/"comparison"/"results.json").read_text())['baseline']
```

### `windows/stationary/historical/sims/schedule.py:10`

```diff
-sys.path.insert(0, str(HERE.parent.parent/'round7'/'sims'))
+sys.path.insert(0, str(HERE.parents[3]/"nucleation"/"drift"))
```

### `windows/stationary/sims/analyze.py:16`

```diff
-OLD = HERE.parents[1] / "round8" / "sims"
+OLD = HERE.parent / "historical" / "sims"
```

### `windows/stationary/sims/finite.cpp:18`

```diff
-#include "../../round8/sims/model_data.hpp"
+#include "../historical/sims/model_data.hpp"
```

### `windows/stationary/sims/run.py:10`

```diff
-sys.path.insert(0, str(HERE.parents[1] / "round7" / "sims"))
+sys.path.insert(0, str(HERE.parents[2] / "nucleation" / "drift"))
```

### `windows/stationary/sims/verify.py:53`

```diff
-    for filename in ("z0_cells", "equal_asym12", "equal_asym21", "equal_sym",
+    for filename in ("historical_audit", "equal_asym12", "equal_asym21", "equal_sym",
```

### `windows/stationary/sims/verify.py:62`

```diff
-                if filename == "z0_cells" and row["round8_lo"]:
+                if filename == "historical_audit" and row["round8_lo"]:
```
