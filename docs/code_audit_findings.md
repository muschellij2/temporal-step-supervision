# Code audit findings (31 December 2026)

Scope: `docs/code_audit_brief.md`. This is a source and local-cache audit; the Clemson video scripts are excluded. Findings are ordered by impact on numbers in the current paper. **Confirmed** means the stated command or local-cache calculation reproduced the failure. No analysis code was changed.

## Findings

1. **Confirmed — the running figure and table mix time denominators.** `analysis/figures.py:137-148` divides stepcount predictions by the total duration of whole inference windows, but divides reference steps by the full recording duration. The two cadences therefore describe different spans. `analysis/figures.py:164` writes this result to `running_cadence.csv`; `R/validation.R:266-274` then prints it in `paper.qmd:40` and the running-method table. On the 29 MAREA running recordings, stepcount SSL's median percentage error is **-5.27% in the paper, versus -2.02%** when counts are compared on the matched span already calculated by `analysis/marea_stepcount.py:117-145` (`analysis/cache/marea_running.csv`). Walking changes from **-12.17% to -10.07%**. RF's running median remains -100%, so this defect does not explain its running failure. Demonstration: `python -c 'import pandas as p; a=p.read_csv("analysis/cache/running_cadence.csv"); b=p.read_csv("analysis/cache/marea_running.csv"); print((100*(a.query("method == \"stepcount_ssl\" and run").pred/a.query("method == \"stepcount_ssl\" and run").true-1)).median(), b.query("method == \"stepcount_ssl\" and activity in [\"indoor_run\",\"outdoor_run\",\"treadmill_run\"]").mpe.median())'` prints `-5.269... -2.016...`. Use one matched time span for both rates.

2. **Confirmed — a successful `tar_make()` can leave the paper stale.** `_targets.R:118-119` relies on `tar_quarto(paper, ...)` to track the manuscript's R dependencies. Before this audit, `paper.pdf` contained 30 missing numeric table cells although the cached `tab_fuller_main` target already contained all 10 populated rows. `OMP_NUM_THREADS=1 KMP_USE_SHM=0 Rscript -e 'targets::tar_make(callr_function=NULL)'` ran successfully and rebuilt only stamps; it skipped `paper`. `targets::tar_invalidate(paper)` followed by the same `tar_make()` populated all 30 cells (the only remaining two occurrences of “TBD” are explanatory prose). This affected the PDF that a reviewer would have read; the local PDF is now refreshed. Changes to sourced R code or target values need to invalidate the paper explicitly, or be tracked as declared dependencies.

3. **Confirmed — missing wrist input can be marked “done.”** `analysis/tvs_eval.py:69-73,339-374` turns an absent `wrist.csv.gz` into an empty frame, skips both sessions, writes empty outputs and `<stem>_done.json`, and subsequently reports `done` without rescoring. A temporary participant containing only `info.csv` printed `HA 9001: 0 bout rows, 0 unit rows`, wrote `HA_9001_done.json`, then printed `HA 9001: done` on the next call. A missing transfer can therefore reduce the participant count without a task failure. The present MicroWB cache has 106 participants with units and two known participants with empty stepcount files (`MS_2024`, `PFF_4059`); I did **not** establish a wrong current paper count from this path. Test command: call `run_participant(SimpleNamespace(tvs=tmp/'tvs', out=tmp/'out', tag='', force=False, ref_levels='cwp'), 'HA', '9001', [])` with `tmp/tvs/HA/9001/info.csv` present and no session files.

4. **Confirmed — missing data and model-name typos render as plausible placeholders.** `R/functions.R:31-35,56-57`, `R/validation.R:81-93,197-209` discard missing paths and left join calculated results to a fixed skeleton. `Rscript -e 'source("R/functions.R"); source("R/validation.R"); x <- tab_fl_endpoints(load_fl(list(files=character()))); cat(nrow(x),sum(is.na(x$MAPE)),f1(x$MAPE[1]))'` prints `19 19 TBD`. With the real participant CSV loaded, changing one `FL_TIERS$model` entry to `all3_typo` produces a row labelled `all3_typo` with `TBD` MAPE, while omitting the real model. Current local targets are populated for all 19 `FL_TIERS` rows, all 16 `FL_MODELS` rows, all 12 orientation/free-living rows, and all 7 running methods. Four empty 30 Hz/no-MAREA segmentation skeleton cells are intentionally filtered from the paper (`paper.qmd:333`); they are not missing results claimed in the paper. The failure mode remains open for future inputs.

5. **Suspected — tagged scoring can silently double a model.** `analysis/tvs_eval.py:641-656` concatenates every `*_units.csv.gz` but checks uniqueness only for untagged `*_done.json` metadata. A tagged rescore that repeats an untagged `(cohort,id,session,unit,system,model)` row doubles `ref_steps`, `mass_in`, `mass_all`, and `bout_s` in `participant_totals()`, yet the participant still contributes one row and normal looking APE. The script itself warns about this in `analysis/tvs_eval.sh:15-17`. In the local MicroWB per-unit cache, 99,432 rows had **zero** duplicate keys; the primary per-unit cache is absent locally, so I cannot clear its current values. Add a unique-key assertion before aggregation.

6. **Suspected — the training cache key ignores the requested recipe.** `scripts/orient_cv.py:66-72` returns as soon as a scored CSV exists, before checking the saved training configuration, seed, cohorts, or checkpoint. A rerun with changed folds or training data and the same tag can report `skip ... (scored)` and leave the old result in the paper. The actual model checkpoints and training manifests are unavailable locally, so I cannot show that a current number moved. The scored CSVs do show one fold per subject and zero fold mismatches across the 104 subjects shared by `orient_fl` and `orient_fuller` place-16 arms; this checks the CSV assignment, not what the checkpoints trained on.

## Seven-class disposition

| Class | Result |
|:--|:--|
| 1. Missing input fallback | Confirmed in R and `tvs_eval.py` (findings 3–4). |
| 2. Skeleton joins | Confirmed failure with an injected typo; no unexplained empty row in the current principal tables (finding 4). |
| 3. Duplicate statistics | R endpoint means equal Python participant means to <5e-14; R and Python clip penalties equal to <3e-14. The separate running figure calculation disagrees materially (finding 1). |
| 4. Held-out discipline | Scored CSVs agree on folds for 104 shared subjects; the checkpoints' training manifests could not be inspected (finding 6). |
| 5. Units, rates, rails | MAREA 128 Hz input is passed as 128 Hz to ElderNet; stepcount SSL uses 30 Hz, RF the native rate; U-Net inference resamples to each model's 15/25 Hz rate. The three existing parity checks passed using `/Users/johnmuschelli/miniconda3/bin/python`; released-weight parity was within 0.5% for all 129 recordings. No additional factor-of-rate defect was established. |
| 6. Fragile keys/floats | Current stepcount subject joins lose zero rows; ElderNet's non-overlap window selection gives the same number of rows as positional every-tenth selection in all 68 local groups. No current number defect established. |
| 7. Seeds/resampling | Reusing seed 1 for each marginal R CI does not change the estimand; matched R bootstrap samples participants in pairs. Python `holm()` equals `statsmodels` exactly on the 20 registered comparisons. No defect established. |

The local primary `analysis/cache/tvs_eval/per_participant/` directory and `runs/orient_fl` / `runs/orient_fuller` checkpoints are absent. JHPCE could not be reached from this workspace (`ssh -G jhpce` reports `No user exists for uid 504`). This prevents an end-to-end clearance of primary unit scoring and actual training membership. The MicroWB per-unit cache was checked instead: 216 unit files, 106 participants with rows, zero duplicate keys, and exact recomputation of all 14,784 participant-summary rows on the shared columns.

## Three checks to add (descriptions only)

1. A fixture with a missing wrist file must fail before writing `done.json`; a known no-wrist participant must be explicitly allowlisted.
2. A miniature untagged-plus-tagged `per_participant` directory with one repeated model must make `summarise()` fail on duplicate `(cohort,id,session,unit,system,model)` keys.
3. Recompute the running table from matched count windows and their matched reference events, asserting the same duration and the expected SSL -2.0% running median on the current fixture.

---

## Resolution of the two items that needed JHPCE (31 December 2026)

Run as `tests/check_tvs_integrity.py` (SLURM job 38840376, repo root on JHPCE). Both of the audit's
open suspicions are now closed against the **primary** cache, not only the MicroWB replicate.

**Finding 5 (tagged scoring could double a model) — CLEARED.** 428 unit files, **106,988 rows,
106,988 distinct `(cohort, id, session, unit, system, model)` keys**: no repeats between the
untagged files and the `_stepcount_`, `_eldernet_` and `_fullercv_` rescores. Six zero-byte unit
files were skipped, all belonging to `MS_2024` and `PFF_4059`, the two participants with no wrist
IMU. The absence of a guard in `summarise()` remains a real hazard for future rescores; the check
now exists to catch it.

**Finding 6 (the cache key ignores the recipe) — CLEARED for the fold assignment.** Verified from
the *training-time* record rather than circularly from the scored output: each fold's `config.txt`,
written by `orient_cv.py` when the checkpoint was trained, lists `test_subjects`, and for all five
CV arms that list matches the subjects the corresponding scored CSV reports, exactly. No participant
is scored by a fold that did not hold them out, and each is held out by exactly one fold.

| arm | TVS participants | pool | test sizes |
|:--|--:|--:|:--|
| `orient_fl/xyz` | 106 | 194 | 40, 40, 39, 39, 36 |
| `orient_fl/xyz_place16` | 106 | 194 | 40, 40, 39, 39, 36 |
| `orient_fl/xyz_vm_mirror` | 106 | 194 | 40, 40, 39, 39, 36 |
| `fuller/xyz_place16` | 104 | 192 | 39, 39, 39, 39, 36 |
| `fuller/xyz_place8` | 104 | 192 | 39, 39, 39, 39, 36 |

What this does **not** establish: that `orient_cv.py`'s data loader honoured the split it recorded.
It establishes that the split recorded at training time and the split the scores claim are the same
split, which is the link the audit could not make from the scored CSVs alone.

Two earlier failures of this check were defects in the check, not the data. It first required the
`(n_train, n_test)` pair to be constant across folds; 194 subjects over 5 cohort-stratified folds
cannot divide evenly, and the sums were constant throughout (154+40 = 155+39 = 158+36 = 194). It
then failed on a zero-byte unit file, because `read_csv` raises before a frame exists to test.
