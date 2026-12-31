# Numbers audit findings (31 December 2026)

Scope: `docs/audit_brief.md`, checked against the rebuilt `paper.pdf` and local CSV caches. The primary run's `per_participant/` files and JHPCE access are unavailable in this workspace, so the main claims were recomputed from `summary_participants.csv`, not independently from raw primary units. The MicroWB run **does** have per-unit files and was checked from those files. Clemson video validation is outside this paper and was not audited.

## Findings, most consequential first

1. **The paper's headline RF versus VM/mirror ranking inversion is metric dependent.** `paper.qmd:40-41,637-640` and `R/validation.R:197-209` use mean absolute percentage error, which penalizes overcounts more than equal-sized undercounts. The published point estimates are correctly recomputed from 100 participant rows: stepcount RF versus `orient_fl_cv_xyz_vm_mirror` is **34.0 versus 30.5% in bouts**, and **25.9 versus 29.1% whole recording**. The whole-recording MAPE difference RF-minus-VM is -3.20 points with a paired 2,000-draw 95% bootstrap interval of **-18.0 to +7.2**. With the symmetric count error `200 × |reported − reference| / (reported + reference)`, RF is worse on **both** endpoints: **49.35 versus 42.05%** in bouts (paired RF-minus-VM difference 7.29 points, 95% participant bootstrap 2.22 to 12.98) and **33.54 versus 22.76%** whole recording (difference 10.77, 3.73 to 18.23). The in-bout/whole endpoint difference remains real, but this particular rank reversal does not survive the metric check explicitly requested in the brief. The extreme `orient_fl_cv_xyz` versus `stepcount_ssl` inversion **does** survive symmetric error (22.99 versus 41.39% in bouts; 54.02 versus 30.99% whole recording). The manuscript should qualify the headline as a MAPE ranking and show its metric sensitivity.

2. **The claimed coverage-restriction robustness fails for the headline pair.** `docs/audit_brief.md:65` says rankings survive restriction to reference span ≥90%. Joining `analysis/cache/indip_coverage.csv` to `analysis/cache/tvs_eval/summary_participants.csv` by participant ID leaves 76 of 100 participants. Within that subset, RF versus VM/mirror MAPE is **30.6 versus 26.6% in bouts** and **24.8 versus 18.8% whole recording**: VM/mirror is better on both. The paired whole-recording difference RF-minus-VM is **+6.06 points** (10,000 participant bootstrap resamples: 95% CI +0.32 to +11.66). Among the 24 excluded participants, VM/mirror whole-recording MAPE is 61.7% versus RF's 29.2%, explaining the full-sample reversal. `orient_fl_cv_xyz` versus SSL still reverses in the coverage subset (15.5 versus 24.0% in bouts; 70.4 versus 17.6% whole recording). The broad “rankings survive” claim should be narrowed to the pairs for which it holds.

3. **The 9.9% activity fraction cannot bound missed walking.** `analysis/indip_coverage.py:62-80,106-117` defines `amb_frac` as out-of-bout seconds with ENMO above the **25th percentile of in-bout walking**. It reports a median of 9.95% (13.87% when weighted by out-of-bout seconds), but true walking below that threshold is possible by construction, and non-walking arm movement above it is possible too. This threshold fraction is neither an upper nor a lower bound on unlabelled walking, and cannot bound `orient_fl`'s out-of-bout steps. The 96.4% median first-to-last bout span also does not establish continuous annotation: **92 of 100** recordings contain an inter-bout gap over 10 minutes, and the median largest gap is 2,224 seconds. The measured span, ENMO ratio (~7.6%), and activity fraction survive; the statement that they rule out missed walking as the whole-recording explanation is unsupported. `docs/free_living_benchmark.md:248-249` and the audit brief should call 9.9% an activity-threshold descriptor, not an upper bound.

4. **The paper's stepcount SSL running percentage is calculated on mismatched spans.** `analysis/figures.py:137-148,164` builds `running_cadence.csv` with full-recording reference cadence and window-covered prediction cadence; `R/validation.R:266-274` prints the result in `paper.qmd:40` and the running-method table. The refreshed PDF says **-5.3%** median running error and **-12.2%** walking error. The matched-span evaluation already in `analysis/cache/marea_running.csv` gives **-2.0% running** and **-10.1% walking** on the same recordings. The 29-run RF median remains -100% under both calculations. Correct the cadence table and inline SSL claim; see the code audit for the exact failure path.

5. **The matched-contrast prose uses stale intervals and an imprecise sample description.** `R/validation.R:215-234` and the current `tab_fl_match` give 98 matched participants in free living: gain **7.24 [5.80, 8.83]** points in bouts and **2.53 [-2.24, 6.53]** over the whole recording. `docs/free_living_benchmark.md:199-207` still prints older intervals **[5.7, 8.7]** and **[-2.4, 6.7]**. The lab contrast has **104**, not 98, matched participants; the prose immediately above that four-row table says “98 participants scored by both.” The conclusion survives, but the document should use the current intervals and distinguish the two sample sizes.

6. **Bootstrap p-value resolution is easy to overread.** `analysis/tvs_eval.py:510-516,592-638` uses 2,000 bootstrap draws with the `+1` correction. The smallest attainable raw two-sided p-value is **0.0009995**, and with the 20 registered comparisons the Holm-adjusted minimum is **0.01999**. This is not a numerical error; any p-value at that floor means “at or below the resolution of this bootstrap,” not evidence of the displayed precision. The recalculated registered and whole-recording files match the cached tables to floating-point precision, and `holm()` matches `statsmodels` exactly.

## Claim disposition

| Brief claim | Audit result |
|:--|:--|
| 1. Endpoint ranking inversion | **Needs weakening.** Both quoted MAPE contrasts reproduce, and the extreme contrast survives symmetric error. The paper's headline pair does not reverse under symmetric error or within the ≥90% coverage subset. |
| 2. Missing false-positive term and detection tradeoff | **Survives as a calculation.** From the participant cache, free living totals 251.61 hours and 215.29 hours outside reference bouts. Detection means for `orient_fl_cv_xyz` versus SSL are sensitivity 0.860/0.727, specificity 0.834/0.971, balanced accuracy 0.847/0.849. The named detection contrast concerns the extreme raw-xyz arm, not the headline VM/mirror arm (which is 0.703/0.935/0.819). |
| 3. Reference coverage rules out the explanation | **Needs weakening.** The reported descriptors reproduce, but the asserted upper bound is mathematically invalid and the long unlabelled gaps prevent ruling out missed walking. |
| 4. MicroWB sensitivity null | **Survives to reported precision.** The shared model/participant rows have unchanged `mass_in`, `mass_all`, `bout_s`, and `out_s` to ≤0.001. Recomputed free-living `all3` MAPE is identical to six decimals; the largest MAPE difference among shared models is 0.0000006 points. Both scoring summaries have 190,063 deduplicated free-living reference ICs for `all3`. |
| 5. Augmentation and tier E depend on endpoint | **Survives the cached-table check.** The two pre-specified comparison tables have 20 rows each and separate Holm corrections; they reproduce exactly from `summary_participants.csv`. The tier E raw-xyz whole-recording contrast remains +63.4 points, while other tier E arms are much smaller. |
| 6. Rankings survive all restrictions | **Fails as written** for the ≥90% coverage restriction and the paper's headline pair. Alignment-flag and right-wrist sensitivity tables preserve that pair's full-sample MAPE ordering. |
| 7. Matched held-out contrast | **Survives at the available level, with a checkpoint caveat.** The R calculation uses the 98-person intersection, bootstraps within participant, and reproduces 7.24 [5.80, 8.83] in bouts and 2.53 [-2.24, 6.53] whole recording. Scored CSVs assign each of 104 shared TVS subjects to exactly one fold and the same fold in both arms; actual checkpoint training manifests could not be inspected locally. |
| 8. Running segmentation failure | **Survives the cached cross-dataset check, with one SSL number corrected above.** MAREA: RF's walking detector accepts 11.9% of running windows and gives zero steps on 19/29 recordings, versus SSL acceptance 98.9%. StrikeWatch: RF and oxwalk medians are 4.0 and 4.18 steps/min; the U-Nets have no walk gate. ElderNet's forced-head cadence decreases as reference cadence rises (29 running recording means, correlation -0.836); MAREA is passed to ElderNet at 128 Hz and resampled internally to 30 Hz. Raw model reruns were unavailable, so sampling-rate artefacts are not completely excluded by a fresh execution. |
| 9. Clemson video validation | **Out of scope**, as the brief specifies; no paper result was attributed to it. |

## Reproduction commands

All commands below read local caches. They do not require the TVS cluster data.

```bash
# Recompute the paper's two endpoints and the ≥90% subset.
python - <<'PY'
import pandas as pd
p = pd.read_csv('analysis/cache/tvs_eval/summary_participants.csv').query("session == 'free_living' and system == 'INDIP'")
c = pd.read_csv('analysis/cache/indip_coverage.csv')
pair = ['stepcount_rf', 'orient_fl_cv_xyz_vm_mirror']
for name, q in [('all', p), ('span>=90%', p[p.id.isin(c.loc[c.span_frac >= .9, 'id'])])]:
    print(name, q[q.model.isin(pair)].groupby('model')[['ape_mass_in', 'ape_mass_all']].mean())
PY

# Recompute symmetric error and its paired participant CI for the headline pair.
python - <<'PY'
import numpy as np
import pandas as pd
p = pd.read_csv('analysis/cache/tvs_eval/summary_participants.csv').query("session == 'free_living' and system == 'INDIP'")
a, b = 'stepcount_rf', 'orient_fl_cv_xyz_vm_mirror'
w = p[p.model.isin([a, b])].pivot(index='id', columns='model', values=['ref_steps', 'mass_in', 'mass_all'])
rng = np.random.default_rng(20261222)
for endpoint in ['mass_in', 'mass_all']:
    err = {m: 200 * (w[endpoint][m] - w['ref_steps'][m]).abs() / (w[endpoint][m] + w['ref_steps'][m]) for m in [a, b]}
    difference = (err[a] - err[b]).dropna().to_numpy()
    draws = rng.choice(difference, size=(10000, len(difference)), replace=True).mean(axis=1)
    print(endpoint, err[a].mean(), err[b].mean(), np.quantile(draws, [.025, .975]))
PY

# Check the running-number discrepancy against the matched-span cache.
python - <<'PY'
import pandas as pd
a = pd.read_csv('analysis/cache/running_cadence.csv')
b = pd.read_csv('analysis/cache/marea_running.csv')
x = a[(a.method == 'stepcount_ssl') & a.run]
y = b[(b.method == 'stepcount_ssl') & b.activity.isin(['indoor_run', 'outdoor_run', 'treadmill_run'])]
print((100 * (x.pred / x.true - 1)).median(), y.mpe.median())
PY
```

The original 100-participant primary unit-level files are not local; `analysis/cache/tvs_eval_micro/per_participant/` was independently regrouped: 99,432 unit rows had zero duplicate participant/unit/model keys, and the 14,784 shared summary rows agreed exactly on reference steps, in-bout mass, whole-recording mass, and bout duration. A complete primary scoring audit still requires the JHPCE files and model checkpoints.
