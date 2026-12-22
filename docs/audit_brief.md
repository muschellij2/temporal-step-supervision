# Adversarial audit brief: the TVS free-living wrist step-counting benchmark

Hand this to a fresh Claude or Codex session. It is written to be pasted whole.

---

You are auditing a pre-registered benchmark before it is written up. Your job is to **break it**, not to
confirm it. Assume the previous analyst was competent and still wrong somewhere: four defects were already
found in one day and every one of them reported success rather than failing. Do not accept any number below
without recomputing it from the per-participant files.

## Where things are

* Code and protocol: `/Users/johnmuschelli/Dropbox/Projects/temporal-step-supervision` (git, branch `main`).
* Full data and all caches: JHPCE, `/dcs05/ciprian/smart/temporal-step-supervision`. The TVS data exist **only**
  there. Submit work with `sbatch`; the login node kills long jobs. `source scripts/slurm/env.sh` first.
* Protocol: `docs/free_living_benchmark.md` -- the pre-registration. Sections 5 (endpoints) and 7 (analysis)
  are what the claims must answer to. Section 10 is the analyst's own write-up of contribution and limits.
* Scoring: `analysis/tvs_eval.py` (+ `.sh`), `analysis/stepcount_tvs.py`, `analysis/eldernet_tvs.py`,
  `analysis/indip_coverage.py`, `analysis/tvs_figure.py`.
* Results: `analysis/cache/tvs_eval/summary*.csv`, `summary.txt`; MicroWB replicate in
  `analysis/cache/tvs_eval_micro/`; per-participant inputs in each `per_participant/`.

## The claims to attack

1. The model ranking **inverts** between the two endpoints. In-bout MAPE: `orient_fl_cv_xyz` 18.1 [14.8, 22.0],
   `stepcount_ssl` 28.4 [23.4, 33.9]. Whole-recording MAPE: 105.3 [76.0, 149.0] and 21.7 [16.7, 27.6].
   Paired contrast vs `stepcount_ssl`: -10.3 [-13.9, -7.0] in-bout, +83.6 [+55.4, +126.1] whole-recording.
2. The mechanism is a missing false-positive term: balanced accuracy is equal (.847 vs .849) with opposite
   sens/spec (.86/.83 vs .73/.97); 215.3 of 251.6 free-living hours are outside any reference bout.
3. The reference is not the explanation: INDIP bouts span a median 96% of each recording, out-of-bout ENMO is
   8% of in-bout, and at most 9.9% of out-of-bout seconds are as active as the quietest quarter of walking.
4. Sensitivity (ii) is a **null**: MicroWB nests inside CWP, so CWP u MicroWB = CWP (190,063 ICs, 34.94 h both).
5. Augmentation and tier E conclusions are **endpoint-dependent**, not method facts (section 10).
6. Rankings survive sensitivity (i) alignment-flagged excluded, (iv) right-wrist excluded, and a coverage
   restriction to span >= 90%.

## Defects already found and fixed -- verify the fixes, then look for the next one

| Defect | Effect | Fix |
|:--|:--|:--|
| `<stem>_done.json` cache key records the participant only, not weights/rasters | every `released_oxwalk` number was computed with superseded bin ranges; in-bout MAPE was 48.2, is 39.7, and its Holm verdict flipped | `FORCE=1` rescore; `de085b4`, `aa784ca` |
| `--ref_levels cwp_micro` concatenated nested bout levels | reference appeared to double (190,071 -> 369,478 ICs); every MAPE rose; nearly reported as a finding | `merge_spans()` + IC dedupe; `0bbc014`, `7612d78` |
| `stepcount_tvs.sh` never passed `--force` | two rescores skipped every participant and reported 108 COMPLETED at 2 s/task | `aa784ca` |
| two `--summarise` jobs ran concurrently on one output directory | would have produced half-written tables read as results | one cancelled; no guard exists -- **consider this still open** |

## Invariants worth testing (the first two caught bugs above)

* Change the reference definition; `mass_in` and `peaks_in` **must** change. If `ref_steps` moves and `mass_in`
  does not, the spans did not actually move.
* `mass_all` must be invariant to the bout definition entirely.
* Re-run one participant with `--force` and diff every column against the cache: only what you intended may move.
* `bout_s` must equal the **union** duration, never a sum over possibly-overlapping or nested rows.
* Each participant must contribute exactly one row per (session, unit, system, model) to `summarise`; a tagged
  run repeating a model already in the untagged files double-counts it silently.
* 106 of 108 participants are scorable; MS_2024 and PFF_4059 have no wrist IMU and must have zero unit rows.

## Specifically go after

* **The bootstrap.** `_draws` / `boot` / `boot_p` / `holm` in `analysis/tvs_eval.py`. Are the draws genuinely
  paired across models? Is `holm` correct (it was checked against `statsmodels` once -- recheck)? `p` floors at
  0.001 with B=2000, so `p_holm` floors at 0.020; is that stated wherever it is reported?
* **MAPE as the summary.** It is asymmetric and unbounded above, which flatters undercounters and punishes
  overcounters. Does that alone manufacture the inversion? Recompute the headline with a symmetric measure
  (sMAPE, log-ratio, or Bland-Altman limits) and report whether the reversal survives.
* **The confound.** Tier E differs from stepcount in in-domain training data *and* free-living training data at
  once, so the in-bout win is unattributable. Is any claim in section 10 stronger than that allows?
* **Alignment.** 38 of 95 units are flagged (40%). Sensitivity (i) is a subset analysis, not a correction. Does
  anything depend on the flagged units being merely noisy rather than systematically wrong?
* **Coverage.** The 9.9% "ambulatory out-of-bout seconds" is an ENMO-threshold upper bound, not a step count.
  How much of `orient_fl`'s out-of-bout output could be real walking INDIP missed? Give a defensible bound.
* **The unregistered whole-recording table.** It is labelled unregistered. Confirm its Holm is applied within
  that table only, never pooled with the registered one, and that no conclusion leans on it alone.

## Deliverable

A findings list, most severe first. For each: the file and line, the specific wrong number or claim, what it
should be, and the command that demonstrates it. Say plainly which of the six claims survive, which need
weakening, and which fail. If a claim survives, say what you ran to try to break it -- "looks fine" is not a
finding and not a clearance.
