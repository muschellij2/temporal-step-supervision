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

1. The model ranking **inverts** between the two endpoints. The extreme case is `orient_fl_cv_xyz`, in-bout
   MAPE 18.1 [14.8, 22.0] against `stepcount_ssl` 28.4 [23.4, 33.9], whole-recording 105.3 [76.0, 149.0]
   against 21.7 [16.7, 27.6]; paired contrast vs `stepcount_ssl` -10.3 [-13.9, -7.0] in-bout, +83.6
   [+55.4, +126.1] whole-recording. **The paper does not lead with that arm** -- its headline inversion is
   `stepcount_rf` against `orient_fl_cv_xyz_vm_mirror`, where RF is the worse in bouts (34.0 against 30.5) and
   the better over the recording (25.9 against 29.1). Attack both: the extreme version is the easier target,
   the headline version is the one a reviewer sees.
2. The mechanism is a missing false-positive term: balanced accuracy is equal (.847 vs .849) with opposite
   sens/spec (.86/.83 vs .73/.97); 215.3 of 251.6 free-living hours are outside any reference bout.
3. The reference is not the explanation -- **this claim failed its own audit and is restated here as it should
   now read**: INDIP bouts span a median 96% of each recording, out-of-bout ENMO is 8% of in-bout, and 9.9% of
   out-of-bout seconds (13.9% weighted by seconds) are as active as the quietest quarter of in-bout walking.
   That last figure is an activity-threshold descriptor, NOT an upper bound -- walking below the threshold and
   non-walking arm movement above it are both possible by construction. The span does not establish continuous
   annotation either: 92 of 100 recordings contain an inter-bout gap over 10 minutes, median largest gap 2,224 s.
   Attack what is left: given that missed walking cannot be excluded, how much of the whole-recording gap could
   it plausibly account for, and does any conclusion in the paper require it to be zero?
4. Sensitivity (ii) is a **null**: MicroWB nests inside CWP, so CWP u MicroWB = CWP (190,063 ICs, 34.94 h both).
5. Augmentation and tier E conclusions are **endpoint-dependent**, not method facts (section 10).
6. Rankings survive sensitivity (i) alignment-flagged excluded, (iv) right-wrist excluded, and a coverage
   restriction to span >= 90%.
7. The **matched held-out contrast** isolates the free-living-training effect: `orient_fl_cv_xyz_place16`
   against `fuller_cv_xyz_place16`, same recipe, same folds, paired over participants scored by both
   (`MATCH_PAIRS` and `tab_fl_matched()` in `R/validation.R`). The claim is that free-living training gains
   in bouts and does not over the whole recording, with a CI spanning zero. This is the paper's only arm that
   escapes the tier E confound in claim 5's "go after" bullet, so it carries more weight than its size
   suggests -- check the pairing, the folds, and that `n` is the matched intersection and not a union.
8. **Running is a segmentation failure, not a counting one** (`sec-seg`, `sec-run-all`). Methods trained
   without running do not merely mis-count it; several report essentially nothing (stepcount RF, `oxwalk`
   ~4 steps/min against a true ~155), and ElderNet *inverts*, rising with cadence to about 140 steps/min and
   then falling. Verify these are real detector behaviour and not a windowing or resampling artefact of our
   harness -- a method fed the wrong sampling rate also goes silent.
9. **Clemson's step labels, which this paper uses as ground truth, were themselves made from video.** An
   independent check of that annotation now exists in the sibling repo
   (`har_realworld_annotation/docs/clemson_validation.md`): a pose pipeline reproduces the published counts
   to -0.26% (SD 4.40) per participant on 20 held-out people. It is **not** part of this paper's results and
   should not be audited as such; it is listed so you know the Clemson reference has been probed and where.
   Note the complication it surfaced: Clemson ships two annotation versions that disagree in 47 of 90 files.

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
should be, and the command that demonstrates it. Say plainly which of the nine claims survive, which need
weakening, and which fail. If a claim survives, say what you ran to try to break it -- "looks fine" is not a
finding and not a clearance.
