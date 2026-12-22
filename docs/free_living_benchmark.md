# Free-living clinical benchmark: wrist step counting on Mobilise-D TVS

Specification for the benchmark reported in `paper.qmd` ("Free-living clinical benchmark"). It fixes the data, the reference,
the methods compared, the endpoints and the analysis before the results are read, so the comparison is not tuned to them.

## 1. Question

How accurately do wrist step counters measure steps during free-living walking in older adults and five clinical populations,
against a multi-sensor foot-worn reference, and is the error within the error of the reference itself?

## 2. Data

| | |
|:--|:--|
| Source | Mobilise-D Technical Validation Study (TVS), Zenodo 15861907, CC-BY-NC-ND 4.0 (derived data are not redistributed) |
| Participants | 108 with free-living data: healthy older adults (HA), Parkinson's disease (PD), multiple sclerosis (MS), proximal femoral fracture (PFF), COPD, congestive heart failure (CHF) |
| Wrist sensor | INDIP wrist IMU, 100 Hz, non-dominant wrist (almost all left) |
| Free living | ~2.5 h per participant at home and in the community, unscripted |
| Lab | Tests 4-11, all trials, with INDIP and Stereophoto (optical motion capture) as two independent references |
| Reduction | `scripts/reduce_mobilised_tvs.py` (JHPCE: `data/tvs/<cohort>/<id>/<session>/{wrist,wb,strides,ics}.csv.gz`) |

## 3. Reference

* **Steps**: INDIP initial contacts (ICs) at the ContinuousWalkingPeriod (CWP) level. One IC per foot contact, i.e. steps, not strides.
* **Where steps are defined**: inside CWP bouts. A method's count for a bout is the events (or probability mass / label width)
  inside the bout padded by 0.5 s at each end (bout Start/End sit on the first/last IC).
* **Outside bouts**: outside every bout of any level (CWP or MicroWB, padded 2 s for epochs, 0.5 s for counts) the reference
  has no steps. Steps detected there are reported as an upper bound on false positives (shuffling, short steps, arm movement),
  not scored as errors, because INDIP does not register every short stepping episode.
* **Reference error (noise floor)**: in the lab, the same bouts are measured by INDIP and Stereophoto; their disagreement
  (per-bout step count and cadence) bounds how well any method can agree with INDIP.
* **Clock alignment** (must pass before any result is read): per 15-min segment, the lag that best aligns (a) a model's step
  probability with the IC train (fine, +-3 s) and (b) wrist activity with the bout indicator (coarse, +-120 s), using only
  segments with at least 100 reference steps (with fewer, both estimates are noise). Expected: coarse lag ~0 and no trend
  in the lag along the recording. The fine lag is ambiguous by about one step period (the signal is periodic), so offset and
  drift come from a mid-scale lag: step probability and reference steps both smoothed to a rate (Gaussian, sd 1 s), +-10 s.
  A unit is flagged if its median |coarse lag| > 5 s, its median |mid lag| > 1 s, or the mid lag drifts (see the amendment below);
  flagged units are reported and excluded in a sensitivity analysis.

  **Amendment 1 (2026-12-21), drift criterion.** As first written this section flagged a unit whose mid lag drifted by more than
  0.1 s/h. On the completed free-living run that test flagged 62 of 95 units (74 of 95 flagged overall), which is far more than the
  "reported and excluded in a sensitivity analysis" role the criterion is given. The cause is that the threshold is below the
  estimator's own noise: a free-living unit yields a median of 5 segments with >= 100 reference steps over a ~2 h span, so the
  median standard error of the fitted slope is 0.494 s/h, about five times the threshold, and 75 of 77 units have a standard error
  larger than the threshold itself. Only 10 units have a slope that differs from zero at |t| > 2. The fixed threshold therefore
  measures sampling noise, not clock drift.

  The criterion is replaced by a noise-aware one: **drift is flagged when the fitted slope exceeds 0.1 s/h *and* differs from zero
  at |t| > 2** (t = slope / its standard error, from the least-squares fit of mid lag on segment time). The 0.1 s/h effect size is
  kept, so the amendment only adds the requirement that the data can resolve it. The original verdict is retained per unit as
  `f_drift_fixed` in `summary_align_flags.csv` so the change is auditable, and a unit whose median |mid lag| sits at the +-10 s
  search bound is additionally marked `f_saturated` (its true lag lies outside the search window, so its slope is meaningless).

  This amendment was made after the alignment QC was read but before any accuracy result was used, and it changes only which units
  enter the alignment sensitivity analysis. It does not touch any endpoint, estimator or comparison.

## 4. Methods compared

Every method sees the wrist signal as recorded (no axis remapping chosen on the labels).

| Tier | Method | Trained on TVS? | Role |
|:--|:--|:--|:--|
| A | `clemson`, `oxwalk`, `combined`, `all3` (temporal-step-supervision U-Net, our refits) | no | external validation |
| A | orientation arms `orient_xyz*` (VM channel, rotation / mirror / placement augmentation) | no | does augmentation transfer to free living |
| B | `released_clemson`, `released_oxwalk` (original authors' CV folds, ensembled; each fold also reported) | no | released model vs our changes |
| C | stepcount SSL and RF (OxWearables) | no | widely used open-source comparator |
| C | Koffman et al. algorithms (ADEPT, Oak, SDT, Verisense) where an implementation is available on the cluster | no | published benchmark set |
| D | ElderNet (gaitquality, dlgi settings) | **yes**: fine-tuned on TVS free living, test split not published | best case, reported separately |
| E | our arms trained with TVS lab + free living, 5-fold CV and leave-one-clinical-cohort-out (`orient_fl`) | held-out folds only | what TVS-specific training adds |
| F | `fuller_*` (trained with the TVS lab trials of the same participants) | same people, other session | flagged; not an independent test |

## 5. Endpoints

Participant is the unit of analysis.

**Primary.** Steps inside CWP bouts, summed per participant over the free-living recording: absolute percentage error (APE)
and signed error (PE) vs INDIP; summarised as MAPE and MPE over participants with 2000-sample participant-bootstrap 95% CIs.
For the U-Net models the count is the probability mass (the published estimator); the peak-decoder count is reported
alongside as a pre-specified secondary estimator, because the mass integrates low probabilities that the peaks ignore.

**Secondary.**
1. Agreement of participant totals: ICC(2,1), Bland-Altman bias and limits of agreement.
2. Steps outside every reference bout, per hour of non-walking time (false-positive bound).
3. Walking detection per 1-s epoch: reference walking = epoch at least 50% inside a CWP bout; reference not walking = no bout
   of any level within 2 s; method walking = at least 1 step in the epoch's 3-s neighbourhood (mass >= 1 / 3 s); sensitivity, specificity,
   balanced accuracy.
4. Bout cadence (60 x count / duration) vs INDIP cadence: median bias and median absolute error, by bout duration
   (<10, 10-30, 30-60, >60 s); the median free-living bout is ~11 s, so short bouts dominate.
5. Step segmentation inside bouts: phase-locking value of the method's step events to the INDIP IC cycle (random-time baseline
   reported). Event F1 with a fixed tolerance is not used: at these cadences a +-0.25 s tolerance scores shifted events as hits.
6. Lab: the same primary metric against INDIP and against Stereophoto, next to the INDIP-vs-Stereophoto disagreement.

## 6. Strata (pre-specified)

Clinical cohort; walking aid (yes/no); wrist side; gait speed tertile and cadence band (<80, 80-100, 100-120, >120 steps/min) of
the bout; bout duration. Reported for the primary metric and for cadence error.

## 7. Analysis

* Paired comparisons of each method with `all3` (the released recipe plus running data): difference in participant APE with a
  participant-bootstrap 95% CI; Holm correction over the pre-specified comparisons (tiers A-C vs `all3`; augmentation arms vs
  `orient_xyz`; tier E vs its tier-A counterpart).
* "Within reference error": a method's lab MAPE vs INDIP is compared with the INDIP-vs-Stereophoto MAPE on the same bouts; the
  claim is made only if the upper CI bound of the method's MAPE is below the reference disagreement.
* Sensitivity analyses: (i) excluding alignment-flagged units; (ii) counting the MicroWB level as reference too; (iii) whole-recording
  totals (including out-of-bout steps) against INDIP totals; (iv) right-wrist participants removed.
* **Unregistered secondary (added 2026-12-22):** the section 7 families are also run on the whole-recording endpoint
  (`ape_mass_all`, the endpoint of sensitivity analysis (iii)), with their own Holm correction, written to
  `summary_prespecified_whole_recording.csv`. This is **not** pre-registered: section 7 defines the comparisons on the
  primary endpoint, and this repeat was added only after the whole-recording result showed the primary endpoint charges
  nothing for steps outside the reference bouts. It is reported beside the registered table, never in place of it, and
  the two corrections are kept separate.
* **(ii) is a null by construction, established 2026-12-22.** The levels nest: a ContinuousWalkingPeriod groups consecutive
  MicroWB bouts, so every MicroWB interval lies inside a CWP one and most repeat it exactly. Over the 100 free-living
  participants the union of the two levels is 34.9384 h / 190,063 ICs against CWP's 34.9384 h / 190,071 ICs, so the
  reference does not move; MicroWB alone would be a *smaller* reference (32.7 h / 179,407 ICs), not a larger one. The
  analysis was written expecting MicroWB to add short bouts that CWP misses, which this dataset does not do. It is still
  run, and reported as a null.

## 8. Leakage rules

* No model whose training data include a participant's TVS data is scored on that participant except in tier E (held-out
  folds) and tier F (flagged).
* ElderNet is reported separately with the caveat that most TVS participants were in its fine-tuning data.
* Raster ranges, thresholds and the peak decoder settings are fixed before TVS is scored (0.2 height, 0.25 s minimum gap).

## 9. Outputs and code

| Output | Produced by |
|:--|:--|
| per participant: bouts x model, units x system x model, 1-s epochs, alignment | `analysis/tvs_eval.py` (`analysis/tvs_eval.sh`, Slurm array, CPU) |
| stepcount SSL / RF, same schema | `analysis/stepcount_tvs.py` (`analysis/stepcount_tvs.sh`) |
| ElderNet | `analysis/eldernet_tvs.py` (`analysis/eldernet_tvs.sh`) |
| tier E models | `scripts/orient_cv.py --cohorts clemson oxwalk marea tvs tvs_fl --tag orient_fl` (`scripts/slurm/orient_fl.sbatch`) |
| pooled tables | `python analysis/tvs_eval.py --summarise` -> `analysis/cache/tvs_eval/summary_*.csv`, `summary.txt` |
| paper tables | `_targets.R` (`R/validation.R`) |

Tables in the paper: methods x primary metric (free living); cohort x method; bout duration x cadence error; lab INDIP vs
Stereophoto vs methods; detection; alignment QC. Figures: participant APE by method and cohort; Bland-Altman for the best
tier-A/B/C methods; cadence error by bout duration.
