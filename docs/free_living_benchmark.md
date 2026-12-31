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
* **(ii) is a null, established 2026-12-22 by construction and then confirmed by running it.** The levels nest: a ContinuousWalkingPeriod groups consecutive
  MicroWB bouts, so every MicroWB interval lies inside a CWP one and most repeat it exactly. Over the 100 free-living
  participants the union of the two levels is 34.9384 h / 190,063 ICs against CWP's 34.9384 h / 190,071 ICs, so the
  reference does not move; MicroWB alone would be a *smaller* reference (32.7 h / 179,407 ICs), not a larger one. The
  analysis was written expecting MicroWB to add short bouts that CWP misses, which this dataset does not do. It is still
  run, and reported as a null: scoring the whole benchmark against CWP u MicroWB reproduces the primary tables to within
  0.06 percentage points of MAPE (non-deterministic float summation across runs, not a difference in the reference),
  with reference totals identical to the step -- 190,063 ICs and 34.94 h in both.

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
| headline figure (both endpoints, bootstrap error bars) | `python analysis/tvs_figure.py` -> `tvs_endpoints.png` / `.pdf` |
| figures | `analysis/figures.py` -> `analysis/fig_endpoints.{png,pdf}` (reported vs reference steps per participant on both endpoints, plus the matched held-out contrast) and `analysis/fig_running.{png,pdf}` (reported vs true cadence per MAREA recording, small multiples by method) |
| running check, NOT TVS (section 11) | `analysis/marea_stepcount.py` (stepcount env, then `--summarize`) -> `marea_running*.csv`; `analysis/strikewatch_stepcount.py` (stepcount env, then `--unet`) -> `strikewatch_stepcount.csv`; `analysis/clip_length_bias.py` -> `clip_length_bias.csv`; `analysis/eldernet_running.sh` (JHPCE) -> `eldernet_strikewatch/`, `eldernet_marea_force/`, `eldernet_marea_clip2g/` |
| paper tables | `_targets.R` (`R/validation.R`) |

Tables in the paper: methods x primary metric (free living); cohort x method; bout duration x cadence error; lab INDIP vs
Stereophoto vs methods; detection; alignment QC. Figures: participant APE by method and cohort; Bland-Altman for the best
tier-A/B/C methods; cadence error by bout duration.

## 10. What this benchmark contributes, and what it is upstream of

### The contribution

The measured object is not a method, it is **an endpoint**. Steps inside reference bouts and steps over the whole
recording rank the same models, on the same data, in opposite orders, and the gap is large: the best model on the
pre-registered in-bout endpoint is the worst on whole-recording totals by a factor of five. The in-bout endpoint has no
false-positive term, so it pays a detector for steps emitted in the 215 of 251 free-living hours the reference calls
non-walking. Most published free-living wrist validations use a bout-restricted reference, so a ranking from one is not
transportable to a deployment that counts whole days.

What is genuinely new here is the magnitude, with CIs, on a clinical free-living dataset with an independent foot-worn
reference -- and the corollary that **training on free-living data does not fix it and can make it worse**: tier E was
trained on free-living data from these very cohorts and has the largest whole-recording error of anything tested,
because what it learned was to fire liberally. The ElderNet null points the same way: a model fine-tuned on this dataset
is not significantly better than off-the-shelf stepcount on whole-recording totals.

Supporting, and weaker: MicroWB nests inside CWP in this dataset, which anyone reusing TVS needs to know.

**The endpoint dependence is not confined to the headline.** Running the same families on the whole-recording endpoint
(unregistered, see above) shows two conclusions that looked like method facts are endpoint facts:

* *Augmentation.* On the registered endpoint no arm helps and four hurt significantly -- mirror +11.4, rot +11.0,
  place16 +5.2, place8 +3.7. On the whole recording, mirror and rot are **not** significant (-3.0 and -3.6, Holm
  p = 1.000) and place8 significantly **helps** (-6.1, Holm p = 0.048). The mechanism is the same one as the headline:
  mirror and rot make a model conservative (sens .50, spec .98), which the in-bout endpoint punishes as missed steps
  and the whole-recording endpoint rewards as avoided false positives. Do not report "augmentation hurts" unqualified.
* *Tier E.* The reversal is confined to the raw `xyz` arms: +63.4 [46.2, 87.6] against tier A on the whole recording,
  against -22.8 on the in-bout endpoint. The `place16` and `vm_mirror` tier E arms do not reverse significantly
  (-11.6 Holm p = 0.420; -11.8 Holm p = 0.098; +0.5 and -1.8, both p = 1.000). The collapse is a property of the
  unaugmented free-living-trained model, not of tier E as a class.

* *The decoder.* This one is the sharpest, because the in-bout result looks unanswerable on its own. Against
  probability mass, the peak decoder improves free-living in-bout MAPE on **46 of 46** U-Net variants, by a mean of
  10.4 points (median 9.4, range 4.1-20.8) -- a result clean enough to look like grounds for promoting it from its
  pre-specified secondary role. On the whole recording it is **worse on 41 of 46**, by a mean of 16.6 points
  (`analysis/cache/tvs_eval/summary_models_peaks_all.csv`; `peaks_all = peaks_in + peaks_out`, exact here because
  MicroWB nests inside CWP so the two span sets coincide, verified to within 0.002 steps). `all3` goes 42.1 -> 30.6
  in-bout and 39.9 -> **61.7** whole-recording; `orient_xyz` 40.9 -> 28.1 and 41.9 -> **68.0**. The sign of
  `MPE_all_peaks` says why: mass under-counts outside bouts and peaks over-count, by 50-61% of the reference total
  for the raw arms. The exceptions are the models that already under-fire -- `orient_xyz_place16` (33.3 -> 25.6) and
  `fuller_xyz_place16` (25.7 -> 23.0) improve on both. In lab, where almost all of the recording is walking, the peak
  decoder wins on both endpoints (`all3` 42.1 -> 32.1 whole-recording). So the decoder's advantage is real wherever
  there is walking, and its cost falls on the non-walking time that dominates a free-living day. **The peak decoder
  should stay a secondary estimator.**

**What free-living training data actually buys: 7 points in-bout and nothing on the whole recording.** Tier E's
advantage was previously unattributable, because it differs from the comparators in two things at once. A matched
contrast settles half of it. `fuller_cv_xyz_place16` and `orient_fl_cv_xyz_place16` are the *same arm*, both scored
only by the 5-fold model that did not train on the participant being scored, and differ in exactly one thing: tier F
trains on Clemson + OxWalk + MAREA + TVS **lab**, tier E adds TVS **free living**. (The `fuller_*` rows elsewhere in
this document are the `full` protocol and are in-sample on TVS lab; these CV rows are not.) Paired participant
bootstrap over the participants scored by both arms -- **98 in free living, 104 in lab**, which are different
samples and must not be quoted as one (`analysis/tvs_eval.py`, JHPCE job 38614268):

| | n | without free-living data | with it | difference [95% CI] |
|:--|--:|--:|--:|:--|
| free-living, in-bout MAPE | 98 | 37.0 | 29.8 | **+7.24 [+5.80, +8.83]** |
| free-living, MAPE_all | 98 | 24.4 | 21.9 | +2.53 [-2.24, +6.53] |
| lab, in-bout MAPE | 104 | 25.7 | 22.7 | **+3.0 [+1.9, +4.2]** |
| lab, MAPE_all | 104 | 19.8 | 20.1 | -0.4 [-3.6, +2.9] |

Free-living training data is worth a tight, significant **7.24 points on the registered endpoint and nothing
measurable on the whole recording**. The mechanism is the one the headline rests on: it teaches the model to fire
more (`MPE_all` moves from -8.6 to +6.5, undercount to overcount), which the in-bout endpoint rewards as recovered
steps and the whole-recording endpoint charges back as false positives. This is the inversion demonstrated
*causally* within a single arm, rather than inferred across models that differ in many ways at once.

It also bounds the tier E collapse: the 105.3 `MAPE_all` belongs to the unaugmented `xyz` arm, not to free-living
training as such. With placement augmentation the same training data costs nothing on the whole recording. The
defensible statement is not "training on free-living data makes whole-recording error worse" but "it buys in-bout
accuracy that does not transfer, and in an unaugmented model it is actively dangerous".

**A short bout is measured worse than a long one, and most TVS bouts are short.** The U-Nets are trained on 60 s
windows, so a short bout gives little context and spends more of its samples on the edges, where the probability
trace has not ramped up. Measured on MAREA walking, where the truth is known, by cutting the same recordings into
clips (`analysis/clip_length_bias.py`, 4 walking conditions, 19 subjects), the penalty relative to scoring the
recording whole is:

| clip length | `all3` | `clemson` | `combined` | `oxwalk` |
|:--|--:|--:|--:|--:|
| 5 s | -8.7 | -14.4 | -12.6 | -6.0 |
| **11 s** (the median free-living CWP bout) | **-4.0** | **-5.6** | **-4.7** | **-2.4** |
| 30 s | -1.4 | -0.9 | +0.3 | -1.3 |
| 60 s | -0.1 | +1.6 | +0.7 | -0.7 |

So a few points of every U-Net's in-bout MAPE on TVS are bout length rather than method, and the effect is largest
for the models that are worst anyway. It does not reorder anything -- the spread between models is 10-20 points and
this is 2-6 -- but it is a floor that any bout-restricted free-living evaluation of a windowed model inherits, and it
is invisible unless you vary the bout length deliberately. stepcount and ElderNet are not affected in the same way
because both score fixed 10 s windows regardless of bout length; they simply cannot score a bout shorter than one.

The whole-recording endpoint is also **markedly noisier**: stepcount_ssl vs all3 is -13.7 [-17.2, -10.0] in-bout but
-18.2 [-35.1, -5.6] on the whole recording, and stepcount_rf, significant in-bout, is not on the whole recording
(-14.0 [-33.3, +0.1]). Out-of-bout false positives vary far more between participants than in-bout counts do, so the
unregistered table has less power despite larger effects. It is a corrective to the registered table, not a better
version of it.

The honest limits belong next to the claim. 100 participants at ~2.5 h each -- not full days; one dataset, one reference
system, almost all left wrist; 40% of units alignment-flagged (rankings survive sensitivity (i), but it is a lot); and
the headline comparison against stepcount is confounded, since tier E differs from it in in-domain training data
*and* free-living training data at once (the matched contrast above separates the second of those, not the first). The whole-recording endpoint carries its own
opposite bias: it charges a model for out-of-bout steps that may be walking INDIP missed, **and we cannot rule that
out**. The coverage check does not bound it. `amb_frac` (median 9.9%, 13.9% weighted by out-of-bout seconds) is the
share of out-of-bout seconds whose ENMO exceeds the 25th percentile of in-bout walking -- an activity-threshold
descriptor, not an upper or lower bound on unlabelled walking, since walking below that threshold and non-walking arm
movement above it are both possible by construction. Nor does the 96.4% median first-to-last bout span establish
continuous annotation: **92 of 100 recordings contain an inter-bout gap over 10 minutes**, with a median largest gap of
2,224 s. What survives is the measured span, the out-of-bout/in-bout ENMO ratio (~7.6%), and the activity fraction
itself; what does not survive is the claim that together they eliminate missed walking as an explanation.

So the defensible claim is **not** "stepcount is the best wrist step counter". It is that no single scalar ranks these
models, because their error profiles differ qualitatively: equal balanced accuracy (.847 vs .849), opposite
sensitivity/specificity trades. Report sensitivity, specificity and whole-recording totals; never bout-restricted MAPE
alone.

### What it is upstream of: the gaitquality (NHANES) analysis

`/dcs05/ciprian/smart/nhanes_80hz` runs **the same OxWearables stepcount models** benchmarked here as tier C
(`stepcount_models/ssl-20230208.joblib.lzma`, `rf-20230713.joblib.lzma`), and `code/R/07_gaitquality_mortality.R` adds
their daily step totals to `coxph` / `svycoxph` mortality models. This benchmark is therefore the measurement-validation
study for that exposure, and two things follow.

**The scientific pitfall.** NHANES has no reference bouts, so every step count there is necessarily a whole-recording
total -- the endpoint on which this benchmark says stepcount SSL is the best available model, and on which the model
that wins the in-bout endpoint is catastrophically wrong. Selecting a counter on in-bout MAPE and deploying it on NHANES
would import a systematic overcount into the exposure. That error is **differential, not a constant scale factor**: it
is driven by non-walking arm movement, which varies with health and activity, so it would bias the exposure-mortality
association rather than merely attenuate it. Two concrete consequences for that analysis: prefer **SSL over RF** (RF is
worse on both endpoints here -- 34.0 vs 28.4 in-bout, 25.9 vs 21.7 whole-recording, and `07_gaitquality_mortality.R`
now prefers SSL -- commit `35498bf`, "Use stepcount ssl as the primary model in 07 and 08b"; the
comment at `07_gaitquality_mortality.R:290` still reads "RF, else SSL" and is stale), and carry the whole-recording
bias (MPE about -13%, a systematic undercount) into the sensitivity analysis rather than treating the counts as
unbiased.

The SSL-over-RF point is much sharper than the TVS numbers alone suggest, and section 11 is why: on MAREA, **RF returns
exactly zero steps for 19 of 29 running recordings**, because its walk detector fires on 11.9% of running windows
against 99.9% of walking windows. NHANES participants who run therefore contribute a daily total with the running
deleted, while otherwise-identical walkers do not. That is not noise and not a scale factor -- it is a *differential*
undercount keyed to an activity that correlates with fitness, age and health, i.e. with mortality itself. Running
`stepcount_rf` as first choice in `07_gaitquality_mortality.R` builds that structure directly into the exposure. SSL has
no such hole (running MAPE 2.0%). This single finding is the strongest reason to have switched, independent of the TVS
result -- and the switch has already happened, so this now reads as a *post hoc* justification of `35498bf` rather than
a recommendation. The actionable remainder: any result still in circulation that was computed with RF daily steps
carries this hole, and the stale comment at `07:290` should be corrected so nobody reverts the default.

**The operational pitfall.** Both projects run as large Slurm arrays under one user, and JHPCE caps per *user*, not per
project: the `shared` QOS allows `cpu=400, mem=2.50T`, and only the `normal` QOS is held, so there is no second pool.
This bit twice on 2026-12-22. First `QOSMaxMemoryPerUser`: a ~151-job array at 17 G each reserved the full 2.50 T and
the TVS summarise could not start at all (worked around by rsyncing `per_participant/` down and summarising locally).
Then `QOSMaxCpuPerUserLimit`: 23 `metron-*` jobs at 16 cpus each held 368 of the 400-cpu cap, leaving 214 of 216
stepcount tasks pending. Neither failed loudly -- jobs simply sat in `PENDING` with a reason string nobody reads. Check
`squeue -u $USER -h -t PENDING -o "%j %r" | sort | uniq -c` before concluding a TVS array is stuck, and stagger the two
projects' arrays rather than running both at full width.

### Dataset provenance, verified 2026-12-23

* **Clemson** (Mattfeld, Jesch and Hoover; <https://cecas.clemson.edu/~ahoover/pedometer/>). 30 subjects,
  ages 19-27, mean 21.9, 15 women, 27 right-handed and 3 left-handed (P016-P018), from
  `data/clemson_demographics/demographics.csv` downloaded from the project site. The project **site** answers
  none of the protocol questions -- no device, no native rate, no wrist side -- but the three project papers in
  `pubs/` do (`mattfeld2017-pedom.pdf`, `mattfeld-diss.pdf`, `sensors-21-04260-v2.pdf`), and they agree:
  three **Shimmer3** units on the **non-dominant** wrist, hip and non-dominant ankle, recording accelerometer
  and gyroscope **at 15 Hz** (native, not resampled) at **+/-2 g** and +/-250 deg/s, synchronised to one
  computer clock. So 15 Hz is the collection rate, not a downsampling we or the release applied, and because
  placement is non-dominant the wrist side **varies by participant**: left for the 27 right-handed, right for
  P016-P018. A participant also wore a Fitbit Charge 2 beside the wrist Shimmer3 (not in the release we use).
  Gait types are "regular" (two laps of a ~400 m outdoor path), "semi-regular" (a scavenger hunt through a
  building, including stairs) and "unstructured"/"irregular" (building a Lego toy from bins around a room),
  about 10 min each. Ground truth is **manual annotation against synchronised 1280x720 / 30 fps iPhone 4 video**
  of the feet and legs, marked in a custom tool; 20 participants annotated by Mattfeld and 10 by S. Madhivanan
  with Mattfeld reviewing for consistency, ~4 h per participant, **60,853 steps** total. The papers single out
  a low-cadence subclass they call **shifts** (weight transfers that are steps but not part of a repeating
  pattern), which matters for us: the Clemson label set deliberately includes motions a cadence-locked model
  will not see. No licence or terms of use are stated on the page.
  One range check of our own: Clemson's +/-2 g is the narrowest full scale in the benchmark, but the wrist
  signal reaches its 2.0419 g rail on only **0.068%** of axis samples (0.0074% irregular, 0.108% regular,
  0.127% semi-regular, over 2.85 M samples), so the limit is nominal for walking and is not a confound in the
  Clemson-vs-MAREA amplitude comparison.
* **MAREA** (Khandelwal and Wickstrom, *Gait Posture* 2017;51:84-90; `pubs/1-s2.0-S0966636216305859-main.pdf`).
  **n = 20** healthy adults, 12 men and 8 women, mean age 33.4 (SD 7). Shimmer3 (Shimmer Research, Dublin),
  +/-8 g, **128 Hz**, on waist, **left wrist** and both ankles. Only **19** are usable here: subject 4 is absent
  from the source file (`data/marea/README.md`). Any count of 19 in this document is our subset, not the
  published dataset.

## 11. Running: an external check, not part of this benchmark

Everything in sections 1-10 is about walking. This section records a separate, **unregistered** result on other
datasets. It is not a TVS analysis and must never be pooled with one.

### TVS contains no running

The lab battery tops out at walking cadence. The manifest's `steps_per_min` is `60 * n_steps / bout_s`, and bouts run
first-step to last-step, so *n* steps span *n-1* intervals: on a short bout this overstates cadence badly. Every
apparently fast recording is a fragment -- the maximum, COPD 1051 Test7, is **6 steps in 1.8 s** (202 spm by the
manifest, 168 by step interval); Test7 bouts average 3.8 s and 7.8 steps. Restricting to bouts of >=10 s and >=12 steps
still leaves 335 of 675 lab recordings, and over those the maximum cadence anywhere in TVS lab is **120 spm**, p99 118,
none above 140. Free living is lower still (max 140 spm, no bout above 2 m/s). There is no running and no usable
high-cadence stratum. An earlier note in this project claimed Test7 gave one; that was reading the short-bout artifact.

### What the estimators do on running

MAREA (`data/marea`, heel strikes from shoe FSRs) is the only wrist dataset with per-step ground truth during running.
Median % count error, each model scored on the identical time span with truth matched to it
(`analysis/marea_stepcount.py --summarize` -> `analysis/cache/marea_running_summary.csv`):

| method | walking (4 conditions, 110-122 spm) | indoor_run | treadmill_run | outdoor_run |
|:--|--:|--:|--:|--:|
| | | *150 spm* | *150 spm* | *166 spm* |
| `stepcount_ssl` | -10.1 | -1.2 | -2.2 | -2.0 |
| `stepcount_rf` | -12.5 | **-100.0** | **-100.0** | **-100.0** |
| `clemson` | -8.2 | -26.2 | -19.7 | -32.9 |
| `combined` | -5.9 | -45.2 | -29.8 | -36.9 |
| `oxwalk` | +3.2 | -87.9 | -91.6 | -94.8 |

n = 29 running recordings from 19 subjects; 39 walking recordings. Every model is within about 12% on walking, so the
running column is a within-model contrast, not a between-model one.

**`stepcount_rf` returns exactly zero steps on 19 of 29 running recordings.** The cause is the walk detector, not the
counter: it fires on **11.9%** of running windows against **99.9%** of walking windows. RF does not miscount running,
it classifies running as non-walking and zeroes it. `stepcount_ssl`, whose detector fires on 98.9% of running windows,
is the one method here that is accurate on running (median MAPE 2.0%) -- plausibly because its encoder was pretrained
on unlabelled UK Biobank free-living data, which contains running, while the supervised U-Nets saw walking corpora only.

*The rejection replicates externally.* StrikeWatch cannot give step accuracy, but the broken thing on MAREA is a
*detector*, and that needs only the knowledge that every sample is running. On its 24 recordings -- different device,
different participants, outdoor rather than treadmill or corridor (`analysis/strikewatch_stepcount.py`):

| method | mean walk fraction | recordings with walk fraction < 0.5 | recordings given zero steps | median cadence |
|:--|--:|--:|--:|--:|
| `stepcount_rf` | 0.41 | **14 / 24** | **12 / 24** | 4 spm |
| `stepcount_ssl` | 0.87 | 3 / 24 | 2 / 24 | 145 spm |

Per participant RF is near-binary -- six sit at 0.00-0.03 and four at 0.88-1.00 -- so it is not grading running as
marginal, it is switching off for some runners entirely. SSL reports 147 spm where it accepts, a running cadence.

*The whole ordering replicates, not just the detector.* The U-Nets have no gate, so cadence is readable from every
recording without a step reference (`--unet`). Reported cadence on the same 24 recordings, against a running cadence
of roughly 150-180 steps/min:

| method | median reported cadence | min | max | MAREA running count error |
|:--|--:|--:|--:|--:|
| `all3` (trained with running) | **157 spm** | 102 | 166 | +1.8% (held out) |
| `stepcount_ssl` | 145 | 0 | 165 | -2% |
| `clemson` | 139 | 85 | 146 | -20 to -33% |
| `combined` | 99 | 8 | 132 | -30 to -45% |
| `stepcount_rf` | 4 | 0 | 151 | -100% |
| `oxwalk` | 4 | 1 | 17 | -88 to -95% |
| `eldernet` (end to end) | 203 steps in 25.3 min | | | -100% (gated) |

The rank order is identical to MAREA's on a different device, different participants and a different setting, with a
different readout (cadence rather than counted steps) and no step reference at all. `combined`'s 99 spm is the
walking-tempo lock caught in the open: it reports a plausible *walking* cadence for a running signal, which no count
check would flag as wrong.

On StrikeWatch the clipping is **confounded with acceptance**: RF accepts the *more* clipped recordings (r = 0.57;
mean clipping 0.29 where it accepts vs 0.20 where it rejects) and SSL the less clipped (r = -0.61). That confound has
since been resolved directly, and the answer matters.

*The clipping ablation.* MAREA is natively +-8.16 g with **nothing at that rail**, so it can be clipped to +-2 g to
manufacture a StrikeWatch-class device while changing nothing else (`analysis/marea_stepcount.py --clip 2.0`). The
match is close: clipping MAREA running rails 10.7-11.1% of axis samples and 25.2-27.2% of time points, against
StrikeWatch's 8.9% and 23.9%.

| | running acceptance | running MPE | zero-step recordings | walking acceptance | walking MPE |
|:--|--:|--:|--:|--:|--:|
| `stepcount_rf`, unclipped | 0.119 | -89.0 | 19 / 29 | 0.999 | -15.79 |
| `stepcount_rf`, clipped to +-2 g | **0.472** | -56.6 | **8 / 29** | 0.999 | -15.80 |
| `stepcount_ssl`, unclipped | 0.989 | -3.5 | 0 / 29 | 1.000 | -14.15 |
| `stepcount_ssl`, clipped to +-2 g | 0.944 | -8.4 | 1 / 29 | 1.000 | -14.15 |

Four things follow.

1. **The StrikeWatch correlations are largely a clipping artifact.** Clipping alone moves acceptance in both observed
   directions -- RF up, SSL down -- with running intensity held fixed. The r = 0.57 / -0.61 pair should not be read as
   evidence about intensity.
2. **Clipping makes the failure look *milder* than it is**, so StrikeWatch understates it. Flattening the high-g
   impact peaks apparently makes running resemble walking to RF's detector, which is tuned on walking-magnitude
   dynamics: acceptance quadruples and the undercount softens from -89.0 to -56.6. The honest number for a +-6-8 g
   NHANES-class device is the unclipped one, **0.119 acceptance and -89.0**.
3. **Walking is untouched, but running is not -- including for the recommended model.** Walking acceptance and
   count error are identical to three decimals in both arms, and clipping rails only 0.05-0.38% of walking axis
   samples, so a +-2 g device is adequate for walking. Running is a different matter even for `stepcount_ssl`, the
   model this work recommends: its running error more than doubles (-3.5 -> **-8.4**) and acceptance falls
   0.989 -> 0.944. The two biases run opposite ways, so StrikeWatch **understates RF's failure and overstates SSL's**
   -- the true SSL-RF gap on running is wider than StrikeWatch shows. Clipping is not a benign simplification of the
   signal; it is a net loss that happens to flatter the worse model.
4. **The confound is specific to stepcount's RF detector.** ElderNet, run through the same ablation
   (`analysis/cache/eldernet_marea_clip2g/`), barely moves: running acceptance goes from 0.000 / 0.008 / 0.000 to
   0.002 / 0.030 / 0.000 (indoor / outdoor / treadmill, filter on). Its rejection of running is not a clipping
   artifact, so StrikeWatch is a fair test of ElderNet in a way it is not of RF.

*Implementation check.* These stepcount numbers reproduce the published MAREA **walking** totals in
`analysis/cache/koffman_marea_totals.csv` to within 1.8 points on all eight comparisons (e.g. SSL outdoor_walk ours
-5.4 vs published -5.2; RF treadmill_walk -14.6 vs -14.4). That file has no running rows, so there is no published
comparator for the running column. The 450-step gap between RF's zero and the truth is three orders of magnitude
outside the harness's demonstrated agreement.

**It is a training-corpus property, not an architectural limit.** The held-out ablation (`scripts/cv_with_marea.py`,
`analysis/cache/cv_marea/`) changes only whether MAREA is in training: running MPE goes from **-54.2 / -50.0 / -46.7**
(no_marea) to **+3.6 / +0.5 / +3.4** (with_marea), while walking barely moves. This is why `all3` is the released
recipe plus running data.

*ElderNet (tier D) fails twice over: a detector that rejects running, behind an estimator that runs backwards on
it.* MAREA, OxWalk, Clemson and StrikeWatch are all out of sample for ElderNet -- it is in-sample for the TVS lab
trials only -- so this is a fair test of it. Measured by `analysis/eldernet_strikewatch.py` and
`analysis/eldernet_detection_extra.py --force-heads [--clip 2.0]` (`analysis/eldernet_running.sh`, JHPCE job
38599129); the unclipped MAREA arm reproduces `analysis/cache/eldernet_extra/` exactly.

* **The gate, on both datasets.** On MAREA the fraction of running windows called walking is 0.000 (indoor), 0.008
  (outdoor) and 0.000 (treadmill) with the static filter on, and 0.005 / 0.024 / 0.001 with it off -- **97.6-100%
  rejected either way**. On StrikeWatch, where every sample is running, **0.101** of windows are called walking with
  the filter on and 0.188 with it off; **21 of 24 recordings fall below 0.5**. As with `stepcount_rf`, running
  contributes almost nothing.
* **What that costs end to end.** Run as a free-living pipeline would run it (`gaitquality.run()`, dlgi settings),
  StrikeWatch's 25.3 minutes of continuous running yield **4 bouts of >= 10 s, 2.0 minutes called walking, and 203
  steps**. At the ~146 steps/min that `stepcount_ssl` measures there, the truth is about 3,700 -- a **95%
  undercount**, arrived at without a single error message.
* **Forced past the gate, the estimator inverts.** The heads are accurate on walking (step_count MAPE **3.8%** on
  MAREA, 4.0% on Clemson) and accurate on *slow* running, then collapse. Across 29 subject x activity running units,
  the correlation between true and reported cadence is **r = -0.81**: at 138 steps/min true the head reports 136, at
  162 it reports ~125, and at 180 it reports **57**. The sign holds within each running condition separately
  (indoor -0.79, treadmill -0.68, outdoor -0.56) while every walking condition is positive (+0.15 to +0.75). This is
  not an undercount that grows with speed; above roughly 140 steps/min the output moves *opposite* to the truth.
* **The architectural ceiling is real but is not what binds.** Every head is `max_mu * sigmoid(.)`
  (`gaitquality_pipeline.py:257`), with `max_mu` a hard multiplier not stored in the checkpoint: step_count
  **25.0 per 10 s = 150 steps/min**, cadence 150.0, gait_speed 2.0 m/s, gait_length 2.0. But over 19,234 MAREA
  windows the step head never exceeds **139.6** steps/min and the cadence head never exceeds 140.0 -- **no window
  comes within 10 steps/min of the ceiling**, on running or walking, clipped or not. The binding constraint is the
  learned function, not `max_mu`. (This corrects an earlier reading of these same numbers: MAE 5.95 per 10 s against
  bias -5.93 shows only that the error is one-directional, not that predictions are pinned at a bound.)
* **Raising `max_mu` is a gain knob, not a release.** Because nothing sits near the ceiling, moving it from 150 to
  160 simply multiplies every output by 1.067: MAREA running cadence bias improves from -26.6 to -18.1 steps/min and
  Clemson walking degrades from -0.4 to **+6.7**. It buys running accuracy out of the walking range the model was
  fitted for.
* **Clipping does not explain any of it.** Under the +-2 g ablation, running acceptance stays near zero
  (0.002 / 0.030 / 0.000) and the step head gets *worse*, not better: MAE 5.95 -> 8.65 per 10 s, MAPE 13.8% ->
  21.4%, while walking is unchanged (MAPE 3.8%, cadence identical to two decimals).

This is a failure mode of its own, distinct from the silence above and from the tempo lock and saturation below: an
**out-of-distribution inversion**, in which the estimator is confidently wrong in the wrong direction. A count-based
evaluation on walking data could never surface it, because on walking the model is accurate and the inversion never
engages.

Two further modes, both documented in `README.md` and `analysis/marea_segmentation.py`, are invisible to a count metric:
a **walking-tempo lock** (`combined` and the no_marea arm settle near 100-112 spm regardless of a true 150-180) and
**saturation** (with running in training the probability exceeds 0.5 for most of a running bout, so the hard-switch
decoder merges steps and finds 17% of them while the count stays right). Event F1 at +-0.25 s cannot show the latter:
events shifted by half a step score identically at every tolerance. This is the same failure of a metric to measure what
it appears to measure as the endpoint result in section 10, in a different guise.

### Why almost nobody has reported this

Wrist accelerometry plus per-step ground truth during running barely exists. Two candidate datasets were obtained and
examined on 2026-12-22, and **neither can support a step-count comparison**:

* **MoveSmart** (Ghaffarzadeh et al., *Sci Data* 2026, [10.1038/s41597-026-07183-6](https://doi.org/10.1038/s41597-026-07183-6);
  Zenodo 17376717, CC-BY-4.0; `data/movesmart_zenodo`). Apple Watch left wrist + waist at ~100 Hz with a force plate
  at 1000 Hz, 10 adults aged 26-41, walking / jogging / running / heel drops / step drops. The running is genuinely
  fast -- timing-gate speeds are 1.32 +- 0.18, **2.47 +- 0.34** and **3.71 +- 0.52 m/s** for walk, jog and run, well
  past anything in MAREA -- which makes it a real loss that it cannot be used. Three blockers, the third of which corrects an
  earlier error here:
  1. Trials are a **single pass of a 10 m walkway**, so ~5 s of signal: 203 running and jogging wrist trials, 17.0 min
     in total, median **4.90 s**, only 4 trials >=10 s (re-measured from the files; the timestamps are in ms). That is
     shorter than stepcount's and ElderNet's 10 s window, so neither can score a trial as recorded. Stitching trials
     would manufacture the continuity the protocol deliberately lacks.
  2. The U-Nets are fully convolutional and *do* run on a 5 s clip, but at that length they are no longer measuring
     what they measure on a recording. On MAREA walking, where the truth is known, cutting the same recordings into
     5 s clips costs **6.0 to 14.4 points** of undercount relative to scoring them whole (`analysis/clip_length_bias.py`,
     all four walking conditions, 19 subjects): `clemson` -8.2 -> -22.6, `combined` -6.3 -> -18.9, `all3` -0.5 -> -9.2,
     `oxwalk` +3.9 -> -2.1. A 5 s trial also contains the approach and the deceleration, not only steady locomotion,
     which deflates any count-over-duration estimate further.
  3. The force-plate reference is better than first reported here but still does not validate. **Correction:** the
     earlier claim of "a single AMTI OR6-7 plate, one deliberate footfall per trial" is **wrong**. There are
     **three** AMTI BP600900-6-2000 plates on a Gen 5 amplifier (serials 4853.1 / 4854.1 / 4855.1, one per `_f_7` /
     `_f_6` / `_f_8` file), and a running trial registers a median of **3** contacts across them (max 4), giving 2-3
     consecutive step intervals. Running trials yield 0.362 s between consecutive contacts = **166 steps/min**, a
     credible running cadence. But the walking control fails: the same construction gives a median **79.5 steps/min**
     for walking, where ~110 is expected, so consecutive plate contacts are evidently not consecutive steps at
     walking stride length. A reference that is wrong on the easy condition cannot be trusted on the hard one.

  Measured anyway, for the record (`analysis/movesmart_cadence.py`, subject x activity, no trial pairing -- the Apple
  Watch epoch timestamps and the plate `TIME_STAMP` headers disagree by 1.5-2.5 min with no constant offset): every
  U-Net reads 37-46% below the plate reference on **walking** as well as running, where MAREA puts the same models
  within ~8% on walking. The walking disagreement is the tell that this is measurement error, not a finding.

  Excellent for impact, vGRF and wrist-vs-waist placement work, which is what it was built for. (Note two
  inconsistencies for anyone reusing it: the Zenodo description says 757 trials / 584 matched where the paper says 492
  validated / 395 triad-complete, and only 183 trials have valid timing-gate speeds. A stray Word lock file carrying a
  named person's internship application also ships in the archive; it was deleted from our copy.)
* **StrikeWatch** (Ling et al., *2025 IEEE Annual Congress on AIoT*, 66-74; preprint arXiv 2510.24738v2 in `pubs/`; `data/strikewatch`, MIT code /
  CC-BY-NC-4.0 data). A custom 32 g wrist device, BMI323 IMU, 16 recruited and 12 released, two 1-minute outdoor
  running sessions each (one instructed forefoot, one heel), 25.3 min in total. Three blocking problems, the first two
  confirmed against the paper and the third measured here:
  1. The released CSVs carry only `x,y,z,a` with **no timestamps and no step events**. The authors *did* label every
     step, from iPhone video at 60 fps synchronised to the IMU -- "used to manually label each step as forefoot strike
     or heel strike" -- but that timing is not in the release; the labels survive only as a per-file class, in the
     filename. **This is the one dataset here that could be fixed by asking**: the per-step timings exist upstream.
  2. The series are not continuous recordings. Transition periods and the walking between the two sessions were cut
     and the remainder concatenated into two class pools, so cadence and inter-step intervals cross splice points.
  3. The IMU was configured at **+-2 g** (stated in the paper, section IV). At running, that rails. Quote the
     denominator or the number is ambiguous: **8.9% of individual axis-samples** sit at the +-19.61 m/s^2 limit
     (range 6.2-20.9% across recordings), which is **23.9% of time samples with at least one axis railed**
     (range 15.3-52.9%). The second figure is the relevant one for a model that consumes all three axes or their
     magnitude. The paper's own Figure 4 shows the signals flat-topped against the limit.
     The paper does not list this as a limitation -- its task is forefoot-vs-heel classification (best mean F1 0.847),
     for which clipped peaks evidently still carry signal. For counting or localising steps it is disqualifying.

  It is still good for exactly one thing, used above: **detector rejection**, which needs no step reference, only the
  knowledge that every sample is running. Scored that way it reproduces the MAREA ordering on independent data.

That leaves MAREA. The three HAR sets used for cadence plausibility (PAMAP2, WISDM 2019, RealWorld 2016;
`analysis/har_running_eval.py`) have activity labels but no step labels, and agree with the MAREA ranking: at a true
~150-180 spm, `oxwalk` reports 5 / 14 / 12 spm, `stepcount_rf` 0 / 59 / 145, `combined` 111 / 92 / 101, `clemson`
137-141 everywhere, while `stepcount_ssl` (146 / 146 / 150) and `all3` (139-150) track it.

Four failure modes, then, across five methods: **silence** (`stepcount_rf`, `oxwalk` -- the count is zero or near it),
**a learned tempo prior** (`combined`, no_marea -- output locks near walking cadence), **saturation** (with_marea --
the count is right and the localisation is gone) and **out-of-distribution inversion** (ElderNet -- above ~140
steps/min the reported cadence falls as the true one rises, r = -0.81, and a gate stops it trying in the first
place). Only the first is obvious from a count.

So the claim to make is **not** "wrist step counters fail on running" -- SSL is an existence proof against that. It is
that **failure on running tracks the training corpus, is total rather than graded in the detector-gated methods, and is
unmeasurable on every public wrist dataset but one.**
