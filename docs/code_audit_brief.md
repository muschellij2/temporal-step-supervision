# Code audit brief: temporal-step-supervision

Hand this to a fresh Codex or Claude session, pasted whole. It audits the **code**. There is a separate
brief, `docs/audit_brief.md`, that attacks the **numbers**; do not duplicate it.

---

You are auditing the analysis code of a research repository before the paper built on it is submitted.
Your job is to find defects that would change a published number, not to tidy style. Assume the author was
competent and still wrong somewhere: several defects have already been found in this codebase, and **every
one of them reported success rather than raising an error**. That is the failure mode to hunt.

Report findings; do not refactor. Do not reformat, rename, or "improve" code you are not reporting on.

## Repository

`/Users/johnmuschelli/Dropbox/Projects/temporal-step-supervision`, git, branch `main`. About 8,100 lines:

| Area | Lines | What it is |
|---|---:|---|
| `analysis/*.py` | 4,586 | scoring and evaluation; the numbers in the paper come from here |
| `step_counting/` | 5,209 | the re-fitted U-Net: `orient_model.py`, `orient.py`, `inference.py`, plus `clemson/`, `oxwalk/`, `cross_dataset/` from the original authors |
| `scripts/*.py` | 1,814 | data preparation (`prepare_*.py`, `reduce_mobilised_tvs.py`), fitting drivers, `slurm/` |
| `R/functions.R`, `R/validation.R`, `_targets.R` | 799 | the `targets` pipeline that turns caches into the paper's tables and inline numbers |
| `tests/check_*.py` | 192 | three existing no-model parity checks |

`paper.qmd` and `paper.pdf` are gitignored but present locally; `data/` and `analysis/cache/` are gitignored
and are inputs, not code.

**Out of scope.** `scripts/clemson_video_events.py`, `scripts/clemson_groundvel_tune.py` and
`scripts/clemson_per_person.py`, together with the pose and camera-motion code in the sibling repo
`har_realworld_annotation`, validate the Clemson *video annotation*. No number in `paper.qmd` comes from them.
Skip them unless you are explicitly asked for a second pass; if you do look, the thing to check is the
held-out split (parameters fitted on P001-P010, every reported figure on P011-P030) and that the groundvel
summary reads the grid point `groundvel_choice.json` actually selected.

**Do not run anything that needs the cluster, a GPU, or the full TVS data** — the TVS recordings exist only on
JHPCE and are not yours to move. Everything you need to reason about is in the source plus the cached CSVs in
`analysis/cache/`. You may run the R pipeline (`Rscript -e 'targets::tar_make()'`), the three scripts in
`tests/`, and any `analysis/*.py` that reads only from `analysis/cache/`. Check before you run: if a script's
paths point at `data/` or `runs/`, read it instead of running it.

## The seven defect classes to hunt, in priority order

**1. Silent fallback to a missing input.** This class has already caused a real failure. `load_fl()` in
`R/validation.R` returns `NULL` when its input file is absent; every downstream table then renders `NA`, which
`f1()`/`ci_str()` print as `TBD`. A missing file and a pending result are indistinguishable in the output. The
same shape is in `load_seg`, `load_orient_fl`, `load_clip`, `load_run_cad`, and `input_stamp`/`glob_stamp`,
which drop non-existent paths without complaint. Find every place where absent input becomes a plausible-looking
value rather than an error, in R and in Python.

**2. Skeleton joins that swallow a typo.** The R tables are built as `sk %>% left_join(got)` against a
hard-coded skeleton (`FL_TIERS`, `FL_MODELS`, `MODELS3`, `RUN_ORDER`, `SEG_CELLS`, `ARM_LAB`, `FL_LAB`,
`TVS_MODELS`). A model name that is misspelled, renamed upstream, or absent from the cache produces a blank
row, not a failure. Cross-check every name in those vectors against the `model`/`arm`/`source` values actually
present in `analysis/cache/`, both directions: skeleton entries with no data, and data with no skeleton entry
(silently dropped from the paper).

**3. The same statistic computed twice in two languages.** `analysis/clip_length_bias.py` and
`tab_clip_bias()` in `R/validation.R` compute the same short-bout penalty; they disagreed until the R was
changed to match the Python's median-of-medians. Find every other quantity with two implementations —
candidates include percentage error and MAPE/MPE (`add_pe`/`summ_metric` in R vs the `ape_*`/`pe_*` columns
written by `analysis/tvs_eval.py`), the bootstrap CIs (`boot_mean` in R vs `boot` in `tvs_eval.py`), cadence,
and bout binning — and check they agree numerically, not just in intent.

**4. Held-out discipline.** The paper's central causal claim rests on two arms being scored on participants
held out of their own fold. Read `heldout_runs()` and `_cv_heldout()` in `analysis/tvs_eval.py` and verify
that the fold selected for a participant is one that **excluded** them, for tier E (`runs/orient_fl`) and
tier F (`runs/orient_fuller`) alike; verify the `in_training_tvs_lab` flag is set from the run's actual
training manifest and not from the model's name. Then verify the dedup in `summarise()` that selects one
untagged `*_done.json` per participant cannot pick up a tagged run.

**5. Units, sampling rates and rails.** This code mixes g and m/s² (`G = 9.81` appears in several files),
15/25/30/100/128 Hz (MAREA is 128 Hz, OxWalk 25 Hz resampled to 15, TVS 100 Hz), and clipping rails
(MAREA ±8.16 g, StrikeWatch 19.60). Trace each conversion and resampling step and look for a factor applied
twice, not at all, or in the wrong direction. `scripts/prepare_*.py` and
`analysis/eldernet_detection_extra.py` are the places to start.

**6. Fragile keying and float comparison.** `analysis/figures.py` keys subject IDs with
`(s_, a) if (s_, a) in tr.index else (str(s_), a)` and selects non-overlapping windows with
`(g.start_s - g.start_s.iloc[0]) % 10 < 1e-6`. Both are symptoms: int-vs-str subject IDs and float modulo
equality. Find every merge keyed on an ID whose dtype is not pinned, and every equality test on a float.
Report any merge that can silently drop or duplicate rows (`how=` and row counts before/after).

**7. Seeds and resampling.** `summ_metric()` calls `set.seed(1)` inside `group_modify`, so every group
resamples from the same seed; `tab_fl_matched()` seeds once outside the loop. Decide whether either is wrong
for the CI being reported, and check the Python bootstrap in `tvs_eval.py` for the same question. Also check
that paired bootstraps resample **participants**, not rows.

Beyond these, report anything that would change a number: division by a denominator that can be zero or tiny
in a percentage error, an off-by-one in window or bout boundaries, a `groupby` that drops `NaN` keys by
default, mutation of a shared DataFrame, or a `cue("always")` target whose rebuild does not actually
propagate (note that `tar_quarto(paper, ...)` does **not** invalidate on a change to `R/*.R`, which has
already produced a stale PDF twice).

## What to deliver

A single ordered list. For each finding:

1. `file:line`.
2. One sentence stating the defect.
3. A concrete failure scenario: inputs or state → the wrong output. Not "this could be unsafe".
4. Whether it affects a number currently in `paper.qmd` or `docs/free_living_benchmark.md`, and which one.
5. Confidence: **confirmed** (you ran something that demonstrates it — give the command and its output) or
   **suspected** (you reasoned to it from the source).

Rank by whether a published number moves, then by how likely the defect is to be real. Put the confirmed
findings first. If you find nothing in a class, say so explicitly — a class you did not get to is not the
same as a class you cleared, and I need to know which is which.

Last: list the three checks you would add to `tests/` to make the worst defect you found impossible to
reintroduce. Describe them; do not write them.
