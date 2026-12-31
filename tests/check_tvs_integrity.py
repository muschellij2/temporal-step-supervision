#!/usr/bin/env python3
"""Two checks the local workspace could not run: duplicate scoring rows, and held-out discipline
verified against the TRAINING record rather than against the scored output.

Both come from the Codex audits (docs/code_audit_findings.md, findings 5 and 6), which could not
reach JHPCE. Neither is a style check: each can move a published number without any task failing.

CHECK 1 -- duplicate unit rows.
`summarise()` in analysis/tvs_eval.py concatenates every `*_units.csv.gz` under per_participant/,
but enforces uniqueness only on the untagged `*_done.json` metadata. A tagged rescore
(`_stepcount_`, `_eldernet_`, `_fullercv_`) that repeats a key already present in the untagged file
doubles ref_steps, mass_in, mass_all and bout_s for that unit. The participant still contributes
one row and the percentage error still looks ordinary, so nothing downstream complains.
Key: (cohort, id, session, unit, system, model).

CHECK 2 -- held-out discipline, from the training side.
`_cv_heldout()` decides which fold scored a participant by reading the fold's SCORED CSV and asking
whether the participant appears in it. That is circular if the question is whether the checkpoint
trained on them: the scored CSV is an output of the same step. orient_cv.py writes `config.txt` at
TRAINING time with `test_subjects` and `n_train_subjects`, which is an independent record. This
compares the two, per arm and fold:

  (a) the scored CSV's TVS subjects == config.txt's TVS test_subjects          (no drift)
  (b) across folds within an arm, TVS test sets are disjoint and cover         (a real partition)
  (c) n_train_subjects + |test_subjects| is constant across folds              (no silent change)

Note on (c): the fold SIZES legitimately differ -- 194 subjects over 5 folds cannot be equal, and
the split is stratified by cohort on top of that. What must not differ is the TOTAL, because that
is the training pool. Testing the (train, test) pair instead of the sum flags every honest run.

(a) failing means a participant may be scored by a model that trained on them -- the assumption the
paper's central contrast rests on. (c) failing means folds were rebuilt without the scores being
regenerated, which is exactly what the recipe-blind cache key in orient_cv.py permits.

Usage:
    python -I tests/check_tvs_integrity.py            # from the repo root on JHPCE
Exit status is 1 if any check fails.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PER_PART = ROOT / "analysis/cache/tvs_eval/per_participant"
ARMS = [
    ("orient_fl", ROOT / "runs/orient_fl", ROOT / "analysis/cache/orient_fl"),
    ("fuller", ROOT / "runs/orient_fuller", ROOT / "analysis/cache/orient_fuller"),
]
KEY = ["cohort", "id", "session", "unit", "system", "model"]


def check_duplicate_units() -> bool:
    files = sorted(PER_PART.glob("*_units.csv.gz"))
    if not files:
        print(f"CHECK 1  SKIP  no *_units.csv.gz under {PER_PART}")
        return True

    frames = []
    empty = []
    for f in files:
        try:
            d = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            # a truly zero-byte file: no header at all, so read_csv raises before returning a frame
            empty.append(f.name)
            continue
        if d.empty:
            # MS_2024 and PFF_4059 have no wrist IMU, so their unit files are legitimately empty
            # and carry no key columns. An empty file cannot duplicate a row.
            empty.append(f.name)
            continue
        missing = [k for k in KEY if k not in d.columns]
        if missing:
            print(f"CHECK 1  FAIL  {f.name} is non-empty but lacks {missing}")
            return False
        d = d[KEY].copy()
        # which file a row came from, so a duplicate can be attributed to its rescore
        d["_src"] = "untagged" if f.name.count("_") == 2 else f.name
        frames.append(d)

    if empty:
        print(f"CHECK 1  {len(empty)} empty unit files skipped (no wrist IMU): "
              f"{', '.join(sorted(empty)[:6])}{' ...' if len(empty) > 6 else ''}")
    if not frames:
        print("CHECK 1  FAIL  every unit file was empty")
        return False
    all_rows = pd.concat(frames, ignore_index=True)
    dup_mask = all_rows.duplicated(subset=KEY, keep=False)
    n_dup = int(dup_mask.sum())
    print(f"CHECK 1  {len(files)} unit files, {len(all_rows):,} rows, "
          f"{all_rows.drop_duplicates(KEY).shape[0]:,} distinct keys")
    if n_dup == 0:
        print("CHECK 1  PASS  no repeated (cohort,id,session,unit,system,model)")
        return True

    d = all_rows[dup_mask]
    print(f"CHECK 1  FAIL  {n_dup:,} rows share a key with another row")
    pairs = Counter(tuple(sorted(set(g["_src"]))) for _, g in d.groupby(KEY, sort=False))
    for srcs, n in pairs.most_common(10):
        print(f"           {n:>6} keys appear in {srcs}")
    for _, g in list(d.groupby(KEY, sort=False))[:3]:
        print(f"           example: {dict(zip(KEY, g.iloc[0][KEY]))} in {list(g['_src'])}")
    return False


def read_config(fold_dir: Path) -> dict:
    cfg = {}
    p = fold_dir / "config.txt"
    if not p.exists():
        return cfg
    for line in p.read_text().splitlines():
        if ": " in line:
            k, v = line.split(": ", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def check_heldout() -> bool:
    ok = True
    for prefix, runs, scores in ARMS:
        cvdir = runs / "cv"
        if not cvdir.is_dir():
            print(f"CHECK 2  SKIP  {cvdir} absent")
            continue
        for arm_dir in sorted(p for p in cvdir.glob("*") if p.is_dir()):
            arm = arm_dir.name
            seen: dict[str, str] = {}
            sizes: set[int] = set()
            fold_sizes: list[tuple[str, int, int]] = []
            for fold_dir in sorted(p for p in arm_dir.glob("fold*") if (p / "model.pt").exists()):
                cfg = read_config(fold_dir)
                if "test_subjects" not in cfg:
                    print(f"CHECK 2  FAIL  {prefix}/{arm}/{fold_dir.name}: no test_subjects in config.txt")
                    ok = False
                    continue
                test = {s for s in cfg["test_subjects"].split(",") if s.startswith("tvs_")}
                if "n_train_subjects" in cfg:
                    n_tr = int(cfg["n_train_subjects"])
                    n_te = len(cfg["test_subjects"].split(","))
                    sizes.add(n_tr + n_te)
                    fold_sizes.append((fold_dir.name, n_tr, n_te))

                csv = scores / f"cv_{arm}_{fold_dir.name}.csv"
                if not csv.exists():
                    print(f"CHECK 2  FAIL  {prefix}/{arm}/{fold_dir.name}: scored CSV {csv.name} absent "
                          f"-- this fold trained but cannot be matched to its scores")
                    ok = False
                    continue
                d = pd.read_csv(csv)
                scored = set(d[d.cohort.isin(["tvs", "tvs_fl"])].subject.astype(str))

                # (a) the scored output must name exactly the subjects training held out
                only_cfg, only_csv = test - scored, scored - test
                if only_cfg or only_csv:
                    ok = False
                    print(f"CHECK 2  FAIL  {prefix}/{arm}/{fold_dir.name}: scored CSV disagrees with "
                          f"config.txt test_subjects")
                    if only_cfg:
                        print(f"           held out at training but NOT scored here: {sorted(only_cfg)[:8]}")
                    if only_csv:
                        print(f"           SCORED here but not held out at training: {sorted(only_csv)[:8]}"
                              f"  <-- scored by a model that trained on them")

                # (b) a participant may be held out by exactly one fold of this arm
                for s in test:
                    if s in seen:
                        ok = False
                        print(f"CHECK 2  FAIL  {prefix}/{arm}: {s} held out by both {seen[s]} "
                              f"and {fold_dir.name}")
                    else:
                        seen[s] = fold_dir.name

            # (c) the pool must not change between folds
            if len(sizes) > 1:
                ok = False
                print(f"CHECK 2  FAIL  {prefix}/{arm}: the subject pool differs across folds: "
                      f"{sorted(sizes)} -- folds were rebuilt without regenerating scores")
                for name, n_tr, n_te in fold_sizes:
                    print(f"           {name}: {n_tr} train + {n_te} test = {n_tr + n_te}")
            if seen:
                pool = sorted(sizes)[0] if len(sizes) == 1 else sorted(sizes)
                print(f"CHECK 2  {prefix}/{arm}: {len(seen)} TVS participants over "
                      f"{len(set(seen.values()))} folds, constant pool {pool}, "
                      f"test sizes {[n_te for _, _, n_te in fold_sizes]}")
    return ok


def main() -> int:
    print(f"repo: {ROOT}\n")
    a = check_duplicate_units()
    print()
    b = check_heldout()
    print()
    print("RESULT:", "PASS" if (a and b) else "FAIL")
    return 0 if (a and b) else 1


if __name__ == "__main__":
    sys.exit(main())
