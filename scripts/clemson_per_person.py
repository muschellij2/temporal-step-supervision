#!/usr/bin/env python3
"""Per-participant Clemson step-count error, averaged over people rather than steps.

The pooled tables in the events output weight every step equally, so one long video can
carry the mean and the spread across people is invisible. This re-aggregates the same
counts per PARTICIPANT -- pool a person's videos into a single count, take that person's
percent error, then average those numbers -- and reports mean, SD, SE and a normal 95% CI.

Reads the arm outputs written by clemson_video_events.py and clemson_groundvel_tune.py:

    <events>/lr/counts.csv            participant,activity,n_video,n_published,...,held_out
    <events>/groundvel/groundvel_grid.csv   same, one row per (video, cutoff, prom, min_step)
    <events>/groundvel/groundvel_choice.json   the chosen grid point

Usage:
    python -I scripts/clemson_per_person.py \
        --events analysis/cache/clemson_video/events
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path

WALK = ("Regular", "SemiRegular")
CONDITIONS = ("Regular", "SemiRegular", "Irregular")


def read_lr(path: Path) -> list[dict]:
    out = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            out.append(
                dict(
                    detector="lr",
                    participant=r["participant"],
                    activity=r["activity"],
                    n_video=int(r["n_video"]),
                    n_published=int(r["n_published"]),
                    held_out=r["held_out"] == "True",
                )
            )
    return out


def read_groundvel(grid: Path, choice: Path) -> list[dict]:
    """Keep only the rows at the grid point that was actually chosen on the tuning set."""
    pick = json.loads(choice.read_text())
    cut, prom, ms = float(pick["cutoff"]), float(pick["prom"]), float(pick["min_step"])
    out = []
    with grid.open() as fh:
        for r in csv.DictReader(fh):
            if (
                float(r["cutoff"]) == cut
                and float(r["prom"]) == prom
                and float(r["min_step"]) == ms
            ):
                out.append(
                    dict(
                        detector="groundvel",
                        participant=r["participant"],
                        activity=r["activity"],
                        n_video=int(r["n_video"]),
                        n_published=int(r["n_published"]),
                        held_out=r["held_out"] == "True",
                    )
                )
    return out


def pct_err(n_video: int, n_published: int) -> float:
    return (n_video - n_published) / n_published * 100.0


def pooled_by_person(rows: list[dict], activities) -> dict[str, float]:
    """One percent error per person, counts summed across the given activities first."""
    acc: dict[str, list[int]] = {}
    for r in rows:
        if r["activity"] in activities:
            a = acc.setdefault(r["participant"], [0, 0])
            a[0] += r["n_video"]
            a[1] += r["n_published"]
    return {p: pct_err(v, pub) for p, (v, pub) in acc.items() if pub > 0}


def summarise(errs: list[float]) -> dict:
    n = len(errs)
    mean = stats.mean(errs)
    sd = stats.stdev(errs) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    absolute = [abs(e) for e in errs]
    return dict(
        n=n,
        mean=mean,
        sd=sd,
        se=se,
        lo=mean - 1.96 * se,
        hi=mean + 1.96 * se,
        median=stats.median(errs),
        mean_abs=stats.mean(absolute),
        sd_abs=stats.stdev(absolute) if n > 1 else float("nan"),
    )


def strata(rows: list[dict]) -> list[tuple[str, list[float]]]:
    out = []
    for act in CONDITIONS:
        errs = [pct_err(r["n_video"], r["n_published"]) for r in rows if r["activity"] == act]
        out.append((act, errs))
        if act == "SemiRegular":
            out.append(("Walking (pooled/person)", list(pooled_by_person(rows, WALK).values())))
    out.append(("All 3 (pooled/person)", list(pooled_by_person(rows, CONDITIONS).values())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--events",
        type=Path,
        default=Path("analysis/cache/clemson_video/events"),
        help="directory holding the per-arm outputs",
    )
    ap.add_argument(
        "--set",
        choices=("held_out", "tuning", "all"),
        default="held_out",
        help="which participants to summarise (default: the held-out 20)",
    )
    ap.add_argument("--out", type=Path, help="optional CSV of the summary rows")
    ap.add_argument("--per-person-out", type=Path, help="optional CSV of every person's error")
    args = ap.parse_args()

    rows = read_lr(args.events / "lr" / "counts.csv")
    gv_grid = args.events / "groundvel" / "groundvel_grid.csv"
    gv_choice = args.events / "groundvel" / "groundvel_choice.json"
    if gv_grid.exists() and gv_choice.exists():
        rows += read_groundvel(gv_grid, gv_choice)

    if args.set == "held_out":
        rows = [r for r in rows if r["held_out"]]
    elif args.set == "tuning":
        rows = [r for r in rows if not r["held_out"]]

    summary_rows = []
    per_person_rows = []

    for det in ("lr", "groundvel"):
        sub = [r for r in rows if r["detector"] == det]
        if not sub:
            continue
        print(f"\n--- {det} ({args.set}) ---")
        head = f"{'stratum':<24}{'n':>4}{'mean':>9}{'SD':>8}{'SE':>7}{'95% CI':>19}{'mean|e|':>9}{'SD':>8}"
        print(head)
        for name, errs in strata(sub):
            if not errs:
                continue
            s = summarise(errs)
            ci = f"[{s['lo']:6.2f},{s['hi']:6.2f}]"
            print(
                f"{name:<24}{s['n']:>4}{s['mean']:>9.2f}{s['sd']:>8.2f}{s['se']:>7.2f}"
                f"{ci:>19}{s['mean_abs']:>9.2f}{s['sd_abs']:>8.2f}"
            )
            summary_rows.append(dict(detector=det, stratum=name, set=args.set, **s))

        for participant, err in sorted(pooled_by_person(sub, WALK).items()):
            per_person_rows.append(
                dict(detector=det, set=args.set, participant=participant, stratum="Walking", err_pct=round(err, 4))
            )

    if args.out and summary_rows:
        with args.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0]))
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\nwrote {args.out}")

    if args.per_person_out and per_person_rows:
        with args.per_person_out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_person_rows[0]))
            w.writeheader()
            w.writerows(per_person_rows)
        print(f"wrote {args.per_person_out}")


if __name__ == "__main__":
    main()
