#!/usr/bin/env python3
"""Turn Clemson pose files into heel-strike events, and (optionally) choose the one free
parameter honestly.

The event detector (har_realworld_annotation/python/detect_events.py) was tuned for the
RealWorld videos: 1920x1080, whole body, camera well back. The Clemson videos are 480x640
portrait showing feet and lower legs only, and in a pilot that framing made the detector
SPLIT single steps -- 42 heel strikes where the published annotation has 36, with the extra
events arriving as sub-0.35 s intervals that also broke left/right alternation. The RealWorld
videos failed the other way, undercounting by 2-13%.

`--min-step` suppresses exactly that failure, so it needs a value. Picking it to match the
published counts and then reporting agreement with those same counts would be circular, so:

  --tune P001,...,P0NN   fit min-step on these participants only, and report the chosen value
  (everyone else is left out of the fit and is the held-out set for clemson_video_sync.py)

Default split: the first 10 participants tune, the remaining 20 are held out. Use --tune-all
only to see the ceiling, and say so if you report it.

Usage:
  # sweep on the tuning participants, write the chosen value
  python scripts/clemson_video_events.py --sweep --activities Regular
  # then run every video with it
  python scripts/clemson_video_events.py --min-step 0.35
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ACTS = ["Regular", "SemiRegular", "Irregular"]
FS_SENSOR = 15.0
DEFAULT_TUNE = [f"P{i:03d}" for i in range(1, 11)]


def published_count(clemson_root: Path, pid: str, act: str) -> int | None:
    f = clemson_root / pid / act / "steps.txt"
    if not f.exists():
        return None
    return sum(1 for ln in f.read_text().splitlines() if ln.split())


def run_detect(har_repo: Path, pose: Path, out_prefix: Path, min_step: float,
               extra: list[str] | None = None, camera_motion: Path | None = None) -> int | None:
    """Run detect_events.py; return the heel-strike count, or None on failure."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-I", str(har_repo / "python" / "detect_events.py"), str(pose),
           "-o", str(out_prefix), "--min-step", f"{min_step}"] + (extra or [])
    if camera_motion is not None:
        if not camera_motion.exists():
            print(f"  SKIP {pose.name}: no camera motion at {camera_motion}", file=sys.stderr)
            return None
        cmd += ["--camera-motion", str(camera_motion)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  FAILED {pose.name}: {r.stderr.strip().splitlines()[-1:] or r.stdout}",
              file=sys.stderr)
        return None
    ev = Path(f"{out_prefix}_events.csv")
    if not ev.exists():
        return None
    with ev.open() as fh:
        return sum(1 for r_ in csv.DictReader(fh) if r_.get("event") == "HS")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose", default="analysis/cache/clemson_video/pose")
    ap.add_argument("--out", default="analysis/cache/clemson_video/events")
    ap.add_argument("--clemson", default="data/clemson")
    ap.add_argument("--har-repo", default="/dcs05/ciprian/smart/har_realworld_annotation")
    ap.add_argument("--activities", default=",".join(ACTS))
    ap.add_argument("--min-step", type=float, default=0.35)
    ap.add_argument("--sweep", action="store_true", help="sweep min-step on the tuning set")
    ap.add_argument("--sweep-values", default="0.20,0.25,0.30,0.32,0.35,0.38,0.40,0.45")
    ap.add_argument("--tune", default=",".join(DEFAULT_TUNE))
    ap.add_argument("--tune-all", action="store_true",
                    help="fit on every participant (reports a ceiling, not a held-out result)")
    ap.add_argument("--extra", default="", help="extra flags passed through to detect_events")
    ap.add_argument("--arm", default="lr",
                    help="name for this configuration; outputs go to <out>/<arm>/ so several "
                         "detectors can be compared on the same pose files")
    ap.add_argument("--camera-motion-root", default=None,
                    help="dir of camera_motion.py npz laid out as <root>/<pid>/<activity>.npz; "
                         "required by --extra '--detector groundvel'")
    args = ap.parse_args()

    har = Path(args.har_repo)
    pose_root, clem = Path(args.pose), Path(args.clemson)
    out_root = Path(args.out) / args.arm
    cm_root = Path(args.camera_motion_root) if args.camera_motion_root else None
    acts = [a for a in args.activities.split(",") if a]
    extra = args.extra.split() if args.extra else []
    tune = set(DEFAULT_TUNE if args.tune_all else args.tune.split(","))

    def cm_for(pid: str, act: str) -> Path | None:
        return (cm_root / pid / f"{act}.npz") if cm_root else None

    jobs = []
    for pdir in sorted(p for p in pose_root.iterdir() if p.is_dir()) if pose_root.is_dir() else []:
        for act in acts:
            p = pdir / f"{act}.npz"
            if p.exists():
                jobs.append((pdir.name, act, p))
    if not jobs:
        print(f"no pose files under {pose_root}", file=sys.stderr)
        return 1
    print(f"{len(jobs)} pose files, activities {acts}")

    if args.sweep:
        sel = jobs if args.tune_all else [j for j in jobs if j[0] in tune]
        if not sel:
            print("no tuning participants among the pose files", file=sys.stderr)
            return 1
        print(f"sweeping on {len(sel)} videos from "
              f"{'ALL participants (ceiling)' if args.tune_all else f'{len(tune)} tuning participants'}")
        results = {}
        tmpd = tempfile.mkdtemp(prefix="clemson_sweep_")
        for v in [float(x) for x in args.sweep_values.split(",")]:
            errs = []
            for pid, act, p in sel:
                truth = published_count(clem, pid, act)
                n = run_detect(har, p, Path(tmpd) / f"sweep_{pid}_{act}", v, extra,
                               cm_for(pid, act))
                if truth and n is not None:
                    errs.append(100.0 * (n - truth) / truth)
            if errs:
                e = np.array(errs)
                results[v] = dict(n=len(e), mpe=float(np.mean(e)), medpe=float(np.median(e)),
                                  mape=float(np.mean(np.abs(e))))
                print(f"  min-step {v:.2f}: n={len(e):3d}  MPE {e.mean():+7.2f}%  "
                      f"median {np.median(e):+7.2f}%  MAPE {np.mean(np.abs(e)):6.2f}%")
        if not results:
            return 1
        best = min(results, key=lambda v: results[v]["mape"])
        print(f"\nchosen by lowest MAPE on the tuning set: --min-step {best}")
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "min_step.json").write_text(json.dumps(
            dict(arm=args.arm, min_step=best,
                 tuned_on=sorted(tune) if not args.tune_all else "all",
                 activities=acts, sweep=results), indent=2))
        print(f"written -> {out_root / 'min_step.json'}")
        return 0

    rows = []
    for pid, act, p in jobs:
        n = run_detect(har, p, out_root / pid / act, args.min_step, extra,
                       cm_for(pid, act))
        truth = published_count(clem, pid, act)
        err = (100.0 * (n - truth) / truth) if (n is not None and truth) else None
        rows.append(dict(arm=args.arm, participant=pid, activity=act,
                         n_video=n, n_published=truth,
                         count_err_pct=(round(err, 2) if err is not None else None),
                         held_out=pid not in tune))
        print(f"  {pid} {act:12s} video {str(n):>6s} vs published {str(truth):>6s}"
              + (f"  ({err:+6.1f}%)" if err is not None else ""))

    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "counts.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} rows -> {out_root / 'counts.csv'}")

    for scope, sel in (("held out", [r for r in rows if r["held_out"]]),
                       ("tuning", [r for r in rows if not r["held_out"]])):
        for act in acts:
            e = np.array([r["count_err_pct"] for r in sel
                          if r["activity"] == act and r["count_err_pct"] is not None])
            if len(e):
                print(f"  {scope:9s} {act:12s} n={len(e):3d}  MPE {e.mean():+7.2f}%  "
                      f"median {np.median(e):+7.2f}%  MAPE {np.mean(np.abs(e)):6.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
