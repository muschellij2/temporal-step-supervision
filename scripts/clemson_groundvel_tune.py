#!/usr/bin/env python3
"""Tune and score the ground-referenced foot-speed detector on the Clemson videos.

Why this exists rather than looping clemson_video_events.py: that harness re-invokes
detect_events.py once per parameter value, which re-loads a 5 MB pose file and a camera
file every time. Here each video is loaded ONCE and the whole (cutoff, prominence,
min-step) grid is evaluated on it, which turns an overnight sweep into a few minutes and
makes a grid wide enough to be honest affordable.

Discipline is the same as clemson_video_events.py: the grid point is chosen on the first
ten participants ONLY, and the remaining twenty are never used for the choice. --tune-all
exists only to measure a ceiling and labels itself as such.

Outputs <out>/groundvel_grid.csv (every video x every grid point) and
<out>/groundvel_choice.json (the chosen point and the held-out result at it).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ACTS = ["Regular", "SemiRegular", "Irregular"]
DEFAULT_TUNE = [f"P{i:03d}" for i in range(1, 11)]
THR = 0.4


def load_signals(pose_f: Path, cam_f: Path, cutoffs, de, KP):
    """Ground-referenced speed for both feet, one entry per cutoff. Loads the video's pose
    and camera files once."""
    z = np.load(pose_f, allow_pickle=True)
    cm = np.load(cam_f, allow_pickle=True)
    k, s, frame = z["kpts"], z["score"], z["frame"]
    fps = float(z["fps"])
    A, ok_cm = cm["A"], cm["ok"]
    n = min(len(frame), len(A))
    if n < 100:
        return None
    k, s, frame, A, ok_cm = k[:n], s[:n], frame[:n], A[:n], ok_cm[:n]
    max_gap = int(round(0.4 * fps))

    hip = np.nanmean(k[:, [KP["l_hip"], KP["r_hip"]], 1], axis=1)
    hip[(s[:, KP["l_hip"]] < THR) & (s[:, KP["r_hip"]] < THR)] = np.nan
    yl = np.where(s[:, KP["l_heel"]] >= THR, k[:, KP["l_heel"], 1], np.nan)
    yr = np.where(s[:, KP["r_heel"]] >= THR, k[:, KP["r_heel"], 1], np.nan)
    with np.errstate(invalid="ignore"):
        leg = de.rolling_median(np.nanmean(np.stack([yl, yr]), 0) - hip, int(2 * fps))
    sh = de.rolling_median(de.shank_scale(k, s, THR), int(2 * fps))
    leg, _ = de.fill_leg_from_shank(leg, sh)
    leg, _ = de.interp_gaps(leg, np.isfinite(leg) & (leg > 20), max_gap)

    raw_l = de.ground_speed(k, s, "l", THR, A, ok_cm, leg, fps, max_gap)
    raw_r = de.ground_speed(k, s, "r", THR, A, ok_cm, leg, fps, max_gap)
    out = {}
    for c in cutoffs:
        out[c] = (de.lowpass_segments(raw_l, fps, c), de.lowpass_segments(raw_r, fps, c))
    return out, fps, n / fps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose", default="analysis/cache/clemson_video/pose")
    ap.add_argument("--camera", default="analysis/cache/clemson_video/camera")
    ap.add_argument("--clemson", default="data/clemson")
    ap.add_argument("--out", default="analysis/cache/clemson_video/events/groundvel")
    ap.add_argument("--har-repo", default="/dcs05/ciprian/smart/har_realworld_annotation")
    ap.add_argument("--cutoffs", default="1.5,2.0,2.5,3.0")
    ap.add_argument("--proms", default="1.5,2.0,2.5,3.0,3.5,4.0,5.0")
    ap.add_argument("--min-steps", default="0.22,0.30")
    ap.add_argument("--vel-frac", type=float, default=0.25)
    ap.add_argument("--tune", default=",".join(DEFAULT_TUNE))
    ap.add_argument("--tune-all", action="store_true",
                    help="choose on every participant (a ceiling, not a held-out result)")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.har_repo) / "python"))
    import detect_events as de
    from common import KP

    pose_root, cam_root, clem = Path(args.pose), Path(args.camera), Path(args.clemson)
    out_root = Path(args.out)
    cutoffs = [float(x) for x in args.cutoffs.split(",")]
    proms = [float(x) for x in args.proms.split(",")]
    min_steps = [float(x) for x in args.min_steps.split(",")]
    tune = set(DEFAULT_TUNE if args.tune_all else args.tune.split(","))

    rows = []
    pdirs = sorted(p for p in pose_root.iterdir() if p.is_dir()) if pose_root.is_dir() else []
    for pdir in pdirs:
        pid = pdir.name
        for act in ACTS:
            pf, cf = pdir / f"{act}.npz", cam_root / pid / f"{act}.npz"
            steps = clem / pid / act / "steps.txt"
            if not (pf.exists() and cf.exists() and steps.exists()):
                print(f"  skip {pid} {act} (missing input)", file=sys.stderr)
                continue
            truth = sum(1 for ln in steps.read_text().splitlines() if ln.split())
            got = load_signals(pf, cf, cutoffs, de, KP)
            if got is None:
                continue
            sig, fps, dur = got
            for c in cutoffs:
                vl, vr = sig[c]
                for prom in proms:
                    for ms in min_steps:
                        ev = de.detect_gait_groundvel(vl, vr, fps, prom, ms, args.vel_frac)
                        nhs = sum(1 for e in ev if e["event"] == "HS")
                        rows.append(dict(participant=pid, activity=act, cutoff=c, prom=prom,
                                         min_step=ms, n_video=nhs, n_published=truth,
                                         duration_s=round(dur, 1),
                                         err_pct=round(100.0 * (nhs - truth) / truth, 3),
                                         held_out=pid not in tune))
            print(f"  {pid} {act:12s} published={truth:5d} "
                  f"({len(cutoffs)*len(proms)*len(min_steps)} grid points)", flush=True)

    if not rows:
        print("no videos scored", file=sys.stderr)
        return 1
    out_root.mkdir(parents=True, exist_ok=True)
    import csv
    with (out_root / "groundvel_grid.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} grid rows -> {out_root / 'groundvel_grid.csv'}")

    # choose on the tuning participants only, over all three conditions, by MAPE
    def mape(sel):
        e = np.array([r["err_pct"] for r in sel])
        return float(np.mean(np.abs(e))) if len(e) else np.inf

    grid = {}
    for r in rows:
        grid.setdefault((r["cutoff"], r["prom"], r["min_step"]), []).append(r)
    scored = {g: mape([r for r in rs if not r["held_out"]]) for g, rs in grid.items()}
    best = min(scored, key=scored.get)
    print(f"\nchosen on {len(tune)} tuning participants, all three conditions: "
          f"cutoff={best[0]} prom={best[1]} min-step={best[2]}  "
          f"(tuning MAPE {scored[best]:.2f}%)")
    print("\n  top 8 grid points by tuning MAPE:")
    for g in sorted(scored, key=scored.get)[:8]:
        print(f"    cutoff {g[0]:4.1f} prom {g[1]:4.1f} min-step {g[2]:.2f} -> "
              f"tuning MAPE {scored[g]:6.2f}%")

    sel = grid[best]
    print()
    summary = {}
    for scope, ss in (("held out", [r for r in sel if r["held_out"]]),
                      ("tuning", [r for r in sel if not r["held_out"]])):
        for act in ACTS:
            e = np.array([r["err_pct"] for r in ss if r["activity"] == act])
            if len(e):
                summary[f"{scope}|{act}"] = dict(n=len(e), mpe=float(e.mean()),
                                                 median=float(np.median(e)),
                                                 mape=float(np.mean(np.abs(e))))
                print(f"  {scope:9s} {act:12s} n={len(e):3d}  MPE {e.mean():+7.2f}%  "
                      f"median {np.median(e):+7.2f}%  MAPE {np.mean(np.abs(e)):6.2f}%")

    (out_root / "groundvel_choice.json").write_text(json.dumps(
        dict(cutoff=best[0], prom=best[1], min_step=best[2], vel_frac=args.vel_frac,
             tuned_on=("all (ceiling)" if args.tune_all else sorted(tune)),
             tuning_mape=scored[best], summary=summary,
             grid=dict(cutoffs=cutoffs, proms=proms, min_steps=min_steps)), indent=2))
    print(f"\nwritten -> {out_root / 'groundvel_choice.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
