#!/usr/bin/env python3
"""Resolve the unit of the Clemson release's published video/sensor sync offset, and score the
video-derived heel strikes against the published step annotation.

Each released video directory holds `video.txt` = "<offset>\\n<video file>". The release does not
say what the offset counts. The two plausible readings differ by about 2x:

  sensor samples at 15 Hz   ->  t_video = t_sensor + offset/15
  video frames at 29.97 fps ->  t_video = t_sensor + offset/29.97

(and the same two with the opposite sign). This script does not trust any of them: it recovers the
lag empirically by cross-correlating the published step train with the video heel-strike train, then
reports which candidate the recovered lag matches. Agreeing across many participants is the evidence;
one participant proves nothing, because a steady walk is nearly periodic and lags one stride apart
are hard to separate (the failure that put S3 running 11 s out in the RealWorld project).

Published steps are indices into the 15 Hz synced release (data/clemson/<PID>/<ACT>/steps.txt);
video heel strikes come from detect_events.py (<...>_events.csv, column `t` in seconds).

Usage:
  python scripts/clemson_video_sync.py --events analysis/cache/clemson_video/events \\
      --clemson data/clemson --videos analysis/cache/clemson_video/videos.csv \\
      -o analysis/cache/clemson_video/sync.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

FS_SENSOR = 15.0
MATCH_TOL_S = 0.20  # a video HS counts as matched to a published step within this
ACTS = ["Regular", "SemiRegular", "Irregular"]


def step_train(times: np.ndarray, t_end: float, rate: float = 100.0, sigma_s: float = 0.05):
    """Smoothed impulse train on a fixed grid, so cross-correlation is not all-or-nothing."""
    n = max(int(np.ceil(t_end * rate)) + 1, 2)
    x = np.zeros(n)
    idx = np.clip((times * rate).astype(int), 0, n - 1)
    np.add.at(x, idx, 1.0)
    w = max(int(sigma_s * rate), 1)
    k = np.exp(-0.5 * (np.arange(-4 * w, 4 * w + 1) / w) ** 2)
    k /= k.sum()
    return np.convolve(x, k, mode="same")


def best_lag(a: np.ndarray, b: np.ndarray, rate: float, max_lag_s: float):
    """Lag (seconds) to add to b's times to align it to a, by normalised cross-correlation."""
    n = max(len(a), len(b))
    a = np.pad(a - a.mean(), (0, n - len(a)))
    b = np.pad(b - b.mean(), (0, n - len(b)))
    m = int(max_lag_s * rate)
    lags = np.arange(-m, m + 1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return np.nan, np.nan
    cc = np.array([np.dot(a, np.roll(b, L)) for L in lags]) / denom
    i = int(np.argmax(cc))
    return lags[i] / rate, float(cc[i])


def read_steps(p: Path):
    """Published step indices (15 Hz) and labels. Returns (times_s, labels)."""
    idx, lab = [], []
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            idx.append(int(parts[0]))
            lab.append(parts[1])
    o = np.argsort(idx)
    return np.array(idx, float)[o] / FS_SENSOR, [lab[i] for i in o]


def read_events(p: Path):
    """Video heel strikes. Returns (times_s, feet)."""
    t, foot = [], []
    with p.open() as fh:
        for r in csv.DictReader(fh):
            if r.get("event") == "HS":
                t.append(float(r["t"]))
                foot.append(r.get("foot"))
    o = np.argsort(t)
    return np.array(t)[o], [foot[i] for i in o]


def match(a: np.ndarray, b: np.ndarray, tol: float):
    """Greedy nearest-neighbour one-to-one matching; returns (n_matched, median signed error)."""
    if len(a) == 0 or len(b) == 0:
        return 0, np.nan
    used = np.zeros(len(b), bool)
    errs = []
    for ta in a:
        d = np.abs(b - ta)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            errs.append(b[j] - ta)
    return len(errs), (float(np.median(errs)) if errs else np.nan)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True, help="dir of <PID>/<ACT>_events.csv")
    ap.add_argument("--clemson", default="data/clemson", help="synced release root")
    ap.add_argument("--videos", default="analysis/cache/clemson_video/videos.csv")
    ap.add_argument("-o", "--out", default="analysis/cache/clemson_video/sync.csv")
    ap.add_argument("--max-lag", type=float, default=120.0, help="search +/- this many seconds")
    args = ap.parse_args()

    meta = {}
    vp = Path(args.videos)
    if vp.exists():
        with vp.open() as fh:
            for r in csv.DictReader(fh):
                meta[(r["participant"], r["activity"])] = r

    rows = []
    for pdir in sorted(Path(args.events).iterdir()):
        if not pdir.is_dir():
            continue
        for act in ACTS:
            ev = pdir / f"{act}_events.csv"
            st = Path(args.clemson) / pdir.name / act / "steps.txt"
            if not (ev.exists() and st.exists()):
                continue
            t_vid, _ = read_events(ev)
            t_sen, labels = read_steps(st)
            if len(t_vid) < 20 or len(t_sen) < 20:
                continue
            t_end = max(t_vid.max(), t_sen.max()) + 5.0
            lag, cc = best_lag(step_train(t_sen, t_end), step_train(t_vid, t_end), 100.0, args.max_lag)
            # lag = seconds to ADD to the video times to land on the sensor clock
            n_match, med_err = match(t_sen, t_vid + lag, MATCH_TOL_S)
            m = meta.get((pdir.name, act), {})
            off = m.get("sync_offset")
            off = int(off) if off not in (None, "", "None") else None
            fps = float(m.get("fps") or 29.97)
            rows.append(dict(
                participant=pdir.name, activity=act,
                n_published=len(t_sen), n_video=len(t_vid),
                count_err_pct=round(100.0 * (len(t_vid) - len(t_sen)) / len(t_sen), 2),
                lag_s=round(lag, 3), xcorr=round(cc, 3),
                published_offset=off,
                lag_if_15hz=(round(off / FS_SENSOR, 3) if off is not None else None),
                lag_if_fps=(round(off / fps, 3) if off is not None else None),
                n_matched=n_match,
                matched_pct=round(100.0 * n_match / len(t_sen), 1),
                median_timing_err_s=(round(med_err, 3) if med_err == med_err else None),
                n_shift=sum(1 for x in labels if "shift" in x or "edge" in x),
            ))
            print(f"  {pdir.name} {act:12s} video {len(t_vid):5d} vs published {len(t_sen):5d} "
                  f"({rows[-1]['count_err_pct']:+6.1f}%)  lag {lag:+7.2f}s (r={cc:.2f})  "
                  f"matched {rows[-1]['matched_pct']:5.1f}%")

    if not rows:
        print("no (events, steps) pairs found", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} rows -> {out}")

    # Which candidate explains the recovered lags?
    for name, key in (("offset/15 Hz", "lag_if_15hz"), ("offset/fps", "lag_if_fps")):
        for sign in (+1, -1):
            d = [r["lag_s"] - sign * r[key] for r in rows if r.get(key) is not None]
            if d:
                d = np.array(d)
                print(f"  lag - {sign:+d}*({name}): median {np.median(d):+7.2f} s  "
                      f"IQR {np.percentile(d, 75) - np.percentile(d, 25):6.2f} s  "
                      f"|.|<0.5 s in {np.mean(np.abs(d) < 0.5) * 100:5.1f}% of videos")
    print("\nThe reading whose residual is near zero with a small IQR across many videos is the\n"
          "correct one. A small IQR matters more than a small median: a constant residual is a\n"
          "convention we can absorb, a scattered one means the offset is not what we think.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
