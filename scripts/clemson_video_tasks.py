#!/usr/bin/env python3
"""Build the SLURM task list for Clemson video pose estimation, and record what the videos are.

The Clemson release ships, per participant x activity:
  <PID>/<Activity>/Conv_NNNN.mp4   the video (640x480 portrait, 29.97 fps, feet and lower legs only)
  <PID>/<Activity>/video.txt       "<offset>\n<video filename>"  -- the published video/sensor sync

Writes:
  analysis/cache/clemson_video/tasks.txt      "<pid> <activity> <abs video path>" per line
  analysis/cache/clemson_video/videos.csv     one row per video: probe info + the sync offset

Usage:
  python scripts/clemson_video_tasks.py [--root data/clemson_videos] [--no-probe]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ACTS = ["Regular", "SemiRegular", "Irregular"]


def probe(path: Path) -> dict:
    """Probe with the PIPELINE's own prober, so this record says what extract_pose.py will
    actually use: upright (post-rotation) size, the frame rate it settled on, and whether it
    had to fall back to passthrough decoding because the container's rate is unusable."""
    try:
        from common import probe as _probe  # har_realworld_annotation/python
    except ImportError:
        print("  cannot import the pipeline's probe; set --har-repo", file=sys.stderr)
        return {}
    import warnings
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            info = _probe(path)
        return dict(
            width=info.width, height=info.height, fps=round(info.fps, 4),
            duration_s=round(info.duration, 3), n_frames=info.n_frames,
            rotation=getattr(info, "rotation", 0),
            passthrough=bool(info.passthrough),
            probe_warning="; ".join(str(x.message)[:120] for x in caught) or None,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  probe failed on {path.name}: {exc}", file=sys.stderr)
        return {}


def read_video_txt(d: Path) -> tuple[int | None, str | None]:
    """Parse '<offset>\\n<filename>'. The offset's unit is NOT documented by the release;
    resolve_sync.py determines it empirically. Returns (offset, filename)."""
    f = d / "video.txt"
    if not f.exists():
        return None, None
    parts = [ln.strip() for ln in f.read_text().splitlines() if ln.strip()]
    if not parts:
        return None, None
    try:
        off = int(parts[0])
    except ValueError:
        return None, parts[-1] if len(parts) > 1 else None
    return off, (parts[1] if len(parts) > 1 else None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/clemson_videos",
                    help="directory holding P001/.../Conv_*.mp4 (default: %(default)s)")
    ap.add_argument("--out", default="analysis/cache/clemson_video")
    ap.add_argument("--no-probe", action="store_true", help="skip probing (task list only)")
    ap.add_argument("--har-repo", default="/dcs05/ciprian/smart/har_realworld_annotation",
                    help="sibling project supplying python/common.py (default: %(default)s)")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.har_repo) / "python"))

    root = Path(args.root)
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tasks, rows, missing = [], [], []
    for pdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("P")):
        for act in ACTS:
            adir = pdir / act
            if not adir.is_dir():
                missing.append(f"{pdir.name}/{act}: no directory")
                continue
            vids = sorted(adir.glob("*.mp4"))
            if len(vids) != 1:
                missing.append(f"{pdir.name}/{act}: {len(vids)} mp4 files")
                continue
            vid = vids[0]
            off, named = read_video_txt(adir)
            row = dict(participant=pdir.name, activity=act, video=vid.name,
                       sync_offset=off, video_txt_name=named,
                       name_matches=(named == vid.name) if named else None,
                       size_mb=round(vid.stat().st_size / 1e6, 1))
            if not args.no_probe:
                row.update(probe(vid))
            rows.append(row)
            tasks.append(f"{pdir.name} {act} {vid.resolve()}")

    (out / "tasks.txt").write_text("\n".join(tasks) + "\n")
    if rows:
        cols = list(rows[0].keys())
        with (out / "videos.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    print(f"{len(tasks)} tasks -> {out / 'tasks.txt'}")
    print(f"{len(rows)} videos -> {out / 'videos.csv'}")
    if rows and not args.no_probe:
        import collections
        shapes = collections.Counter((r.get("width"), r.get("height"), r.get("rotation"))
                                     for r in rows)
        for (w_, h_, rot_), n in shapes.most_common():
            print(f"  {n:3d} videos decode to {w_}x{h_} (container rotation {rot_} deg)")
        fpss = sorted(r["fps"] for r in rows if r.get("fps"))
        npass = sum(1 for r in rows if r.get("passthrough"))
        print(f"  frame rate: min {fpss[0]:.3f}  median {fpss[len(fpss) // 2]:.3f}  "
              f"max {fpss[-1]:.3f}  ({len(set(round(f, 2) for f in fpss))} distinct)")
        print(f"  container rate unusable -> packets/duration + passthrough: {npass}/{len(rows)}")
        dur = [r["duration_s"] for r in rows if r.get("duration_s")]
        if dur:
            print(f"  duration: min {min(dur):.0f}s  median {sorted(dur)[len(dur) // 2]:.0f}s  "
                  f"max {max(dur):.0f}s  total {sum(dur) / 3600:.1f} h")
        bad = [r for r in rows if r["name_matches"] is False]
        print(f"  video.txt names the file it sits beside: {len(rows) - len(bad)}/{len(rows)}")
        for r in bad:
            print(f"    MISMATCH {r['participant']}/{r['activity']}: "
                  f"video.txt says {r['video_txt_name']!r}, file is {r['video']!r}")
    for m in missing:
        print(f"  MISSING {m}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
