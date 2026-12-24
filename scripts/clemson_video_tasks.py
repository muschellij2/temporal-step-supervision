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
    """ffprobe a video; return {} if ffprobe is unavailable or fails."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,codec_name",
        "-show_entries", "format=duration", "-of", "json", str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True).stdout
    except Exception as exc:  # noqa: BLE001
        print(f"  ffprobe failed on {path.name}: {exc}", file=sys.stderr)
        return {}
    d = json.loads(out)
    st = (d.get("streams") or [{}])[0]
    num, _, den = (st.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else 0.0
    return dict(
        width=st.get("width"), height=st.get("height"), codec=st.get("codec_name"),
        fps=round(fps, 4), nb_frames=st.get("nb_frames"),
        duration_s=round(float(d.get("format", {}).get("duration", 0.0)), 3),
    )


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
    ap.add_argument("--no-probe", action="store_true", help="skip ffprobe (task list only)")
    args = ap.parse_args()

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
        shapes = collections.Counter((r.get("width"), r.get("height"), r.get("fps")) for r in rows)
        for (w_, h_, f_), n in shapes.most_common():
            print(f"  {n:3d} videos at {w_}x{h_} @ {f_} fps")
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
