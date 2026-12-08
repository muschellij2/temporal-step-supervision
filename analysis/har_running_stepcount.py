"""Run OxWearables stepcount (SSL and RF) on the HAR bouts from scripts/prepare_har_running.py.

Must run in the stepcount environment (python 3.9, stepcount 3.x):
  ~/miniconda3/envs/stepcount/bin/python analysis/har_running_stepcount.py [--types ssl rf] [--force]   (skips bouts already scored)

Mirrors the stepcount CLI: SSL input is resampled to 30 Hz; RF runs at the native rate with
model.sample_rate/window_len reset (as stepcount.main does). Window steps come from
model.predict_from_frame, so the walk detector + peak counting + steptol zeroing all apply.

Output: analysis/cache/har_running_windows_stepcount.csv
  dataset, subject, activity, group, file, method, win_start_s, win_sec, steps, walk
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import stepcount
from stepcount.stepcount import load_model

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "har_running"
CACHE = ROOT / "analysis" / "cache"
MODEL_FILES = {"ssl": "ssl-20230208.joblib.lzma", "rf": "20230713.joblib.lzma"}


def to_frame(df, fs_out=None):
    """timestamp (s) x y z -> DatetimeIndex frame, optionally linearly resampled to fs_out."""
    t, xyz = df.timestamp.to_numpy(float), df[["x", "y", "z"]].to_numpy(float)
    if fs_out is not None:
        grid = np.arange(t[0], t[-1], 1.0 / fs_out)
        xyz = np.column_stack([np.interp(grid, t, xyz[:, k]) for k in range(3)])
        t = grid
    idx = pd.Timestamp("2000-01-01") + pd.to_timedelta(t, unit="s")
    return pd.DataFrame(xyz, columns=["x", "y", "z"], index=pd.DatetimeIndex(idx, name="time"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", nargs="+", default=["ssl", "rf"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_f = CACHE / "har_running_windows_stepcount.csv"
    man = pd.read_csv(DATA / "manifest.csv")
    done = pd.read_csv(out_f) if out_f.exists() and not a.force else pd.DataFrame(columns=["method", "file"])
    done = done[done.file.isin(man.file)]
    have = set(zip(done.method, done.file))
    pkg = pathlib.Path(stepcount.__file__).parent
    rows = done.to_dict("records")
    full_man = man
    for mt in a.types:
        man = full_man[[(f"stepcount_{mt}", fl) not in have for fl in full_man.file]]
        if man.empty:
            continue
        model = load_model(pkg / MODEL_FILES[mt], mt, check_md5=False)
        model.verbose = model.wd.verbose = False
        if mt == "ssl":
            model.wd.device = a.device
        for i, r in enumerate(man.itertuples()):
            df = pd.read_csv(DATA / r.file)
            fs = 30 if mt == "ssl" else int(r.fs)
            model.sample_rate = fs
            model.window_len = int(np.ceil(fs * model.window_sec))
            model.wd.sample_rate = fs
            data = to_frame(df, 30 if mt == "ssl" else None)
            Y, W, _ = model.predict_from_frame(data)
            t0 = data.index[0]
            for t, y, w in zip(Y.index, Y.to_numpy(), W.to_numpy()):
                rows.append(dict(dataset=r.dataset, subject=r.subject, activity=r.activity, group=r.group,
                                 file=r.file, method=f"stepcount_{mt}", win_start_s=(t - t0).total_seconds(),
                                 win_sec=model.window_sec, steps=y, walk=w))
            if i % 25 == 0:
                print(mt, i, len(man), r.file, np.nansum(Y.to_numpy()), flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_f, index=False)
    print(f"-> {out_f}")


if __name__ == "__main__":
    sys.exit(main())
