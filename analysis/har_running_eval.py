"""Step counts during running (and reference activities) on HAR datasets without step labels.

  python analysis/har_running_eval.py                 # UNet models -> per-10s-window counts
  python analysis/har_running_eval.py --summarize     # merge with stepcount output and summarize
  ~/miniconda3/envs/stepcount/bin/python analysis/har_running_stepcount.py   # stepcount SSL/RF (separate env)

No ground truth: the check is plausibility. Running cadence is ~140-190 steps/min and walking
~95-125, so a running bout scored near zero (or at walking-like cadence) is a failure, and
static bouts (sitting/standing/lying) should be near zero.

Caches (analysis/cache/, gitignored):
  har_running_windows_unet.csv       dataset, subject, activity, group, file, method, win_start_s, win_sec, steps
  har_running_windows_stepcount.csv  same + walk (written by har_running_stepcount.py)
  har_running_bouts.csv              per bout x method: total steps, steps/min, frac of 10 s windows < 5 steps
  har_running_summary.csv            per dataset x activity x method
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "har_running"
CACHE = ROOT / "analysis" / "cache"
MODELS = ["clemson", "combined", "oxwalk", "all3"]
WIN_S = 10
LOW_STEPS_PER_10S = 5          # < 30 steps/min in a 10 s window counts as "nearly zero"


def run_unet(models, force=False, device="cpu"):
    from step_counting.inference import make_counter

    f = CACHE / "har_running_windows_unet.csv"
    done = pd.read_csv(f) if f.exists() and not force else pd.DataFrame(columns=["method", "file"])
    man = pd.read_csv(DATA / "manifest.csv")
    done = done[done.file.isin(man.file)]                        # drop bouts no longer in the manifest
    have = set(zip(done.method, done.file))
    rows = [done]
    for name in models:
        todo = man[[(name, fl) not in have for fl in man.file]]
        if todo.empty:
            continue
        sc = make_counter(name, device=device)
        lw, mfs = sc.spec["label_width"], sc.fs
        for i, r in enumerate(todo.itertuples()):
            df = pd.read_csv(DATA / r.file)
            res = sc.predict(df[["x", "y", "z"]].to_numpy(), fs=r.fs)
            per = WIN_S * mfs
            nwin = int(np.ceil(len(res.prob) / per))
            p = np.pad(res.prob, (0, nwin * per - len(res.prob)))
            steps = p.reshape(nwin, per).sum(1) / lw
            # last partial window: keep only if > half full (as stepcount does), else NaN
            tail = len(res.prob) - (nwin - 1) * per
            if tail <= per / 2:
                steps[-1] = np.nan
            rows.append(pd.DataFrame(dict(dataset=r.dataset, subject=r.subject, activity=r.activity, group=r.group,
                                          file=r.file, method=name, win_start_s=np.arange(nwin) * WIN_S,
                                          win_sec=WIN_S, steps=steps)))
            if i % 50 == 0:
                print(name, i, len(todo), r.file, round(res.step_count), flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        pd.concat(rows, ignore_index=True).to_csv(f, index=False)   # checkpoint per model


def summarize():
    w = [pd.read_csv(CACHE / f) for f in ["har_running_windows_unet.csv", "har_running_windows_stepcount.csv"]
         if (CACHE / f).exists()]
    w = pd.concat(w, ignore_index=True)
    # put every method on a 10 s grid (stepcount RF uses 5 s windows)
    w["win10"] = (w.win_start_s // WIN_S).astype(int)
    w10 = (w.groupby(["dataset", "subject", "activity", "group", "file", "method", "win10"])
             .agg(steps=("steps", lambda s: s.sum(min_count=1)), n=("steps", lambda s: s.notna().sum()),
                  need=("win_sec", lambda s: int(WIN_S // s.iloc[0])))
             .reset_index())
    w10 = w10[w10.n == w10.need]                        # complete 10 s windows only
    # drop the first and last 10 s of each bout (activity transitions / label boundary slop)
    last = w10.groupby(["file", "method"]).win10.transform("max")
    w10 = w10[(w10.win10 > 0) & (w10.win10 < last)]
    w10["spm"] = w10.steps * 60 / WIN_S
    b = (w10.groupby(["dataset", "subject", "activity", "group", "file", "method"])
            .agg(n_win=("steps", "size"), steps=("steps", "sum"), spm_mean=("spm", "mean"),
                 spm_median=("spm", "median"), frac_low=("steps", lambda s: (s < LOW_STEPS_PER_10S).mean()))
            .reset_index())
    b = b[b.n_win >= 3]
    b.to_csv(CACHE / "har_running_bouts.csv", index=False)
    # subject-level (a subject can have several bouts of one activity): duration-weighted
    s = (b.assign(wsum=b.spm_mean * b.n_win, lsum=b.frac_low * b.n_win)
          .groupby(["dataset", "activity", "group", "method", "subject"])
          .agg(n_win=("n_win", "sum"), wsum=("wsum", "sum"), lsum=("lsum", "sum")).reset_index())
    s["spm"], s["frac_low"] = s.wsum / s.n_win, s.lsum / s.n_win
    summ = (s.groupby(["dataset", "activity", "group", "method"])
              .agg(subjects=("subject", "nunique"), minutes=("n_win", lambda x: x.sum() * WIN_S / 60),
                   spm_median=("spm", "median"), spm_q25=("spm", lambda x: x.quantile(.25)),
                   spm_q75=("spm", lambda x: x.quantile(.75)),
                   frac_windows_low=("frac_low", "mean"),
                   subjects_spm_lt100=("spm", lambda x: int((x < 100).sum())),
                   subjects_spm_lt30=("spm", lambda x: int((x < 30).sum())))
              .reset_index().round(3))
    summ.to_csv(CACHE / "har_running_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        order = {"run": 0, "walk": 1, "stairs": 2, "jump": 3, "other": 4, "static": 5}
        print(summ.sort_values(["group", "dataset", "activity", "method"], key=lambda c: c.map(order) if c.name == "group" else c)
                  .to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--summarize", action="store_true", help="only merge cached window counts and summarize")
    a = ap.parse_args()
    if not a.summarize:
        run_unet(a.models, a.force, a.device)
    summarize()
