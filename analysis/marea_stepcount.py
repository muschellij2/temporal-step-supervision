"""OxWearables stepcount (SSL and RF) on MAREA, the only wrist dataset with per-step ground truth during running.

MAREA is why this script exists.  Running failure has been shown so far on HAR sets (PAMAP2 / WISDM /
RealWorld) that carry activity labels but no step labels, so the check there is cadence plausibility, not
accuracy.  MAREA has heel strikes from shoe FSRs, so the field's own estimator can be scored against
ground truth at 150-166 steps/min instead of judged by whether its cadence looks sensible.

Must run in the stepcount environment (python 3.9, stepcount 3.x):
  PYTHONNOUSERSITE=1 ~/miniconda3/envs/stepcount/bin/python analysis/marea_stepcount.py [--types ssl rf] [--force]
  python analysis/marea_stepcount.py --summarize        # main env: merge with the U-Nets and write the table

Mirrors the stepcount CLI exactly, as analysis/har_running_stepcount.py does: SSL input is resampled to
30 Hz, RF runs at the native 128 Hz with model.sample_rate / window_len reset.  Window steps come from
model.predict_from_frame, so the walk detector, peak counting and steptol zeroing all apply -- the
shipped behaviour, which is what NHANES and gaitquality consume.

Validation invariant: MAREA *walking* has published stepcount numbers in analysis/cache/koffman_marea_totals.csv
(steps_scssl / steps_scrf).  --summarize reports this run beside them; a mismatch beyond a couple of points
means the harness is wrong, not the model.

Caches (analysis/cache/, gitignored -- MAREA prohibits redistribution):
  marea_stepcount_windows.csv  subject, activity, group, method, win_start_s, win_sec, steps, walk
  marea_running.csv            per recording x method: covered span, matched truth, counts, MPE/APE
  marea_running_summary.csv    per activity x method: n, median true cadence, median MPE / MAPE
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "marea"
CACHE = ROOT / "analysis" / "cache"
MODEL_FILES = {"ssl": "ssl-20230208.joblib.lzma", "rf": "20230713.joblib.lzma"}
UNETS = ["clemson", "oxwalk", "combined"]          # paper-trained, walking corpora only; MAREA is held out
RUN = ("indoor_run", "treadmill_run", "outdoor_run")


def to_frame(df, fs_out=None):
    """timestamp (s) x y z -> DatetimeIndex frame, optionally linearly resampled to fs_out."""
    t, xyz = df.timestamp.to_numpy(float), df[["x", "y", "z"]].to_numpy(float)
    if fs_out is not None:
        grid = np.arange(t[0], t[-1], 1.0 / fs_out)
        xyz = np.column_stack([np.interp(grid, t, xyz[:, k]) for k in range(3)])
        t = grid
    idx = pd.Timestamp("2000-01-01") + pd.to_timedelta(t, unit="s")
    return pd.DataFrame(xyz, columns=["x", "y", "z"], index=pd.DatetimeIndex(idx, name="time"))


def score(types, device="cpu", force=False, clip=None, tag=""):
    import stepcount
    from stepcount.stepcount import load_model

    out_f = CACHE / f"marea_stepcount_windows{tag}.csv"
    man = pd.read_csv(DATA / "manifest.csv")
    done = pd.read_csv(out_f) if out_f.exists() and not force else pd.DataFrame(columns=["method", "file"])
    done = done[done.file.isin(man.file)]
    have = set(zip(done.method, done.file))
    pkg = pathlib.Path(stepcount.__file__).parent
    rows = done.to_dict("records")
    for mt in types:
        todo = man[[(f"stepcount_{mt}", fl) not in have for fl in man.file]]
        if todo.empty:
            print(f"stepcount_{mt}: nothing to do")
            continue
        model = load_model(pkg / MODEL_FILES[mt], mt, check_md5=False)
        model.verbose = model.wd.verbose = False
        if mt == "ssl":
            model.wd.device = device
        for i, r in enumerate(todo.itertuples()):
            df = pd.read_csv(DATA / r.file)
            if clip is not None:
                # MAREA is natively +-8 g with nothing at that rail, so this is a clean ablation: clipping at
                # +-2 g reproduces a StrikeWatch-class device and nothing else changes.
                df[["x", "y", "z"]] = df[["x", "y", "z"]].clip(-clip, clip)
            fs = 30 if mt == "ssl" else int(r.fs)
            model.sample_rate = fs
            model.window_len = int(np.ceil(fs * model.window_sec))
            model.wd.sample_rate = fs
            data = to_frame(df, 30 if mt == "ssl" else None)
            Y, W, _ = model.predict_from_frame(data)
            t0 = data.index[0]
            for t, y, w in zip(Y.index, Y.to_numpy(), W.to_numpy()):
                rows.append(dict(subject=r.subject, activity=r.activity, group=r.group, file=r.file,
                                 method=f"stepcount_{mt}", win_start_s=(t - t0).total_seconds(),
                                 win_sec=model.window_sec, steps=y, walk=w))
            print(f"  {mt} {i + 1}/{len(todo)} {r.file}: {np.nansum(Y.to_numpy()):.0f} steps "
                  f"(true {r.n_steps}, {r.steps_per_min:.0f} spm)", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_f, index=False)
    print(f"-> {out_f}")


def unet_mass_in_span(probs, name, activity, subject, lo, hi, fs, lw):
    """Probability-mass count for one U-Net restricted to [lo, hi) seconds, from the cached per-sample probs."""
    p = probs.get(f"{name}|{activity}|{subject}")
    if p is None:
        return np.nan
    i, j = int(round(lo * fs)), int(round(hi * fs))
    return float(p[max(0, i):min(len(p), j)].sum()) / lw


def summarise():
    sys.path.insert(0, str(ROOT))
    from step_counting.inference import make_counter

    win = pd.read_csv(CACHE / "marea_stepcount_windows.csv")
    man = pd.read_csv(DATA / "manifest.csv")
    ev = pd.read_csv(DATA / "events.csv")
    probs = dict(np.load(CACHE / "marea_probs.npz"))
    spec = {m: (lambda c: (c.fs, c.spec["label_width"]))(make_counter(m)) for m in UNETS}

    rows = []
    for r in man.itertuples():
        true_t = ev[(ev.subject == r.subject) & (ev.activity == r.activity)].time_s.to_numpy(float)
        w = win[(win.subject == r.subject) & (win.activity == r.activity)]
        for method, g in w.groupby("method"):
            # the exact span stepcount scored: whole windows only, so truth is matched to it rather than
            # to the full recording (a dropped tail window is up to 10 s of a ~180 s run = 5 %)
            lo, hi = float(g.win_start_s.min()), float(g.win_start_s.max() + g.win_sec.iloc[0])
            hi = min(hi, r.duration_s)
            tr = int(((true_t >= lo) & (true_t < hi)).sum())
            rows.append(dict(subject=r.subject, activity=r.activity, group=r.group, method=method,
                             span_lo=lo, span_hi=hi, covered_s=hi - lo, true_all=r.n_steps, true=tr,
                             count=float(np.nansum(g.steps.to_numpy())),
                             frac_walk=float(np.nanmean(g.walk.to_numpy()))))
            # the paper U-Nets on the identical span, from cached probabilities -- same span, same truth
            for name in UNETS:
                fs, lw = spec[name]
                c = unet_mass_in_span(probs, name, r.activity, r.subject, lo, hi, fs, lw)
                if not np.isnan(c):
                    rows.append(dict(subject=r.subject, activity=r.activity, group=r.group, method=name,
                                     span_lo=lo, span_hi=hi, covered_s=hi - lo, true_all=r.n_steps, true=tr,
                                     count=c, frac_walk=np.nan))
    d = pd.DataFrame(rows).drop_duplicates(["subject", "activity", "method"])
    d["spm_true"] = 60 * d["true"] / d.covered_s
    d["mpe"] = 100 * (d["count"] - d["true"]) / d["true"]
    d["ape"] = d.mpe.abs()
    d.to_csv(CACHE / "marea_running.csv", index=False)

    # held-out CV arms (whole recording; scripts/cv_with_marea.py) -- the ablation that makes it causal
    cv = pd.concat([pd.read_csv(f) for f in sorted((CACHE / "cv_marea").glob("*_fold*.csv"))])
    cv = cv[cv.cohort == "marea"]
    cv["mpe"] = 100 * (cv["mass"] - cv["true"]) / cv["true"]
    cv["ape"] = cv.mpe.abs()

    s = (d.groupby(["activity", "method"])
          .agg(n=("subject", "nunique"), spm_true=("spm_true", "median"),
               MPE=("mpe", "median"), MAPE=("ape", "median"))
          .reset_index().round(1))
    s.to_csv(CACHE / "marea_running_summary.csv", index=False)

    order = ["stepcount_ssl", "stepcount_rf", "clemson", "combined", "oxwalk"]
    print("\n=== MAREA, matched span, median % count error (MPE; negative = undercount) ===")
    piv = s.pivot_table(index="method", columns="activity", values="MPE")
    cols = [c for c in ("indoor_walk", "treadmill_walk", "outdoor_walk", "treadmill_slopewalk") if c in piv] + \
           [c for c in RUN if c in piv]
    print(piv.reindex(order)[cols].to_string())
    print("\n  true cadence (steps/min, median):")
    print(s.pivot_table(index="method", columns="activity", values="spm_true").reindex(["stepcount_ssl"])[cols].to_string())

    print("\n=== held-out U-Net ablation, whole recording (cv_marea) ===")
    cvs = (cv.groupby(["activity", "arm"]).agg(n=("subject", "nunique"), MPE=("mpe", "median"),
                                               MAPE=("ape", "median")).reset_index().round(1))
    print(cvs[cvs.activity.isin(RUN)].to_string(index=False))

    print("\n=== implementation check: this run vs the published stepcount totals on MAREA WALKING ===")
    print("  (analysis/cache/koffman_marea_totals.csv; walking only -- that file has no running rows)")
    k = pd.read_csv(CACHE / "koffman_marea_totals.csv")
    k = k.pivot_table(index=["id_subject", "cat_activity"], columns="algorithm", values="total_steps").reset_index()
    for act in ("indoor_walk", "outdoor_walk", "treadmill_walk", "treadmill_slopewalk"):
        kk = k[k.cat_activity == act]
        for mt, col in (("stepcount_ssl", "steps_scssl"), ("stepcount_rf", "steps_scrf")):
            mine = s[(s.activity == act) & (s.method == mt)]
            if kk.empty or mine.empty:
                continue
            theirs = (100 * (kk[col] - kk.steps_truth) / kk.steps_truth).median()
            print(f"  {act:20s} {mt:14s} ours MPE {mine.MPE.iloc[0]:+6.1f}   published {theirs:+6.1f}")
    print(f"\n-> {CACHE / 'marea_running.csv'}\n-> {CACHE / 'marea_running_summary.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", nargs="+", default=["ssl", "rf"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--clip", type=float, default=None,
                    help="clip each axis at +-CLIP g before scoring (2.0 reproduces a StrikeWatch-class device)")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. _clip2g")
    a = ap.parse_args()
    summarise() if a.summarize else score(a.types, a.device, a.force, a.clip, a.tag)


if __name__ == "__main__":
    sys.exit(main())
