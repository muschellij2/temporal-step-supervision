"""Is running SEGMENTED (one event per step) or only COUNTED? Held-out MAREA, from saved step probabilities.

  python analysis/marea_segmentation.py                      # every analysis/cache/<tag>/*_probs.npz with MAREA keys
  python analysis/marea_segmentation.py --tags cv_marea cv_seg_fs15_w3
  python analysis/marea_segmentation.py --zero_shot marea_probs marea_probs_released   # also marea_eval.py's caches

Sources
  CV:        analysis/cache/<tag>/<arm>_fold<k>_probs.npz from scripts/cv_with_marea.py (held-out participants only;
             keys "marea|marea_SS|<activity>" and "...|events" = reference sample indices at the model rate; "fs", "label_width")
  zero-shot: analysis/cache/<name>.npz from analysis/marea_eval.py (keys "<model>|<activity>|<subject>"; never trained on MAREA,
             except all3); reference from data/marea/events.csv

Per recording
  mass_pe      100 (sum(p)/w - true) / true                       (the count)
  switch_pe    hard-switch decoder (runs of p >= 0.5): merges steps when p stays high between them
  peak_pe      peak decoder (step_counting.inference.peak_steps)
  frac_hi      share of time with p > 0.5; valley = 10th percentile of p (a saturated trace has a high valley)
  plv          phase-locking of the peak events to the reference step cycle: phase of each peak between the enclosing pair
               of reference steps, |mean(exp(i phase))|. 1 = every peak at the same point of the step cycle (a constant lag
               is fine), 0 = no relation. plv_rand: the same number of uniformly random times (chance level).
  bin_mae      mean |peaks - reference| per 10 s bin (rate tracking, phase-free), and bin_ref = reference steps per bin
  f1_<tol>     greedy event F1 at +-tol s, and f1_shift_<tol> with every peak moved by half the median step interval.
               When f1_shift ~ f1, the tolerance is too wide for that cadence and the F1 says nothing about localisation
               (true for MAREA at 0.25 s, and nearly at 0.1 s).
Writes analysis/cache/marea_segmentation_recordings.csv and marea_segmentation_summary.csv (pooled over recordings by
source x arm x walk/run: sums for counts, medians for plv / bin_mae).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from marea_eval import match_events  # noqa: E402
from step_counting.inference import ALL_SPECS, peak_steps  # noqa: E402

CACHE = ROOT / "analysis/cache"
TOLS = (0.1, 0.25)


def runs_of(p, thr=0.5):
    pad = np.concatenate([[False], p >= thr, [False]])
    return int((~pad[:-1] & pad[1:]).sum())


def plv(x, t):
    i = np.searchsorted(t, x) - 1
    ok = (i >= 0) & (i < len(t) - 1)
    i, x = i[ok], x[ok]
    if len(x) < 5:
        return np.nan
    ph = 2 * np.pi * (x - t[i]) / (t[i + 1] - t[i])
    return float(np.abs(np.exp(1j * ph).mean()))


def metrics(p, fs, w, ev_idx, rng):
    p = np.asarray(p, float)
    t = np.sort(np.asarray(ev_idx, float)) / fs
    pk = peak_steps(p, fs) / fs
    n = len(t)
    out = dict(true=n, duration_s=len(p) / fs, mass=p.sum() / w, switch=runs_of(p), peaks=len(pk),
               frac_hi=float((p > 0.5).mean()), valley=float(np.percentile(p, 10)),
               plv=plv(pk, t), plv_rand=plv(np.sort(rng.uniform(t[0], t[-1], len(pk))), t) if n > 1 else np.nan)
    if n > 1:
        b = np.arange(t[0], t[-1] + 10, 10)
        out.update(bin_mae=float(np.mean(np.abs(np.histogram(pk, b)[0] - np.histogram(t, b)[0]))),
                   bin_ref=float(np.histogram(t, b)[0].mean()))
        sh = np.median(np.diff(t)) / 2
        for tol in TOLS:
            tp, fp, fn, _ = match_events(pk, t, tol)
            tps, _, _, _ = match_events(pk + sh, t, tol)
            out[f"tp_{tol}"], out[f"tps_{tol}"] = tp, tps
    return out


def cv_rows(tags, rng):
    rows = []
    for tag in tags:
        for f in sorted((CACHE / tag).glob("*_fold*_probs.npz")):
            arm, fold = f.stem.replace("_probs", "").rsplit("_fold", 1)
            d = np.load(f)
            fs = int(d["fs"])
            w = int(d["label_width"]) if "label_width" in d.files else 5
            for k in d.files:
                if not k.startswith("marea|") or k.endswith("|events"):
                    continue
                _, subj, act = k.split("|")
                rows.append(dict(source=tag, arm=arm, fold=int(fold), fs=fs, label_width=w, subject=subj, activity=act,
                                 **metrics(d[k], fs, w, d[k + "|events"], rng)))
    return rows


def zero_shot_rows(names, rng):
    man = pd.read_csv(ROOT / "data/marea/manifest.csv")
    ev = pd.read_csv(ROOT / "data/marea/events.csv")
    rows = []
    for name in names:
        d = np.load(CACHE / f"{name}.npz")
        for k in d.files:
            model, act, subj = k.split("|")
            spec = ALL_SPECS.get(model)
            if spec is None:
                continue
            fs, w = spec["fs"], spec["label_width"]
            r = man[(man.subject == int(subj)) & (man.activity == act)].iloc[0]
            e = ev[(ev.subject == int(subj)) & (ev.activity == act)]["sample"].to_numpy() * fs / r.fs
            rows.append(dict(source=name, arm=model, fold=-1, fs=fs, label_width=w, subject=f"marea_{int(subj):02d}",
                             activity=act, **metrics(d[k], fs, w, np.round(e), rng)))
    return rows


def summarise(rec):
    rec = rec.assign(run=rec.activity.str.contains("run"))
    g = rec.groupby(["source", "arm", "fs", "label_width", "run"])
    s = g[["true", "mass", "switch", "peaks"] + [c for c in rec if c.startswith("tp")]].sum()
    for k in ("mass", "switch", "peaks"):
        s[f"{k}_pe"] = 100 * (s[k] / s.true - 1)
    s["peak_recall"] = None
    for tol in TOLS:
        r, pr = s[f"tp_{tol}"] / s.true, s[f"tp_{tol}"] / s.peaks
        rs, ps = s[f"tps_{tol}"] / s.true, s[f"tps_{tol}"] / s.peaks
        s[f"f1_{tol}"], s[f"f1_shift_{tol}"] = 2 * r * pr / (r + pr), 2 * rs * ps / (rs + ps)
    s["peak_recall"] = s["tp_0.25"] / s.true
    med = g[["frac_hi", "valley", "plv", "plv_rand", "bin_mae", "bin_ref"]].median()
    s = s.join(med)
    s["share_plv_gt_0.5"] = g.plv.apply(lambda x: float((x > 0.5).mean()))
    s["n_recordings"] = g.size()
    cols = ["n_recordings", "mass_pe", "switch_pe", "peaks_pe", "frac_hi", "valley", "plv", "plv_rand", "share_plv_gt_0.5",
            "bin_mae", "bin_ref", "f1_0.1", "f1_shift_0.1", "f1_0.25", "f1_shift_0.25"]
    return s[cols].reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=None, help="analysis/cache/<tag> dirs with *_probs.npz (default: all)")
    ap.add_argument("--zero_shot", nargs="*", default=[], help="marea_eval.py prob caches, e.g. marea_probs marea_probs_released")
    a = ap.parse_args()
    tags = a.tags or sorted({f.parent.name for f in CACHE.glob("*/*_fold*_probs.npz")})
    rng = np.random.default_rng(0)
    rec = pd.DataFrame(cv_rows(tags, rng) + zero_shot_rows([n for n in a.zero_shot if (CACHE / f"{n}.npz").exists()], rng))
    if rec.empty:
        raise SystemExit("no probability caches found")
    rec.to_csv(CACHE / "marea_segmentation_recordings.csv", index=False)
    s = summarise(rec)
    s.to_csv(CACHE / "marea_segmentation_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
