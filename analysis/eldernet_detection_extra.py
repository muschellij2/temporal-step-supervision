"""ElderNet (gaitquality, "dlgi" settings) on two more wrist datasets with annotated steps: MAREA and Clemson.
Walking detection by condition, and the step-count and cadence heads inside walking. Companion to
analysis/eldernet_oxwalk.py and analysis/eldernet_tvs.py.

  python analysis/eldernet_detection_extra.py --weights <ElderNet .pt dir> --pipeline <gaitquality>/inst/python \
      --out analysis/cache/eldernet_extra [--threads 4]

Data (data/ is gitignored; neither dataset may be redistributed):
  MAREA   data/marea.csv.gz: 10 participants with a wrist sensor (128 Hz, g), steps = foot-switch heel strikes
          (ind_step). Labelled activities: treadmill walk, treadmill slope walk, indoor walk, outdoor walk, treadmill
          run, indoor run, outdoor run. Unlabelled stretches (cat_activity NA) move (SD of |acc| about 0.17 g), so
          they are not used as "not walking"; MAREA scores walking sensitivity and how often running is called
          walking.
  Clemson data/clemson/P*/{Regular,SemiRegular,Irregular}: 30 participants, wrist (columns 1-3, 15 Hz, g),
          steps.txt (sample index + left/right; "shift" events are not steps). All walking.
Each contiguous recording (MAREA: one activity block; Clemson: one condition) goes through gaitquality's own
preprocess() (resampled to 30 Hz; non-wear detection and edge-day trimming off) and ElderNet's 10-s windows with a
1-s stride. Per window:
  ref_steps    annotated steps in the window
  walking      MAREA: inside a walking activity and ref_steps >= 10; running: inside a running activity;
               Clemson: ref_steps >= 10 (windows with <= 2 steps = not walking, between = ambiguous)
  dense        the window lies inside a reference bout (steps <= 2 s apart, bout >= 10 s), as on OxWalk
Detection is scored with the static filter on (dlgi) and off; these recordings are short and mostly walking, the
case where the filter dropped walking on OxWalk. Step count and cadence (ref 6 x steps; and 60 / median step
interval) are scored on dense windows, cadence at max_mu 150 (gaitquality >= 0.2.0) and 160 (the paper).
Outputs: windows.csv.gz, recordings.csv, summary.txt

Two flags for the StrikeWatch clipping ablation (docs/free_living_benchmark.md section 11):
  --clip 2.0      clip every axis to +-2 g before preprocessing. MAREA is natively +-8.16 g with nothing at
                  that rail, so this manufactures a StrikeWatch-class (BMI323 at +-2 g) device and changes
                  nothing else. Clemson is 15 Hz and not part of that ablation; --clip implies --only MAREA.
  --force-heads   run the step and cadence heads on every window, not only on windows inside a reference bout.
                  The `dense` column still marks the bout-interior windows, so filtering on it reproduces the
                  unforced numbers exactly. Needed for any recording with no step reference (StrikeWatch; see
                  analysis/eldernet_strikewatch.py), where `dense` is empty and the heads would never fire.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WALK = {"treadmill_walk", "treadmill_slopewalk", "indoor_walk", "outdoor_walk"}
RUN = {"treadmill_run", "indoor_run", "outdoor_run"}


def ref_bouts(t, max_gap=2.0, min_len=10.0):
    if len(t) < 2:
        return []
    cut = np.where(np.diff(t) > max_gap)[0]
    a, b = np.concatenate([[0], cut + 1]), np.concatenate([cut, [len(t) - 1]])
    return [(t[i], t[j]) for i, j in zip(a, b) if t[j] - t[i] >= min_len]


def marea_recordings(clip=None):
    d = pd.read_csv(ROOT / "data/marea.csv.gz", usecols=["X", "Y", "Z", "id_subject", "cat_activity", "ind_step",
                                                          "sample_rate"])
    if clip is not None:
        d[["X", "Y", "Z"]] = d[["X", "Y", "Z"]].clip(-clip, clip)
    d["act"] = d.cat_activity.fillna("NA")
    block = ((d.act != d.act.shift()) | (d.id_subject != d.id_subject.shift())).cumsum()
    for _, g in d.groupby(block, sort=False):
        act = g.act.iloc[0]
        if act not in WALK | RUN:
            continue
        fs = float(g.sample_rate.iloc[0])
        steps = np.where(g.ind_step.to_numpy() > 0)[0] / fs
        yield dict(dataset="MAREA", subject=f"S{g.id_subject.iloc[0]}", condition=act,
                   kind="walk" if act in WALK else "run"), g[["X", "Y", "Z"]].to_numpy(float), fs, steps


def clemson_recordings():
    for d in sorted((ROOT / "data/clemson").glob("P*/*")):
        txt = [f for f in d.glob("P*.txt")]
        if not txt or not (d / "steps.txt").exists():
            continue
        raw = np.loadtxt(txt[0])[:, :3]
        idx = []
        for line in open(d / "steps.txt"):
            p = line.split()
            if len(p) >= 2 and p[1].lower() in ("left", "right"):
                idx.append(int(float(p[0])))
        steps = np.unique([i for i in idx if 0 <= i < len(raw)]) / 15.0
        yield dict(dataset="Clemson", subject=d.parent.name, condition=d.name, kind="walk"), raw, 15.0, steps


def run_recording(gp, models, s_on, s_off, meta, xyz, fs, step_t, force_heads=False):
    n = len(xyz)
    idx = pd.to_datetime(np.arange(n) / fs, unit="s")
    raw = pd.DataFrame(xyz, columns=["x", "y", "z"], index=idx)
    raw.index.name = "time"
    proc = gp.preprocess(raw, {}, s_off, sample_rate=fs, verbose=False)
    if proc is None or len(proc) < gp.TARGET_FS * gp.WINDOW_SEC:
        return None
    proc = proc.interpolate(limit=5, limit_direction="both").fillna(0.0)
    acc = proc[["x", "y", "z"]].to_numpy(float)
    t0 = (proc.index[0] - idx[0]).total_seconds()
    W, tfs, dev = gp.WINDOW_SEC, gp.TARGET_FS, models["_device"]
    windows = gp._window_view(acc, W * tfs, tfs)
    start = t0 + np.arange(len(windows), dtype=float)
    t = np.sort(step_t)
    ref_steps = np.searchsorted(t, start + W) - np.searchsorted(t, start)
    dense = np.zeros(len(start), bool)
    for a, b in ref_bouts(t):
        dense |= (start >= a) & (start + W <= b + 1.0)
    cad_int = np.full(len(start), np.nan)
    for i in np.where(dense)[0]:
        s = t[(t >= start[i]) & (t < start[i] + W)]
        if len(s) >= 3:
            cad_int[i] = 60 / np.median(np.diff(s))
    out = pd.DataFrame(dict(**meta, start_s=start, ref_steps=ref_steps, dense=dense, ref_cadence_interval=cad_int))
    info = {}
    out["pred_walking"] = gp.detect_gait(acc, models["gait_detection"], dev, s_on, info, verbose=False)
    out["pred_walking_nofilter"] = gp.detect_gait(acc, models["gait_detection"], dev, s_off, {}, verbose=False)
    out["static_threshold"] = info.get("StaticVarianceThreshold", np.nan)
    ii = np.arange(len(start)) if force_heads else np.where(dense)[0]
    for head in ("step_count", "cadence"):
        out[f"pred_{head}"] = np.nan
        if len(ii):
            out.loc[ii, f"pred_{head}"] = gp._predict(models[head], windows[ii], dev, int(s_on["batch_size"]))
    return out


def detection_label(w):
    """1 walking, 0 not walking, -1 ambiguous (not scored), 2 running."""
    lab = np.full(len(w), -1)
    if w.kind.iloc[0] == "run":
        lab[:] = 2
        return lab
    lab[w.ref_steps.to_numpy() >= 10] = 1
    if w.dataset.iloc[0] == "Clemson":
        lab[w.ref_steps.to_numpy() <= 2] = 0
    return lab


def summarise(win, max_mu, out):
    win = win.copy()
    win["label"] = np.concatenate([detection_label(g) for _, g in win.groupby(["dataset", "subject", "condition"],
                                                                             sort=False)])
    L = ["ElderNet (gaitquality dlgi settings) walking detection and step heads on MAREA and Clemson",
         f"cadence head loaded at max_mu {max_mu:.0f}; the other ceiling is a rescale (150/160 or 160/150)", ""]
    rows = []
    for (ds, cond), g in win.groupby(["dataset", "condition"]):
        r = dict(dataset=ds, condition=cond, participants=g.subject.nunique(), windows=len(g))
        for col, tag in (("pred_walking", "on"), ("pred_walking_nofilter", "off")):
            if (g.label == 2).any():
                r[f"called_walking_{tag}"] = (g.loc[g.label == 2, col] == 1).mean()
            else:
                w = g[g.label == 1]
                r[f"sensitivity_{tag}"] = (w[col] == 1).mean() if len(w) else np.nan
                per = w.groupby("subject")[col].mean()
                r[f"sens_min_{tag}"] = per.min() if len(per) else np.nan
                nw = g[g.label == 0]
                if len(nw) >= 20:
                    r[f"specificity_{tag}"] = (nw[col] == 0).mean()
        rows.append(r)
    tab = pd.DataFrame(rows)
    L.append("Detection by condition (walking windows: >= 10 steps; running: every window of a run):")
    L.append(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    L.append("")
    d = win[win.dense & win.pred_step_count.notna()]
    L.append("Inside reference bouts (steps <= 2 s apart, >= 10 s):")
    for (ds, kind), g in d.groupby(["dataset", "kind"]):
        e = g.pred_step_count - g.ref_steps
        line = (f"  {ds} {kind}: {len(g)} windows, {g.subject.nunique()} participants; step_count MAE {e.abs().mean():.2f}"
                f" per 10 s, bias {e.mean():+.2f}, MAPE {(e.abs() / g.ref_steps).median() * 100:.1f}%")
        L.append(line)
        for mm in (150, 160):
            c = g.pred_cadence * mm / max_mu
            for ref, name in ((6 * g.ref_steps, "6 x steps"), (g.ref_cadence_interval, "60 / step interval")):
                e = (c - ref).dropna()
                L.append(f"    cadence at max_mu {mm} vs {name}: MAE {e.abs().mean():.2f}, bias {e.mean():+.2f} steps/min")
    txt = "\n".join(L)
    (out / "summary.txt").write_text(txt + "\n")
    tab.to_csv(out / "detection_by_condition.csv", index=False)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/cache/eldernet_extra")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", choices=["MAREA", "Clemson"])
    ap.add_argument("--clip", type=float, help="clip every axis to +-CLIP g (implies --only MAREA)")
    ap.add_argument("--force-heads", action="store_true", help="run the step and cadence heads on every window")
    ap.add_argument("--summarise", action="store_true", help="re-summarise the saved windows.csv.gz")
    a = ap.parse_args()
    sys.path.insert(0, a.pipeline)
    import gaitquality_pipeline as gp
    a.out.mkdir(parents=True, exist_ok=True)
    s_on = gp.settings_for("dlgi", detect_nonwear=False, drop_first_last_days=False, filter_static_windows=True)
    s_off = dict(s_on, filter_static_windows=False)
    if a.summarise:
        summarise(pd.read_csv(a.out / "windows.csv.gz"), s_on["cadence_max_mu"], a.out)
        return
    import torch
    torch.set_num_threads(a.threads)
    models = gp.load_models(a.weights, device="cpu", cadence_max_mu=s_on["cadence_max_mu"], verbose=False)
    if a.clip is not None:
        a.only = "MAREA"
        print(f"clipping every axis to +-{a.clip:g} g", flush=True)
    gens = {"MAREA": lambda: marea_recordings(a.clip), "Clemson": clemson_recordings}
    wins, recs = [], []
    for name, gen in gens.items():
        if a.only and a.only != name:
            continue
        for meta, xyz, fs, steps in gen():
            w = run_recording(gp, models, s_on, s_off, meta, xyz, fs, steps, force_heads=a.force_heads)
            recs.append(dict(**meta, seconds=len(xyz) / fs, ref_steps=len(steps), windows=0 if w is None else len(w),
                             static_threshold=np.nan if w is None else w.static_threshold.iloc[0]))
            if w is not None:
                wins.append(w)
            print(f"{meta['dataset']} {meta['subject']} {meta['condition']}: {len(steps)} steps, "
                  f"{0 if w is None else len(w)} windows", flush=True)
    win = pd.concat(wins, ignore_index=True)
    win.to_csv(a.out / "windows.csv.gz", index=False)
    pd.DataFrame(recs).to_csv(a.out / "recordings.csv", index=False)
    summarise(win, s_on["cadence_max_mu"], a.out)


if __name__ == "__main__":
    main()
