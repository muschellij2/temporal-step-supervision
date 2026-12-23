"""ElderNet (gaitquality, "dlgi" settings) on StrikeWatch: does its gait detector reject running too?

The third model in the running check of docs/free_living_benchmark.md section 11, on the second dataset.
StrikeWatch has NO step times, so step accuracy is not answerable here; what is answerable is the thing
that broke on MAREA -- whether the walk/non-walk gate fires during running, and what the step and cadence
heads say when it does. Every sample of every file is running.

Three things, per recording and per participant:
  detection   share of 10-s windows called walking with the static filter on (dlgi) and off, the same two
              columns as the MAREA running rows in analysis/eldernet_detection_extra.py
  heads       step_count (x6 = steps/min) and cadence on the accepted windows, and forced on every window
              ignoring detection. ElderNet's heads are max_mu * sigmoid(mu(x)) (gaitquality_pipeline.py:257),
              so 150 steps/min is a hard architectural ceiling for both; the share of windows within 1
              steps/min of it says whether the model is pinned there rather than estimating.
  end-to-end  gaitquality's own run(): bouts >= 10 s after merging, walking seconds, and summed bout
              total_steps. This is what a free-living pipeline would actually report for a running session.
Each is also correlated across recordings with the clipped fraction, because the BMI323 was configured at
+-2 g and the clipping is not uniform across participants (see --clip in eldernet_detection_extra.py, which
reproduces the same rail on MAREA to separate clipping from intensity).

  python analysis/eldernet_strikewatch.py --weights <ElderNet .pt dir> --pipeline <gaitquality>/inst/python \
      --out analysis/cache/eldernet_strikewatch [--threads 4]

Input (data/ is gitignored): data/strikewatch/repo/data/csv/person<N>_<forefoot|heel>strike.csv, columns
x,y,z,a in m/s^2, 100 Hz (stated in the paper, section IV; the files carry no timestamps and are cropped
and concatenated, so bout timing is approximate by construction).
Outputs: windows.csv.gz, recordings.csv, summary.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from eldernet_detection_extra import run_recording  # noqa: E402

CSV = ROOT / "data" / "strikewatch" / "repo" / "data" / "csv"
FS = 100
G = 9.81
RAIL = 19.60      # +-2 g in m/s^2
CEIL = 150.0      # max_mu of both the cadence head and 6 x the step head


def recordings():
    for f in sorted(CSV.glob("person*_*strike.csv")):
        person, strike = f.stem.split("_")
        d = pd.read_csv(f)
        xyz = d[["x", "y", "z"]].to_numpy(float)
        railed = np.abs(xyz) >= RAIL
        meta = dict(dataset="StrikeWatch", subject=person, condition=strike.replace("strike", ""), kind="run",
                    clipped_axis=float(railed.mean()), clipped_time=float(railed.any(1).mean()))
        yield meta, xyz / G, float(FS)


def end_to_end(gp, models, s_on, meta, xyz_g):
    """gaitquality's own pipeline, as a free-living analysis would run it."""
    idx = pd.to_datetime(np.arange(len(xyz_g)) / FS, unit="s")
    raw = pd.DataFrame(xyz_g, columns=["x", "y", "z"], index=idx)
    raw.index.name = "time"
    try:
        out = gp.run(raw, models, preset="dlgi",
                     settings=dict(detect_nonwear=False, drop_first_last_days=False),
                     sample_rate=FS, verbose=False)
    except Exception as e:                                   # noqa: BLE001 -- recorded, not swallowed
        return dict(**meta, e2e_error=str(e)[:120])
    b = out["bouts"]
    return dict(**meta, seconds=len(xyz_g) / FS,
                e2e_bouts=len(b),
                e2e_walking_sec=float(out["info"].get("WalkingSeconds", 0)),
                e2e_bout_sec=float(b.duration_sec.sum()) if len(b) else 0.0,
                e2e_total_steps=float(b.total_steps.sum()) if len(b) else 0.0,
                e2e_median_cadence=float(b.cadence.median()) if len(b) else np.nan)


def per_recording(win):
    rows = []
    for (sub, cond), g in win.groupby(["subject", "condition"], sort=True):
        on, off = g.pred_walking == 1, g.pred_walking_nofilter == 1
        spm_all, cad_all = 6 * g.pred_step_count, g.pred_cadence
        r = dict(subject=sub, condition=cond, clipped_axis=g.clipped_axis.iloc[0],
                 clipped_time=g.clipped_time.iloc[0], n_win=len(g),
                 frac_walk_on=float(on.mean()), frac_walk_off=float(off.mean()),
                 spm_all=float(spm_all.median()), cadence_all=float(cad_all.median()),
                 spm_on=float(spm_all[on].median()) if on.any() else np.nan,
                 cadence_on=float(cad_all[on].median()) if on.any() else np.nan,
                 at_ceiling_step=float((spm_all >= CEIL - 1).mean()),
                 at_ceiling_cadence=float((cad_all >= CEIL - 1).mean()))
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(win, rec, e2e, out):
    tab = per_recording(win)
    tab = tab.merge(e2e[[c for c in ("subject", "condition", "e2e_bouts", "e2e_walking_sec", "e2e_total_steps",
                                     "e2e_median_cadence") if c in e2e.columns]],
                    on=["subject", "condition"], how="left")
    L = ["ElderNet (gaitquality dlgi settings, cadence max_mu 150) on StrikeWatch -- every sample is running",
         f"{len(tab)} recordings, {tab.subject.nunique()} participants, {len(win)} windows of 10 s",
         "", "Per recording (spm = 6 x step_count head; _on = accepted windows only, _all = forced on every window):",
         tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"), ""]

    L.append("Overall:")
    L.append(f"  called walking, filter on:  mean {tab.frac_walk_on.mean():.3f} over recordings, "
             f"pooled {(win.pred_walking == 1).mean():.3f}, "
             f"{int((tab.frac_walk_on < 0.5).sum())}/{len(tab)} recordings below 0.5")
    L.append(f"  called walking, filter off: mean {tab.frac_walk_off.mean():.3f} over recordings, "
             f"pooled {(win.pred_walking_nofilter == 1).mean():.3f}")
    L.append(f"  step head forced on all windows: median {6 * win.pred_step_count.median():.1f} steps/min, "
             f"{(6 * win.pred_step_count >= CEIL - 1).mean():.3f} of windows within 1 of the {CEIL:.0f} ceiling")
    L.append(f"  cadence head forced on all windows: median {win.pred_cadence.median():.1f} steps/min, "
             f"{(win.pred_cadence >= CEIL - 1).mean():.3f} of windows within 1 of the ceiling")
    acc = win[win.pred_walking == 1]
    if len(acc):
        L.append(f"  on accepted windows only ({len(acc)}): step head {6 * acc.pred_step_count.median():.1f}, "
                 f"cadence head {acc.pred_cadence.median():.1f} steps/min")
    if "e2e_bouts" in tab:
        L.append(f"  end-to-end: {int(tab.e2e_bouts.sum())} bouts >= 10 s over "
                 f"{rec.seconds.sum() / 60:.1f} min of running; {tab.e2e_walking_sec.sum() / 60:.1f} min called "
                 f"walking; {tab.e2e_total_steps.sum():.0f} steps reported in bouts")
    L.append("")

    L.append("Correlation with the clipped fraction across recordings (Pearson r; the +-2 g rail is not uniform):")
    for col in ("frac_walk_on", "frac_walk_off", "spm_all", "cadence_all", "at_ceiling_cadence"):
        for cl in ("clipped_axis", "clipped_time"):
            v = tab[[col, cl]].dropna()
            r = v[col].corr(v[cl]) if len(v) >= 3 and v[col].nunique() > 1 else np.nan
            L.append(f"  {col:20s} vs {cl:13s} r = {r:+.3f}  (n = {len(v)})")
    txt = "\n".join(L)
    (out / "summary.txt").write_text(txt + "\n")
    tab.to_csv(out / "by_recording.csv", index=False)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/cache/eldernet_strikewatch")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-end-to-end", action="store_true")
    ap.add_argument("--summarise", action="store_true", help="re-summarise the saved windows.csv.gz")
    a = ap.parse_args()
    sys.path.insert(0, a.pipeline)
    import gaitquality_pipeline as gp
    a.out.mkdir(parents=True, exist_ok=True)
    s_on = gp.settings_for("dlgi", detect_nonwear=False, drop_first_last_days=False, filter_static_windows=True)
    s_off = dict(s_on, filter_static_windows=False)
    if a.summarise:
        summarise(pd.read_csv(a.out / "windows.csv.gz"), pd.read_csv(a.out / "recordings.csv"),
                  pd.read_csv(a.out / "recordings.csv"), a.out)
        return
    import torch
    torch.set_num_threads(a.threads)
    models = gp.load_models(a.weights, device="cpu", cadence_max_mu=s_on["cadence_max_mu"], verbose=False)
    wins, recs = [], []
    for meta, xyz_g, fs in recordings():
        w = run_recording(gp, models, s_on, s_off, meta, xyz_g, fs, np.array([]), force_heads=True)
        r = dict(**meta, seconds=len(xyz_g) / fs, windows=0 if w is None else len(w))
        if not a.no_end_to_end:
            r.update({k: v for k, v in end_to_end(gp, models, s_on, meta, xyz_g).items() if k not in meta})
        recs.append(r)
        if w is not None:
            wins.append(w)
        print(f"{meta['subject']} {meta['condition']}: {0 if w is None else len(w)} windows, "
              f"clipped {meta['clipped_time']:.3f} of time points", flush=True)
    win = pd.concat(wins, ignore_index=True)
    rec = pd.DataFrame(recs)
    win.to_csv(a.out / "windows.csv.gz", index=False)
    rec.to_csv(a.out / "recordings.csv", index=False)
    summarise(win, rec, rec, a.out)


if __name__ == "__main__":
    main()
