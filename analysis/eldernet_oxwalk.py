"""ElderNet (gaitquality package, "dlgi" settings) on OxWalk: walking detection, steps and cadence vs video-annotated
heel strikes. 39 healthy adults, ~1 h free-living each, Axivity AX3 on the DOMINANT wrist (ElderNet was fine-tuned on
the non-dominant wrist in Mobilise-D). Runs the gaitquality Python pipeline itself, so results match gaitquality().

  python analysis/eldernet_oxwalk.py --rate 100 --weights <dir with the 6 ElderNet .pt files> \
      --pipeline <gaitquality>/inst/python --out analysis/cache/eldernet_oxwalk

Reference (per 30 Hz ElderNet window: 10 s, 1 s stride; the same grid ElderNet uses):
  ref_steps   annotated heel strikes in the window
  walking     ref_steps >= 10 (>= 60 steps/min); not walking: ref_steps <= 2; between: ambiguous, not scored
  dense       the window lies inside a reference bout (heel strikes <= 2 s apart, bout >= 10 s): cadence is scored only
              here, as ref cadence = 6 * ref_steps
Scored:
  detection   ElderNet's raw window predictions (before bout merging) vs walking / not walking
  oracle      the quality models on every dense window: step_count vs ref_steps, cadence vs 6 * ref_steps
  end-to-end  gaitquality's output: total steps = sum of bout total_steps, walking time = merged bout seconds;
              vs all annotated steps and the reference-bout time of the hour
Outputs: windows_<rate>.csv.gz, participants_<rate>.csv, summary_<rate>.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OX = ROOT / "data/oxwalk/OxWalk_Dec2022"


def ref_bouts(step_t, max_gap=2.0, min_len=10.0):
    """Runs of heel strikes no more than max_gap s apart, at least min_len s long -> [(start, end)] in seconds."""
    if len(step_t) < 2:
        return []
    cut = np.where(np.diff(step_t) > max_gap)[0]
    starts = np.concatenate([[0], cut + 1])
    ends = np.concatenate([cut, [len(step_t) - 1]])
    return [(step_t[a], step_t[b]) for a, b in zip(starts, ends) if step_t[b] - step_t[a] >= min_len]


def icc21(x, y):
    """ICC(2,1), two-way random effects, absolute agreement, single measure."""
    d = np.column_stack([x, y]).astype(float)
    d = d[np.isfinite(d).all(axis=1)]
    n, k = d.shape
    if n < 3:
        return np.nan
    gm = d.mean()
    msr = k * ((d.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((d.mean(axis=0) - gm) ** 2).sum() / (k - 1)
    sse = ((d - d.mean(axis=1, keepdims=True) - d.mean(axis=0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def run_one(path, gp, models, s, rate):
    raw = pd.read_csv(path, parse_dates=["timestamp"])
    step_t_abs = raw.loc[raw["annotation"] == 1, "timestamp"]
    raw = raw.rename(columns={"timestamp": "time"}).set_index("time")[["x", "y", "z"]]
    info = {}
    proc = gp.preprocess(raw, info, s, sample_rate=float(rate), verbose=False)
    # Some 25 Hz files have jittered stamps (gaps up to 70 ms) and actipy's resampling leaves isolated NaNs (one per
    # second in P08). With non-wear detection off, gaitquality does not impute them, and NaN windows break the static
    # filter, so fill gaps of up to 5 samples (167 ms) linearly and count them.
    n_nan = int(proc["x"].isna().sum())
    proc = proc.interpolate(limit=5, limit_direction="both")
    acc = proc[["x", "y", "z"]].to_numpy(float)
    if np.isnan(acc).any():
        raise ValueError(f"{path.name}: {int(np.isnan(acc[:, 0]).sum())} samples still missing after filling")
    t0 = proc.index[0]
    step_t = np.sort((step_t_abs - t0).dt.total_seconds().to_numpy())

    W, fs, dev = gp.WINDOW_SEC, gp.TARGET_FS, models["_device"]
    windows = gp._window_view(acc, W * fs, fs)                 # 10 s windows, 1 s stride
    n = len(windows)
    start = np.arange(n, dtype=float)                          # window k covers [k, k + 10) s
    ref_steps = np.searchsorted(step_t, start + W) - np.searchsorted(step_t, start)
    bouts = ref_bouts(step_t)
    dense = np.zeros(n, bool)
    for a, b in bouts:
        dense |= (start >= a) & (start + W <= b + 1.0)       # +1 s: the last strike ends a ~1 s step

    # detection: ElderNet's raw window classifier, every window (the static filter is part of detect_gait)
    det = gp.detect_gait(acc, models["gait_detection"], dev, s, info, verbose=False)

    # oracle: quality models on the dense windows
    out = pd.DataFrame({"window": np.arange(n), "start_s": start, "ref_steps": ref_steps, "dense": dense,
                        "pred_walking": det})
    if dense.any():
        idx = np.where(dense)[0]
        for name in ("step_count", "cadence", "gait_speed"):
            p = gp._predict(models[name], windows[idx], dev, int(s["batch_size"]))
            out.loc[idx, name] = p

    # end-to-end: the gaitquality pipeline after detection (merging, bouts, per-bout steps)
    seconds = gp.merge_bouts(gp.window_predictions_to_seconds(det, W), int(s["min_bout_duration_sec"]),
                             int(s["merge_gap_sec"]))
    eb = gp.find_bouts(seconds)
    _, bout_rows = gp.bout_features(acc, proc.index, eb, models, dev, s, verbose=False)
    e2e_steps = float(sum(r["total_steps"] for r in bout_rows))
    in_bouts = int(sum(((step_t >= a) & (step_t <= b)).sum() for a, b in bouts))
    part = dict(ref_steps_total=len(step_t), ref_steps_in_bouts=in_bouts,
                ref_walk_s=float(sum(b - a for a, b in bouts)),
                e2e_steps=e2e_steps, e2e_walk_s=float(seconds.sum()), n_windows=n,
                hours=len(acc) / fs / 3600, calib_ok=info.get("CalibOK"), filled_samples=n_nan)
    return out, part


def summarise(win, part, rate):
    # the max_mu the cadence head was loaded at (160 before gaitquality 0.2.0, 150 from it)
    mu = float(win["cadence_max_mu"].iloc[0]) if "cadence_max_mu" in win else 160.0
    L = [f"ElderNet on OxWalk, wrist {rate} Hz, {part.participant.nunique()} participants; cadence head loaded at "
         f"max_mu {mu:.0f}"]
    lab = win[(win.ref_steps >= 10) | (win.ref_steps <= 2)].copy()
    lab["truth"] = (lab.ref_steps >= 10).astype(int)
    tp = ((lab.truth == 1) & (lab.pred_walking == 1)).sum(); fn = ((lab.truth == 1) & (lab.pred_walking == 0)).sum()
    fp = ((lab.truth == 0) & (lab.pred_walking == 1)).sum(); tn = ((lab.truth == 0) & (lab.pred_walking == 0)).sum()
    sens, spec, prec = tp / (tp + fn), tn / (tn + fp), tp / (tp + fp)
    L.append(f"\nDetection (10-s windows; walking = >=10 ref steps, not walking = <=2; {len(win) - len(lab)} ambiguous "
             f"of {len(win)} not scored), pooled:")
    L.append(f"  sensitivity {sens:.3f}  specificity {spec:.3f}  precision {prec:.3f}  F1 {2*prec*sens/(prec+sens):.3f}")
    per = lab.groupby("participant").apply(
        lambda d: pd.Series({"sens": ((d.truth == 1) & (d.pred_walking == 1)).sum() / max((d.truth == 1).sum(), 1),
                             "spec": ((d.truth == 0) & (d.pred_walking == 0)).sum() / max((d.truth == 0).sum(), 1)}),
        include_groups=False)
    L.append(f"  per participant: sensitivity median {per.sens.median():.3f} [IQR {per.sens.quantile(.25):.3f}-"
             f"{per.sens.quantile(.75):.3f}], specificity median {per.spec.median():.3f} "
             f"[{per.spec.quantile(.25):.3f}-{per.spec.quantile(.75):.3f}]")

    d = win[win.dense].copy()
    d["ref_cad"] = 6 * d.ref_steps
    L.append(f"\nOracle (ElderNet's quality models on {len(d)} windows inside reference bouts, "
             f"{d.participant.nunique()} participants):")
    for name, ref, unit in (("step_count", "ref_steps", "steps/10 s"), ("cadence", "ref_cad", "steps/min")):
        e = d[name] - d[ref]
        ps = d.assign(err=e.abs(), pe=(e.abs() / d[ref]) * 100).groupby("participant")[["err", "pe"]].mean()
        pm = d.groupby("participant")[[name, ref]].mean()
        L.append(f"  {name} ({unit}): window MAE {e.abs().mean():.2f}, bias {e.mean():+.2f}, MAPE {ps.pe.median():.1f}% "
                 f"(median of participants); participant-mean ICC(2,1) {icc21(pm[name], pm[ref]):.2f}")
    # the cadence head is max_mu * sigmoid(x): a prediction made at max_mu `mu` is exactly x * m / mu at max_mu m
    for m in (160, 150):
        cm = d.cadence * m / mu
        em = cm - d.ref_cad
        pem = (em.abs() / d.ref_cad * 100).groupby(d.participant).mean()
        L.append(f"  cadence at max_mu {m}: window MAE {em.abs().mean():.2f}, bias {em.mean():+.2f}, "
                 f"MAPE {pem.median():.1f}%")
    L.append(f"  cadence predictions >= {mu - 1:.0f} (ceiling {mu:.0f}): {(d.cadence >= mu - 1).mean()*100:.1f}% of "
             f"windows; reference cadence >= {mu:.0f}: {(d.ref_cad >= mu).mean()*100:.1f}%")
    L.append(f"  step_count predictions >= 24.5 (ceiling 25): {(d.step_count >= 24.5).mean()*100:.1f}%")

    p = part.copy()
    p["steps_pe"] = (p.e2e_steps - p.ref_steps_total) / p.ref_steps_total * 100
    p["walk_pe"] = (p.e2e_walk_s - p.ref_walk_s) / p.ref_walk_s.where(p.ref_walk_s > 0) * 100
    L.append("\nEnd-to-end (gaitquality output vs the whole annotated hour), per participant:")
    L.append(f"  total steps: MAPE {p.steps_pe.abs().median():.1f}% (median), mean signed {p.steps_pe.mean():+.1f}%, "
             f"ICC(2,1) {icc21(p.e2e_steps, p.ref_steps_total):.2f}; annotated {p.ref_steps_total.sum():.0f}, "
             f"ElderNet {p.e2e_steps.sum():.0f}")
    if "ref_steps_in_bouts" in p:
        q = (p.e2e_steps - p.ref_steps_in_bouts) / p.ref_steps_in_bouts.where(p.ref_steps_in_bouts > 0) * 100
        L.append(f"  total steps vs annotated steps inside reference bouts >= 10 s (gaitquality counts only bouts "
                 f">= 10 s): median signed {q.median():+.1f}%, MAPE {q.abs().median():.1f}%; "
                 f"{p.ref_steps_in_bouts.sum() / p.ref_steps_total.sum() * 100:.0f}% of annotated steps are in such bouts")
    L.append(f"  walking time vs reference bouts (strikes <=2 s apart, >=10 s): median signed {p.walk_pe.median():+.1f}%")
    return "\n".join(x for x in L if x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=int, default=100, choices=[100, 25])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--pipeline", required=True, help="gaitquality's inst/python")
    ap.add_argument("--out", default=str(ROOT / "analysis/cache/eldernet_oxwalk"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-static-filter", action="store_true",
                    help="turn off the Otsu static-window filter (filter_static_windows); outputs get a _nofilter suffix")
    a = ap.parse_args()
    sys.path.insert(0, a.pipeline)
    import gaitquality_pipeline as gp
    import torch
    torch.set_num_threads(a.threads)
    s = gp.settings_for("dlgi", detect_nonwear=False, drop_first_last_days=False,
                        filter_static_windows=not a.no_static_filter)
    tag = f"{a.rate}_nofilter" if a.no_static_filter else f"{a.rate}"
    models = gp.load_models(a.weights, device="cpu", cadence_max_mu=s["cadence_max_mu"], verbose=False)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted((OX / f"Wrist_{a.rate}Hz").glob("P*_wrist*.csv"))
    wins, parts = [], []
    for f in files:
        pid = f.name.split("_")[0]
        w, p = run_one(f, gp, models, s, a.rate)
        w.insert(0, "participant", pid); wins.append(w); parts.append(dict(participant=pid, **p))
        print(f"{pid}: {p['ref_steps_total']} annotated steps, ElderNet {p['e2e_steps']:.0f}; "
              f"walking {p['ref_walk_s']:.0f} s ref vs {p['e2e_walk_s']:.0f} s", flush=True)
    win, part = pd.concat(wins, ignore_index=True), pd.DataFrame(parts)
    win["cadence_max_mu"] = s["cadence_max_mu"]
    win.to_csv(out / f"windows_{tag}.csv.gz", index=False)
    part.to_csv(out / f"participants_{tag}.csv", index=False)
    txt = summarise(win, part, tag)
    (out / f"summary_{tag}.txt").write_text(txt + "\n")
    print("\n" + txt)


if __name__ == "__main__":
    main()
