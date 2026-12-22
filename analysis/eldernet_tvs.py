"""ElderNet (gaitquality package, "dlgi" settings) on Mobilise-D TVS, from the reduced data of
scripts/reduce_mobilised_tvs.py: free living vs the INDIP reference and lab trials vs optical motion capture.

  python analysis/eldernet_tvs.py --tvs data/tvs --weights <ElderNet .pt dir> --pipeline <gaitquality>/inst/python \
      --out analysis/cache/eldernet_tvs --task 7          # one participant (default: SLURM_ARRAY_TASK_ID)
  python analysis/eldernet_tvs.py --tvs data/tvs --out analysis/cache/eldernet_tvs --summarise

CAVEAT: ElderNet was fine-tuned on Mobilise-D TVS free-living data with a 70/10/20 split by participant; the paper does
not list its 18 test participants, so most participants here were in training. These are best-case (in-sample)
numbers, not independent validation; the lab trials and the cohort breakdown are still informative.

Each unit (free-living recording, lab test/trial) is preprocessed by gaitquality's own preprocess() (quality control,
gravity calibration, resampling to 30 Hz; non-wear detection and edge-day trimming off) and cut into ElderNet's 10-s
windows with a 1-s stride. Per window, from the reference:
  ref_steps        initial contacts (steps) in the window, ContinuousWalkingPeriod level
  ref_speed, ref_stride_length, ref_cadence   from reference strides whose midpoint is in the window (mean speed,
                   mean length, 120 / mean stride time)
  coverage         fraction of the window inside reference walking bouts
  dense            free living: the window lies inside one INDIP bout (+1 s); lab: coverage >= 0.8 (lab walks are short)
Scored:
  detection        free living only: ElderNet's raw window predictions, static filter on and off, vs
                   walking (ref_steps >= 10) / not walking (ref_steps <= 2); only units that have INDIP bouts
  oracle           the quality heads on dense windows: steps, cadence (vs 120 / mean stride time; free living also vs
                   6 x ref_steps as on OxWalk; each also at max_mu 150 = x150/160),
                   gait speed and stride length vs the reference strides
  end-to-end       free living: gaitquality's bouts (filter on and off): total steps and walking time per participant,
                   participant medians of bout speed / cadence / stride length vs INDIP bouts >= 10 s, and each
                   ElderNet bout vs the INDIP strides inside it
  lab references   INDIP vs Stereophoto for the same lab bouts (how good is the free-living reference)
Per participant: <out>/per_participant/<cohort>_<id>_{fl_windows,fl_bouts,lab_windows,lab_ref}.csv.gz and
<cohort>_<id>.json (written last; a rerun skips finished participants). --summarise writes summary.txt and
participants.csv.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COHORTS = ["CHF", "COPD", "HA", "MS", "PD", "PFF"]
CWP = "ContinuousWalkingPeriod"


# ---------------------------------------------------------------------------------------------------------------------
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


def participants(tvs):
    return [(c, p.name) for c in COHORTS if (tvs / c).is_dir()
            for p in sorted((tvs / c).iterdir()) if (p / "info.csv").exists()]


def read(p):
    try:
        return pd.read_csv(p)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def session(d):
    """wrist, wb, strides, ics of one session folder (empty frames when absent)."""
    return {k: read(d / f"{k}.csv.gz") for k in ("wrist", "wb", "strides", "ics")}


def pick(df, unit, system, level=CWP):
    if df.empty:
        return df
    return df[(df.unit == unit) & (df.system == system) & (df.level == level)]


def preprocess_unit(gp, s, w):
    raw = pd.DataFrame({"x": w.x.to_numpy(), "y": w.y.to_numpy(), "z": w.z.to_numpy()},
                       index=pd.to_datetime(w.time_s.to_numpy(), unit="s"))
    raw.index.name = "time"
    info = {}
    proc = gp.preprocess(raw, info, s, sample_rate=100.0, verbose=False)
    if proc is None or len(proc) < gp.TARGET_FS * gp.WINDOW_SEC:
        return None, info, 0
    n_nan = int(proc["x"].isna().sum())
    proc = proc.interpolate(limit=5, limit_direction="both")    # see analysis/eldernet_oxwalk.py
    if proc[["x", "y", "z"]].isna().any().any():
        proc = proc.fillna(0.0)                                  # long gaps: rare; counted in filled_samples
    return proc, info, n_nan


def window_reference(start, W, wb, strides, ics):
    """Per-window reference from one system's ContinuousWalkingPeriod bouts, strides and initial contacts."""
    n = len(start)
    t = np.sort(ics.time_s.to_numpy()) if len(ics) else np.array([])
    ref_steps = np.searchsorted(t, start + W) - np.searchsorted(t, start)
    cover = np.zeros(n)
    dense = np.zeros(n, bool)
    for a, b in zip(wb.start_s.to_numpy(), wb.end_s.to_numpy()):
        cover += np.clip(np.minimum(start + W, b) - np.maximum(start, a), 0, None)
        dense |= (start >= a) & (start + W <= b + 1.0)
    speed, length, cad = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    if len(strides):
        mid = ((strides.ic_start_s + strides.ic_end_s) / 2).to_numpy()
        o = np.argsort(mid)
        mid, sp, ln = mid[o], strides.speed.to_numpy()[o], strides.length.to_numpy()[o]
        du = strides.duration.to_numpy()[o]
        lo, hi = np.searchsorted(mid, start), np.searchsorted(mid, start + W)
        for i in np.where(hi > lo)[0]:
            speed[i] = np.nanmean(sp[lo[i]:hi[i]])
            length[i] = np.nanmean(ln[lo[i]:hi[i]])
            cad[i] = 120 / np.nanmean(du[lo[i]:hi[i]])       # steps/min from stride time (2 steps per stride)
    return dict(ref_steps=ref_steps, coverage=np.minimum(cover / W, 1.0), dense=dense,
                ref_speed=speed, ref_stride_length=length, ref_cadence=cad)


HEADS = {"step_count": "step_count", "cadence": "cadence", "gait_speed": "gait_speed", "gait_length": "stride_length"}


def oracle(gp, models, s, windows, idx, out):
    for head, col in HEADS.items():
        out[f"pred_{col}"] = np.nan
        if len(idx):
            out.loc[idx, f"pred_{col}"] = gp._predict(models[head], windows[idx], models["_device"],
                                                      int(s["batch_size"]))


# ---------------------------------------------------------------------------------------------------------------------
def run_free_living(gp, models, s_on, s_off, ses):
    W, fs, dev = gp.WINDOW_SEC, gp.TARGET_FS, models["_device"]
    wrist, wb = ses["wrist"], ses["wb"]
    win_rows, bout_rows, stats = [], [], dict(fl_units_scored=0, fl_filled_samples=0)
    e2e = {"on": dict(steps=0.0, walk_s=0.0), "off": dict(steps=0.0, walk_s=0.0)}
    pbouts = {"on": [], "off": []}
    for unit, w in wrist.groupby("unit", sort=False):
        uwb = pick(wb, unit, "INDIP")
        if uwb.empty:
            continue                                   # no INDIP bouts: detection cannot be scored here
        proc, info, n_nan = preprocess_unit(gp, s_off, w)
        if proc is None:
            continue
        stats["fl_units_scored"] += 1
        stats["fl_filled_samples"] += n_nan
        stats.setdefault("fl_calib_ok", []).append(int(info.get("CalibOK", 0)))
        acc = proc[["x", "y", "z"]].to_numpy(float)
        t0 = proc.index[0].value / 1e9
        windows = gp._window_view(acc, W * fs, fs)
        start = t0 + np.arange(len(windows), dtype=float)
        ref = window_reference(start, W, uwb, pick(ses["strides"], unit, "INDIP"), pick(ses["ics"], unit, "INDIP"))
        out = pd.DataFrame(dict(unit=unit, start_s=start, **ref))
        info_on = {}
        det = {"on": gp.detect_gait(acc, models["gait_detection"], dev, s_on, info_on, verbose=False),
               "off": gp.detect_gait(acc, models["gait_detection"], dev, s_off, {}, verbose=False)}
        out["pred_walking"], out["pred_walking_nofilter"] = det["on"], det["off"]
        stats.setdefault("fl_static_threshold", []).append(info_on.get("StaticVarianceThreshold", np.nan))
        oracle(gp, models, s_off, windows, np.where(out.dense.to_numpy())[0], out)
        win_rows.append(out)

        strides = pick(ses["strides"], unit, "INDIP")
        smid = ((strides.ic_start_s + strides.ic_end_s) / 2).to_numpy() if len(strides) else np.array([])
        for f in ("on", "off"):
            sec = gp.merge_bouts(gp.window_predictions_to_seconds(det[f], W), int(s_on["min_bout_duration_sec"]),
                                 int(s_on["merge_gap_sec"]))
            _, rows = gp.bout_features(acc, proc.index, gp.find_bouts(sec), models, dev, s_on, verbose=False)
            e2e[f]["steps"] += float(sum(r["total_steps"] for r in rows))
            e2e[f]["walk_s"] += float(sec.sum())
            for r in rows:
                a, b = r["start_time"].value / 1e9, r["end_time"].value / 1e9
                inb = (smid >= a) & (smid <= b)
                cov = float(np.clip(np.minimum(uwb.end_s, b) - np.maximum(uwb.start_s, a), 0, None).sum())
                row = dict(unit=unit, filter=f, bout_id=r["bout_id"], start_s=a, end_s=b, duration_s=r["duration_sec"],
                           total_steps=r["total_steps"], speed=r["speed"], cadence=r["cadence"],
                           stride_length=r["gait_length"], ref_coverage=cov / max(b - a, 1e-9),
                           ref_n_strides=int(inb.sum()),
                           ref_speed=float(strides.speed[inb].mean()) if inb.any() else np.nan,
                           ref_stride_length=float(strides.length[inb].mean()) if inb.any() else np.nan,
                           ref_cadence=float(120 / strides.duration[inb].mean()) if inb.any() else np.nan)
                bout_rows.append(row)
                pbouts[f].append(row)
    if not win_rows:
        return None, None, stats
    ics = ses["ics"][(ses["ics"].system == "INDIP") & (ses["ics"].level == CWP)] if len(ses["ics"]) else ses["ics"]
    wbi = wb[(wb.system == "INDIP") & (wb.level == CWP)]
    scored = set(pd.concat(win_rows).unit)
    wbi, ics = wbi[wbi.unit.isin(scored)], ics[ics.unit.isin(scored)]
    long = wbi[wbi.duration >= 10]
    in_long = sum(((ics.unit == u) & (ics.time_s >= a) & (ics.time_s <= b)).sum()
                  for u, a, b in zip(long.unit, long.start_s, long.end_s))
    wmed = lambda col: float(np.average(long[col], weights=long.duration)) if len(long) else np.nan  # noqa: E731
    stats.update(ref_steps_total=int(len(ics)), ref_steps_in_bouts10=int(in_long),
                 ref_walk_s=float(wbi.duration.sum()), ref_walk10_s=float(long.duration.sum()),
                 ref_n_bouts10=int(len(long)), ref_speed=wmed("walking_speed"), ref_cadence=wmed("cadence"),
                 ref_stride_length=wmed("stride_length"))
    for f in ("on", "off"):
        b = pd.DataFrame(pbouts[f])
        sfx = "" if f == "on" else "_nofilter"
        stats[f"e2e_steps{sfx}"] = e2e[f]["steps"]
        stats[f"e2e_walk_s{sfx}"] = e2e[f]["walk_s"]
        stats[f"e2e_n_bouts{sfx}"] = int(len(b))
        for col in ("speed", "cadence", "stride_length"):
            stats[f"e2e_{col}{sfx}"] = (float(np.average(b[col], weights=b.duration_s)) if len(b) else np.nan)
    for k in ("fl_calib_ok", "fl_static_threshold"):
        stats[k] = float(np.nanmedian(stats[k])) if k in stats else np.nan
    return pd.concat(win_rows, ignore_index=True), pd.DataFrame(bout_rows), stats


def run_lab(gp, models, s_off, ses):
    W, fs, dev = gp.WINDOW_SEC, gp.TARGET_FS, models["_device"]
    rows, refrows, stats = [], [], dict(lab_units=0, lab_units_scored=0)
    for unit, w in ses["wrist"].groupby("unit", sort=False):
        stats["lab_units"] += 1
        swb = pick(ses["wb"], unit, "Stereophoto")
        iwb = pick(ses["wb"], unit, "INDIP")
        for _, b in swb.iterrows():                   # INDIP vs Stereophoto for the same bout (largest overlap)
            if iwb.empty:
                break
            ov = np.clip(np.minimum(iwb.end_s, b.end_s) - np.maximum(iwb.start_s, b.start_s), 0, None)
            j = int(np.argmax(ov.to_numpy()))
            if ov.iloc[j] <= 0:
                continue
            m = iwb.iloc[j]
            refrows.append(dict(unit=unit, test=unit.split("_")[0], duration=b.duration,
                                stereo_speed=b.walking_speed, indip_speed=m.walking_speed,
                                stereo_stride_length=b.stride_length, indip_stride_length=m.stride_length,
                                stereo_cadence=b.cadence, indip_cadence=m.cadence))
        if swb.empty:
            continue
        proc, info, _ = preprocess_unit(gp, s_off, w)
        if proc is None:
            continue                                   # trial shorter than one 10-s window
        stats["lab_units_scored"] += 1
        acc = proc[["x", "y", "z"]].to_numpy(float)
        t0 = proc.index[0].value / 1e9
        windows = gp._window_view(acc, W * fs, fs)
        start = t0 + np.arange(len(windows), dtype=float)
        ref = window_reference(start, W, swb, pick(ses["strides"], unit, "Stereophoto"),
                               pick(ses["ics"], unit, "Stereophoto"))
        out = pd.DataFrame(dict(unit=unit, test=unit.split("_")[0], start_s=start, **ref))
        out["dense"] = out.coverage >= 0.8
        out["pred_walking"] = gp.detect_gait(acc, models["gait_detection"], dev, s_off, {}, verbose=False)
        oracle(gp, models, s_off, windows, np.where(out.dense.to_numpy())[0], out)
        rows.append(out)
    return (pd.concat(rows, ignore_index=True) if rows else None), pd.DataFrame(refrows), stats


def run_participant(a, cohort, pid):
    sys.path.insert(0, a.pipeline)
    import gaitquality_pipeline as gp
    import torch
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", a.threads))
    torch.set_num_threads(n)
    s_on = gp.settings_for("dlgi", detect_nonwear=False, drop_first_last_days=False, filter_static_windows=True)
    s_off = dict(s_on, filter_static_windows=False)
    models = gp.load_models(a.weights, device="cpu", cadence_max_mu=s_on["cadence_max_mu"], verbose=False)
    pp = a.out / "per_participant"
    pp.mkdir(parents=True, exist_ok=True)
    key = f"{cohort}_{pid}"
    d = a.tvs / cohort / pid
    info = pd.read_csv(d / "info.csv").iloc[0].to_dict()
    res = dict(cohort=cohort, id=pid, handedness=info.get("handedness"), wrist=info.get("wrist"),
               height_cm=info.get("height_cm"), threads=n, cadence_max_mu=s_on["cadence_max_mu"])
    fl = session(d / "free_living")
    if not fl["wrist"].empty:
        w, b, st = run_free_living(gp, models, s_on, s_off, fl)
        res.update(st)
        if w is not None:
            w.to_csv(pp / f"{key}_fl_windows.csv.gz", index=False)
            b.to_csv(pp / f"{key}_fl_bouts.csv.gz", index=False)
    lab = session(d / "lab")
    if not lab["wrist"].empty:
        w, r, st = run_lab(gp, models, s_off, lab)
        res.update(st)
        if w is not None:
            w.to_csv(pp / f"{key}_lab_windows.csv.gz", index=False)
        r.to_csv(pp / f"{key}_lab_ref.csv.gz", index=False)
    clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else
                 (v.item() if hasattr(v, "item") else v)) for k, v in res.items()}
    (pp / f"{key}.json").write_text(json.dumps(clean, indent=1))
    print(json.dumps(clean), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def agree(pred, ref, label, unit, scale=1.0):
    e = (pred - ref) * scale
    ok = np.isfinite(e)
    if ok.sum() == 0:
        return f"  {label}: no windows"
    pe = (e[ok].abs() / (ref[ok].abs() * scale) * 100)
    return (f"  {label} ({unit}): n {ok.sum()}, MAE {e[ok].abs().mean():.3g}, bias {e[ok].mean():+.3g}, "
            f"MAPE {pe.median():.1f}% (median), ICC(2,1) {icc21(pred[ok], ref[ok]):.2f}")


def detection(df, col):
    lab = df[(df.ref_steps >= 10) | (df.ref_steps <= 2)]
    t, p = lab.ref_steps >= 10, lab[col] == 1
    tp, fn, fp, tn = (t & p).sum(), (t & ~p).sum(), (~t & p).sum(), (~t & ~p).sum()
    sens, spec, prec = tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-9)
    return sens, spec, prec, f1, len(df) - len(lab)


def oracle_lines(d, L, mu, steps_cadence=False):
    # the cadence head is max_mu * sigmoid(z): a prediction made at max_mu `mu` is exactly x * m / mu at max_mu m
    for m in (160, 150):
        L.append(agree(d.pred_cadence * m / mu, d.ref_cadence, f"cadence (ref: 120 / stride time), max_mu {m}",
                       "steps/min"))
    if steps_cadence:
        rc = 6 * d.ref_steps.astype(float)
        for m in (160, 150):
            L.append(agree(d.pred_cadence * m / mu, rc, f"cadence (ref: 6 x steps in window, as OxWalk), max_mu {m}",
                           "steps/min"))
    L.append(agree(d.pred_step_count, d.ref_steps.astype(float), "step_count", "steps/10 s"))
    L.append(agree(d.pred_gait_speed, d.ref_speed, "gait speed", "m/s"))
    L.append(agree(d.pred_stride_length, d.ref_stride_length, "stride length", "m"))


def summarise(a):
    pp = a.out / "per_participant"
    js = [json.loads(p.read_text()) for p in sorted(pp.glob("*.json"))]
    part = pd.DataFrame(js)
    part.to_csv(a.out / "participants.csv", index=False)
    # the max_mu the cadence head was loaded at (160 before gaitquality 0.2.0, 150 from it)
    mus = part["cadence_max_mu"].dropna().unique() if "cadence_max_mu" in part else []
    if len(mus) != 1:
        raise SystemExit(f"expected one cadence_max_mu across participants, found {list(mus)}")
    mu = float(mus[0])
    cat = lambda pat: pd.concat([pd.read_csv(p).assign(cohort=p.name.split("_")[0], id=p.name.split("_")[1])  # noqa
                                 for p in sorted(pp.glob(pat))], ignore_index=True) if list(pp.glob(pat)) else None
    flw, flb, labw, labr = cat("*_fl_windows.csv.gz"), cat("*_fl_bouts.csv.gz"), cat("*_lab_windows.csv.gz"), \
        cat("*_lab_ref.csv.gz")
    L = [f"ElderNet (dlgi settings) on Mobilise-D TVS: {len(part)} participants processed; cadence head loaded at "
         f"max_mu {mu:.0f} (end-to-end and bout cadence are at that value; window cadence is shown at 160 and 150)",
         "CAVEAT: most participants were in ElderNet's training data (the paper's test split is not published); "
         "treat these as in-sample, best-case numbers.", ""]
    if flw is not None:
        L.append(f"FREE LIVING vs INDIP: {flw.id.nunique()} participants, {len(flw)} windows")
        for col, name in (("pred_walking", "static filter on (dlgi)"), ("pred_walking_nofilter", "static filter off")):
            se, sp, pr, f1, amb = detection(flw, col)
            L.append(f"  detection, {name}: sensitivity {se:.3f}, specificity {sp:.3f}, precision {pr:.3f}, "
                     f"F1 {f1:.3f} ({amb} ambiguous windows not scored)")
            per = flw.groupby(["cohort", "id"]).apply(lambda g: detection(g, col)[0], include_groups=False)
            L.append(f"    per-participant sensitivity median {per.median():.3f} [IQR {per.quantile(.25):.3f}-"
                     f"{per.quantile(.75):.3f}], minimum {per.min():.3f}")
        d = flw[flw.dense]
        L.append(f"Oracle, windows inside INDIP bouts ({len(d)} windows, {d.id.nunique()} participants):")
        oracle_lines(d, L, mu, steps_cadence=True)
        L.append("  by cohort (gait speed MAE m/s | cadence MAE at 160 / 150 | step_count MAE):")
        for c, g in d.groupby("cohort"):
            rc = g.ref_cadence
            L.append(f"    {c:5s} n {g.id.nunique():3d}: {(g.pred_gait_speed - g.ref_speed).abs().mean():.3f} | "
                     f"{(g.pred_cadence * 160 / mu - rc).abs().mean():.2f} / {(g.pred_cadence * 150 / mu - rc).abs().mean():.2f}"
                     f" | {(g.pred_step_count - g.ref_steps).abs().mean():.2f}")
        p = part.dropna(subset=["ref_steps_total"])
        L.append(f"End-to-end per participant ({len(p)}), gaitquality bouts vs INDIP:")
        for sfx, name in (("", "filter on"), ("_nofilter", "filter off")):
            st = (p[f"e2e_steps{sfx}"] - p.ref_steps_in_bouts10) / p.ref_steps_in_bouts10.where(p.ref_steps_in_bouts10 > 0)
            sa = (p[f"e2e_steps{sfx}"] - p.ref_steps_total) / p.ref_steps_total.where(p.ref_steps_total > 0)
            wt = (p[f"e2e_walk_s{sfx}"] - p.ref_walk10_s) / p.ref_walk10_s.where(p.ref_walk10_s > 0)
            L.append(f"  {name}: steps vs steps in INDIP bouts >= 10 s: median signed {st.median()*100:+.1f}%, MAPE "
                     f"{st.abs().median()*100:.1f}%, ICC {icc21(p[f'e2e_steps{sfx}'], p.ref_steps_in_bouts10):.2f}; "
                     f"vs all INDIP steps: median signed {sa.median()*100:+.1f}%; walking time vs INDIP bouts >= 10 s:"
                     f" median signed {wt.median()*100:+.1f}%")
            for col, unit in (("speed", "m/s"), ("cadence", "steps/min"), ("stride_length", "m")):
                L.append("  " + agree(p[f"e2e_{col}{sfx}"], p[f"ref_{col}"], f"participant {col}" + (f" (max_mu {mu:.0f})" if col == "cadence" else ""), unit).strip())
        if flb is not None:
            b = flb[(flb["filter"] == "on") & (flb.ref_coverage >= 0.8) & (flb.ref_n_strides >= 5)]
            L.append(f"Bout level (ElderNet bouts, filter on, >= 80% inside INDIP bouts, >= 5 INDIP strides; "
                     f"{len(b)} bouts):")
            for col, unit in (("speed", "m/s"), ("cadence", "steps/min"), ("stride_length", "m")):
                L.append(agree(b[col], b[f"ref_{col}"], col + (f" (max_mu {mu:.0f})" if col == "cadence" else ""),
                               unit))
        L.append("")
    if labw is not None:
        d = labw[labw.dense]
        L.append(f"LAB vs Stereophoto (optical motion capture): {labw.id.nunique()} participants, {len(labw)} windows "
                 f"in {part.lab_units_scored.sum():.0f} trials >= 10 s; {len(d)} windows >= 80% inside walking bouts")
        oracle_lines(d, L, mu)
        L.append("  windows scored per test: " + ", ".join(f"{k} {v}" for k, v in d.test.value_counts().sort_index()
                                                          .items()))
        r = d.dropna(subset=["ref_speed", "pred_gait_speed"])
        slopes = [np.polyfit(g.ref_speed, g.pred_gait_speed, 1)[0] for _, g in r.groupby("id")
                  if len(g) >= 5 and g.ref_speed.std() > 0.1]
        if slopes:
            L.append(f"  within-person speed tracking (participants with >= 5 windows and speed SD > 0.1 m/s, "
                     f"n {len(slopes)}): slope of predicted on reference median {np.median(slopes):.2f} "
                     f"[IQR {np.quantile(slopes, .25):.2f}-{np.quantile(slopes, .75):.2f}] (1 = tracks fully)")
    if labr is not None and len(labr):
        L.append(f"Lab reference check, INDIP vs Stereophoto on the same bouts ({len(labr)} bouts):")
        for col, unit in (("speed", "m/s"), ("stride_length", "m"), ("cadence", "steps/min")):
            L.append(agree(labr[f"indip_{col}"], labr[f"stereo_{col}"], f"INDIP {col}", unit))
    txt = "\n".join(L)
    (a.out / "summary.txt").write_text(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tvs", type=Path, default=ROOT / "data/tvs")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/cache/eldernet_tvs")
    ap.add_argument("--weights")
    ap.add_argument("--pipeline", help="gaitquality's inst/python")
    ap.add_argument("--task", type=int, help="1-based participant index (default SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ps = participants(a.tvs)
    if a.list:
        for i, (c, p) in enumerate(ps, 1):
            print(i, c, p)
        print(f"{len(ps)} participants")
        return
    if a.summarise:
        summarise(a)
        return
    if not (a.weights and a.pipeline):
        raise SystemExit("--weights and --pipeline are needed to run ElderNet")
    task = a.task or int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    if not 1 <= task <= len(ps):
        raise SystemExit(f"task {task} outside 1..{len(ps)}")
    c, p = ps[task - 1]
    if (a.out / "per_participant" / f"{c}_{p}.json").exists() and not a.force:
        print(f"{c} {p}: already done")
        return
    run_participant(a, c, p)


if __name__ == "__main__":
    main()
