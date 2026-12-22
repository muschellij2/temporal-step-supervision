"""ElderNet (gaitquality, "dlgi" settings) on Mobilise-D TVS, scored exactly like analysis/tvs_eval.py so it sits in the
same tables as the U-Nets and stepcount (tier D of docs/free_living_benchmark.md). Writes into tvs_eval's per_participant
directory: <cohort>_<id>_eldernet_{units,bouts}.csv.gz, <cohort>_<id>_eldernet_epochs.npz and, last,
<cohort>_<id>_eldernet_done.json (a rerun skips finished participants).

  python analysis/eldernet_tvs_eval.py --weights <ElderNet .pt dir> --pipeline <gaitquality>/inst/python --task 7
  sbatch analysis/eldernet_tvs_eval.sh            # all 108, then: python analysis/tvs_eval.py --summarise

ElderNet gives a step count per 10-s window (1-s stride), not step times, so each arm is turned into a step RATE per
second and its mass is integrated over the same spans tvs_eval uses (CWP bouts padded by 0.5 s; outside every bout).
There are no step events, so peaks_* equal mass_* and plv is missing.
  eldernet          gaitquality end to end: detected windows -> seconds -> bouts (merge gap 3 s, >= 10 s) -> per bout
                    round(median(round(step_count) / 10) * duration), as gaitquality's bout_features, spread evenly
                    over the bout. Steps outside bouts >= 10 s are not counted, by design.
  eldernet_windows  no bout rule: second s gets the mean of round(step_count) / 10 over the DETECTED windows
                    covering it (0 if none). Separates detection + counting from gaitquality's 10-s bout rule.
step_count is predicted here for every window. The window files of analysis/eldernet_tvs.py carry it only for windows
inside INDIP bouts, so they cannot be summed for counting: on CHF_2079, 16 of gaitquality's 32 bouts (253 of its 1138
steps) have no counted window there.
Free living uses the dlgi static-window filter (Otsu threshold over the recording); lab trials are too short for
the threshold, so the filter is off there (as in analysis/eldernet_tvs.py).

CAVEAT: ElderNet was fine-tuned on TVS free living (test split not published): in_training_tvs_lab is set True so it
is flagged with the other not-independent rows, and the summary must report it separately.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from eldernet_tvs import preprocess_unit  # noqa: E402
from tvs_eval import CWP, FS_IN, PAD_S, inside, participants, read  # noqa: E402

ARMS = ("eldernet", "eldernet_windows")
FINE = 10                                  # rate grid, Hz: bout edges to 0.1 s


def rates(gp, models, s, acc):
    """Per-second step rate (steps/s) of each arm, and the number of seconds."""
    W, fs, dev = gp.WINDOW_SEC, gp.TARGET_FS, models["_device"]
    windows = gp._window_view(acc, W * fs, fs)
    n_win = len(windows)
    n_sec = int(len(acc) // fs)
    det = gp.detect_gait(acc, models["gait_detection"], dev, s, {}, verbose=False)
    steps = np.zeros(n_win)
    if n_win:
        steps = np.round(gp._predict(models["step_count"], windows, dev, int(s["batch_size"])))
    # windows only: mean over the DETECTED windows covering each second (window k covers seconds k .. k + W - 1);
    # dividing by every covering window would dilute each bout edge by its undetected neighbours
    num, den = np.zeros(n_sec), np.zeros(n_sec)
    for k in range(n_win):
        num[k:k + W] += det[k] * steps[k] / W
        den[k:k + W] += det[k]
    r_win = np.divide(num, den, out=np.zeros(n_sec), where=den > 0)
    # end to end: gaitquality's bouts; its windows in a bout are the global windows starting at start .. end - W
    sec = gp.merge_bouts(gp.window_predictions_to_seconds(det, W), int(s["min_bout_duration_sec"]),
                         int(s["merge_gap_sec"]))
    r_e2e = np.zeros(n_sec)
    n_bouts = 0
    for b in gp.find_bouts(sec):
        a, e = b["start_sec"], min(b["end_sec"], n_sec)
        k = np.arange(a, e - W + 1)
        k = k[k < n_win]
        if e - a < W or len(k) == 0:
            continue                                 # bout_features skips these too
        total = np.round(np.median(steps[k] / W) * (e - a))
        r_e2e[a:e] = total / (e - a)
        n_bouts += 1
    return {"eldernet": r_e2e, "eldernet_windows": r_win}, n_sec, dict(n_windows=n_win, n_bouts=n_bouts,
                                                                        detected_s=float(sec.sum()))


def score_unit(gp, models, s, session, unit, w, wb, ics, epochs):
    proc, info, n_nan = preprocess_unit(gp, s, w)
    if proc is None:
        return [], [], None
    acc = proc[["x", "y", "z"]].to_numpy(float)
    t0 = proc.index[0].value / 1e9
    r, n_sec, st = rates(gp, models, s, acc)
    dur = len(acc) / gp.TARGET_FS
    tm = t0 + (np.arange(n_sec * FINE) + 0.5) / FINE             # fine grid, rate / FINE steps per point
    p = {k: np.repeat(v, FINE) / FINE for k, v in r.items()}
    esec = t0 + np.arange(n_sec)
    ep = {"t0": np.asarray(t0)}
    units, bouts = [], []
    systems = sorted(wb.system.unique()) if len(wb) else []
    for sysn in systems:
        cw = wb[(wb.system == sysn) & (wb.level == CWP)].sort_values("start_s")
        anyb = wb[wb.system == sysn]
        spans, any_spans = list(zip(cw.start_s, cw.end_s)), list(zip(anyb.start_s, anyb.end_s))
        ic_t = np.sort(ics[(ics.system == sysn) & (ics.level == CWP)].time_s.to_numpy(float)) if len(ics) else \
            np.array([])
        cov = np.zeros(n_sec)
        for a, b in spans:
            lo, hi = int(max(0, np.floor(a - t0))), int(min(n_sec, np.ceil(b - t0)))
            for k in range(lo, hi):
                cov[k] += max(0.0, min(b, esec[k] + 1) - max(a, esec[k]))
        ep[f"{sysn}|cov"] = cov.astype(np.float16)
        ep[f"{sysn}|any"] = inside(esec + 0.5, any_spans, pad=2.0)
        ep[f"{sysn}|ref_steps"] = np.histogram(ic_t - t0, np.arange(n_sec + 1))[0].astype(np.int16)
        m_in, m_any = inside(tm, spans), inside(tm, any_spans)
        for name, pp in p.items():
            mi, mo = float(pp[m_in].sum()), float(pp[~m_any].sum())
            units.append(dict(session=session, unit=unit, system=sysn, model=name, in_training_tvs_lab=True,
                              duration_s=dur, n_gaps=0, max_gap_s=0.0, bout_s=float(cw.duration.sum()),
                              ref_steps=len(ic_t), mass_in=mi, mass_out=mo, mass_all=float(pp.sum()),
                              peaks_in=mi, peaks_out=mo, out_s=float((~m_any).sum() / FINE),
                              filled_samples=n_nan, static_filter=bool(s["filter_static_windows"]), **st))
            if sysn == systems[0]:
                ep[f"mass|{name}"] = r[name].astype(np.float16)
            for b in cw.itertuples():
                mb = float(pp[inside(tm, [(b.start_s, b.end_s)])].sum())
                kb = ic_t[(ic_t >= b.start_s - 0.01) & (ic_t <= b.end_s + 0.01)]
                bouts.append(dict(session=session, unit=unit, system=sysn, wb=b.wb, start_s=b.start_s,
                                  duration=b.duration, ref_steps=len(kb), ref_cadence=b.cadence,
                                  ref_speed=b.walking_speed, ref_stride_length=b.stride_length, model=name,
                                  in_training_tvs_lab=True, mass=mb, peaks=mb, plv=np.nan))
    epochs[f"{session}|{unit}"] = ep
    return units, bouts, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tvs", type=Path, default=ROOT / "data/tvs")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/cache/tvs_eval")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--pipeline", required=True, help="gaitquality's inst/python")
    ap.add_argument("--task", type=int, help="1-based participant index (default SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ps = participants(a.tvs)
    task = a.task or int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    cohort, pid = ps[task - 1]
    stem = a.out / "per_participant" / f"{cohort}_{pid}_eldernet"
    if Path(f"{stem}_done.json").exists() and not a.force:
        return print(f"{cohort} {pid}: done")
    stem.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, a.pipeline)
    import gaitquality_pipeline as gp
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", a.threads)))
    s_fl = gp.settings_for("dlgi", detect_nonwear=False, drop_first_last_days=False, filter_static_windows=True)
    s_lab = dict(s_fl, filter_static_windows=False)
    models = gp.load_models(a.weights, device="cpu", cadence_max_mu=s_fl["cadence_max_mu"], verbose=False)
    units, bouts, epochs = [], [], {}
    for session in ("free_living", "lab"):
        d = a.tvs / cohort / pid / session
        w = read(d / "wrist.csv.gz")
        if w.empty:
            continue
        wb, ics = read(d / "wb.csv.gz"), read(d / "ics.csv.gz")
        for unit, wu in w.groupby("unit", sort=False):
            wbu = wb[wb.unit == unit] if len(wb) else wb
            icu = ics[ics.unit == unit] if len(ics) else ics
            if wbu.empty or len(wu) < FS_IN * 12:          # at least one 10-s window after preprocessing
                continue
            u, b, st = score_unit(gp, models, s_fl if session == "free_living" else s_lab, session, unit, wu, wbu,
                                  icu, epochs)
            units += u
            bouts += b
            if st:
                print(f"  {cohort} {pid} {session} {unit}: {st['n_bouts']} ElderNet bouts", flush=True)
    for rows, name in ((units, "units"), (bouts, "bouts")):
        out = pd.DataFrame(rows)
        out.insert(0, "id", pid)
        out.insert(0, "cohort", cohort)
        out.to_csv(f"{stem}_{name}.csv.gz", index=False)
    np.savez_compressed(f"{stem}_epochs.npz", **{f"{k}|{kk}": v for k, ep in epochs.items() for kk, v in ep.items()})
    Path(f"{stem}_done.json").write_text(json.dumps(dict(cohort=cohort, id=pid, models=list(ARMS),
                                                         cadence_max_mu=s_fl["cadence_max_mu"])))
    print(f"{cohort} {pid}: {len(bouts)} bout rows, {len(units)} unit rows", flush=True)


if __name__ == "__main__":
    main()
