"""OxWearables stepcount (SSL and RF) on Mobilise-D TVS, scored exactly like analysis/tvs_eval.py so the tables can be
pooled (same per_participant directory; files <cohort>_<id>_stepcount_{units,bouts}.csv.gz, model = stepcount_ssl /
stepcount_rf). Step events are stepcount's own step times (predict_from_frame), so 'mass' and 'peaks' are both the
number of step times in the span.  Also writes <stem>_epochs.npz on the same 1 s grid as tvs_eval, so
stepcount appears in the walking-detection table rather than only in the counting tables.

Must run in the stepcount environment (python 3.9, stepcount 3.x) with PYTHONNOUSERSITE=1:
  ~/.conda/envs/stepcount/bin/python analysis/stepcount_tvs.py --task 7      (default SLURM_ARRAY_TASK_ID)
Like the stepcount CLI: SSL input is resampled to 30 Hz; RF runs at the native 100 Hz with sample_rate / window_len reset.
Neither model was trained on TVS.
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from tvs_eval import (CWP, FS_IN, PAD_S, REF_LEVELS, inside, merge_spans, participants, plv, read,  # noqa: E402
                      ref_epochs, uniform)

MODEL_FILES = {"ssl": "ssl-20230208.joblib.lzma", "rf": "20230713.joblib.lzma"}


def frame(t0, xyz, fs_out):
    t = np.arange(len(xyz)) / FS_IN
    if fs_out != FS_IN:
        grid = np.arange(0, t[-1], 1.0 / fs_out)
        xyz = np.column_stack([np.interp(grid, t, xyz[:, k]) for k in range(3)])
        t = grid
    idx = pd.Timestamp("2000-01-01") + pd.to_timedelta(t, unit="s")
    return pd.DataFrame(xyz, columns=["x", "y", "z"], index=pd.DatetimeIndex(idx, name="time"))


def step_times(model, mt, t0, xyz):
    fs = 30 if mt == "ssl" else int(FS_IN)
    model.sample_rate = fs
    model.window_len = int(np.ceil(fs * model.window_sec))
    model.wd.sample_rate = fs
    data = frame(t0, xyz, fs)
    _, _, ts = model.predict_from_frame(data)
    if len(ts) == 0:
        return np.array([])
    return t0 + (pd.DatetimeIndex(ts) - data.index[0]).total_seconds().to_numpy()


def main():
    import stepcount
    from stepcount.stepcount import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--tvs", type=pathlib.Path, default=ROOT / "data/tvs")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "analysis/cache/tvs_eval")
    ap.add_argument("--task", type=int)
    ap.add_argument("--types", nargs="+", default=["ssl", "rf"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ref_levels", choices=sorted(REF_LEVELS), default="cwp",
                    help="see analysis/tvs_eval.py; a cwp_micro run needs its own --out directory")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ps = participants(a.tvs)
    task = a.task or int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    cohort, pid = ps[task - 1]
    stem = a.out / "per_participant" / f"{cohort}_{pid}_stepcount"
    if pathlib.Path(f"{stem}_done.json").exists() and pathlib.Path(f"{stem}_epochs.npz").exists() and not a.force:
        return print(f"{cohort} {pid}: done")
    stem.parent.mkdir(parents=True, exist_ok=True)
    pkg = pathlib.Path(stepcount.__file__).parent
    models = {}
    for mt in a.types:
        m = load_model(pkg / MODEL_FILES[mt], mt, check_md5=False)
        m.verbose = m.wd.verbose = False
        if mt == "ssl":
            m.wd.device = a.device
        models[mt] = m
    levels = REF_LEVELS[a.ref_levels]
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
            if wbu.empty or len(wu) < FS_IN * 12:           # stepcount needs at least one 10 s window
                continue
            t0, xyz, n_gaps, max_gap = uniform(wu)
            dur = len(xyz) / FS_IN
            n_sec = int(np.ceil(dur))
            esec = t0 + np.arange(n_sec)
            ep = {"t0": np.asarray(t0)}
            for sysn in sorted(wbu.system.unique()):               # same 1 s grid as tvs_eval.score_unit
                cws = wbu[(wbu.system == sysn) & wbu.level.isin(levels)].sort_values("start_s")
                alls = wbu[wbu.system == sysn]
                ics_s = np.unique(np.round(icu[(icu.system == sysn) & icu.level.isin(levels)].time_s.to_numpy(float), 3))
                for k, v in ref_epochs(t0, n_sec, esec, merge_spans(zip(cws.start_s, cws.end_s)),
                                       merge_spans(zip(alls.start_s, alls.end_s)), ics_s).items():
                    ep[f"{sysn}|{k}"] = v
            for mt, model in models.items():
                st = np.sort(step_times(model, mt, t0, xyz))
                name = f"stepcount_{mt}"
                # step times are discrete events, so the per-second "mass" is simply how many fall in the second
                ep[f"mass|{name}"] = np.histogram(st - t0, np.arange(n_sec + 1))[0].astype(np.float16)
                for sysn in sorted(wbu.system.unique()):
                    cw = wbu[(wbu.system == sysn) & wbu.level.isin(levels)].drop_duplicates(["start_s", "end_s"])
                    spans = merge_spans(zip(cw.start_s, cw.end_s))                 # the levels nest; see merge_spans
                    any_spans = merge_spans(zip(wbu[wbu.system == sysn].start_s, wbu[wbu.system == sysn].end_s))
                    ic_t = np.unique(np.round(icu[(icu.system == sysn) & icu.level.isin(levels)].time_s.to_numpy(float), 3))
                    tm = t0 + np.arange(int(dur * 15)) / 15
                    out_s = float((~inside(tm, any_spans)).sum() / 15)
                    n_in, n_out = int(inside(st, spans).sum()), int((~inside(st, any_spans)).sum())
                    units.append(dict(cohort=cohort, id=pid, session=session, unit=unit, system=sysn, model=name,
                                      in_training_tvs_lab=False, duration_s=dur, n_gaps=n_gaps, max_gap_s=max_gap,
                                      bout_s=float(sum(b - a for a, b in spans)), ref_steps=len(ic_t), mass_in=n_in, mass_out=n_out,
                                      mass_all=len(st), peaks_in=n_in, peaks_out=n_out, out_s=out_s))
                    for b in cw.itertuples():
                        sb = st[(st >= b.start_s - PAD_S) & (st <= b.end_s + PAD_S)]
                        kb = ic_t[(ic_t >= b.start_s - 0.01) & (ic_t <= b.end_s + 0.01)]
                        bouts.append(dict(cohort=cohort, id=pid, session=session, unit=unit, system=sysn, wb=b.wb, level=b.level,
                                          start_s=b.start_s, duration=b.duration, ref_steps=len(kb), ref_cadence=b.cadence,
                                          ref_speed=b.walking_speed, ref_stride_length=b.stride_length, model=name,
                                          in_training_tvs_lab=False, mass=len(sb), peaks=len(sb), plv=plv(sb, kb)))
            epochs[f"{session}|{unit}"] = ep
            print(f"  {cohort} {pid} {session} {unit}", flush=True)
    pd.DataFrame(units).to_csv(f"{stem}_units.csv.gz", index=False)
    pd.DataFrame(bouts).to_csv(f"{stem}_bouts.csv.gz", index=False)
    np.savez_compressed(f"{stem}_epochs.npz", **{f"{k}|{kk}": v for k, ep in epochs.items() for kk, v in ep.items()})
    pathlib.Path(f"{stem}_done.json").write_text(json.dumps(dict(cohort=cohort, id=pid, models=list(models))))


if __name__ == "__main__":
    sys.exit(main())
