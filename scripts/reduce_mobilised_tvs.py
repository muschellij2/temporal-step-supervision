"""Reduce the unzipped Mobilise-D TVS dataset (Zenodo 15861907, CC-BY-NC-ND-4.0) to wrist accelerometry plus the
reference gait measures, one participant at a time.

  python reduce_mobilised_tvs.py --raw /dcs05/ciprian/smart/accel_data/raw/tvs \
      --out /dcs05/ciprian/smart/accel_data/raw/tvs/processed --task 7     # 1-based index into the participant list
  python reduce_mobilised_tvs.py --raw ... --out ... --list                # print the participant list and its length

Input: <raw>/<cohort>/<id>/{Free-living,Laboratory}/{data.mat,infoForAlgo.mat}

Output, per participant (skipped when <out>/<cohort>/<id>/info.csv exists, which is written last; --force redoes it):
  <out>/<cohort>/<id>/<session>/wrist.csv.gz    unit,time_s,x,y,z     (g, 100 Hz, time_s = unix seconds)
  <out>/<cohort>/<id>/<session>/wb.csv.gz       one row per walking bout: unit,system,level,wb,start_s,end_s,
                                                duration,n_strides,cadence,walking_speed,stride_length,termination
  <out>/<cohort>/<id>/<session>/strides.csv.gz  unit,system,level,wb,ic_start_s,ic_end_s,duration,length,speed
  <out>/<cohort>/<id>/<session>/ics.csv.gz      one row per initial contact (step): unit,system,level,wb,time_s,foot
  <out>/<cohort>/<id>/info.csv                  height, weight, handedness, wrist side, counts per session
session is free_living or lab. unit is the recording (free living, e.g. Recording4) or Test_Trial (lab, e.g.
Test5_Trial1). system is INDIP (both sessions) or Stereophoto (optical motion capture, lab only). level is
ContinuousWalkingPeriod or MicroWB. Only units with a wrist sensor are kept. Event times in the .mat are seconds from
the start of the unit and are converted to unix seconds with that unit's wrist Timestamp, so all tables share one
time axis. INDIP Stride_InitialContacts are sample indices and Stereophoto's are seconds; both are written in seconds.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

COHORTS = ["CHF", "COPD", "HA", "MS", "PD", "PFF"]
SESSIONS = {"free_living": "Free-living", "lab": "Laboratory"}
SYSTEMS = ["INDIP", "Stereophoto"]
LEVELS = ["ContinuousWalkingPeriod", "MicroWB"]


def load(p):
    return sio.loadmat(p, struct_as_record=False, squeeze_me=True)


def participants(raw):
    out = []
    for c in COHORTS:
        d = raw / c
        if d.is_dir():
            out += [(c, p.name) for p in sorted(d.iterdir()) if p.is_dir()]
    return out


def units(tm, session):
    """(unit name, struct) for each recording (free living) or test/trial (lab)."""
    for r in tm._fieldnames:
        x = getattr(tm, r)
        if session == "free_living":
            yield r, x
        else:
            for tr in x._fieldnames:
                yield f"{r}_{tr}", getattr(x, tr)


def num(b, k):
    v = getattr(b, k, np.nan)
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def bouts(rec_std, unit, t0):
    wbs, strides, ics = [], [], []
    for sysn in SYSTEMS:
        s = getattr(rec_std, sysn, None)
        if s is None or not hasattr(s, "_fieldnames"):
            continue
        fs = num(s, "Fs")
        for lev in LEVELS:
            arr = getattr(s, lev, None)
            if arr is None:
                continue
            for k, b in enumerate(np.atleast_1d(arr)):
                if not hasattr(b, "_fieldnames"):
                    continue
                key = dict(unit=unit, system=sysn, level=lev, wb=k)
                end = num(b, "End")
                wbs.append(dict(key, start_s=t0 + num(b, "Start"), end_s=t0 + end, duration=num(b, "Duration"),
                                n_strides=num(b, "NumberStrides"), cadence=num(b, "Cadence"),
                                walking_speed=num(b, "WalkingSpeed"), stride_length=num(b, "AverageStrideLength"),
                                termination=str(getattr(b, "TerminationReason", ""))))
                sic = np.asarray(getattr(b, "Stride_InitialContacts", []), float).reshape(-1, 2)
                if sic.size:
                    # sample indices (INDIP) are far larger than the bout's end time in seconds (Stereophoto)
                    if np.isfinite(end) and np.nanmax(sic) > 1.5 * end + 1:
                        sic = sic / fs
                    n = len(sic)
                    col = lambda f: np.resize(np.atleast_1d(np.asarray(getattr(b, f, np.nan), float)), n)  # noqa: E731
                    for (a, e), du, ln, sp in zip(sic, col("Stride_Duration"), col("Stride_Length"),
                                                  col("Stride_Speed")):
                        strides.append(dict(key, ic_start_s=t0 + a, ic_end_s=t0 + e, duration=du, length=ln, speed=sp))
                ev = np.atleast_1d(np.asarray(getattr(b, "InitialContact_Event", []), float))
                lr = np.atleast_1d(getattr(b, "InitialContact_LeftRight", []))
                for i, t in enumerate(ev):
                    if np.isfinite(t):
                        ics.append(dict(key, time_s=t0 + t, foot=str(lr[i]) if i < len(lr) else ""))
    return wbs, strides, ics


def reduce_session(mat, session, o):
    tm = load(mat)["data"].TimeMeasure1
    acc, wbs, strides, ics, sides, names = [], [], [], [], set(), []
    for unit, rec in units(tm, session):
        su = getattr(rec, "SU_INDIP", None)
        wrist = [s for s in getattr(su, "_fieldnames", []) if s.endswith("Wrist")]
        if not wrist:
            continue
        sides.add(wrist[0])
        names.append(unit)
        w = getattr(su, wrist[0])
        ts = np.asarray(w.Timestamp, float)
        a = np.asarray(w.Acc, float)
        acc.append(pd.DataFrame({"unit": unit, "time_s": ts, "x": a[:, 0], "y": a[:, 1], "z": a[:, 2]}))
        std = getattr(rec, "Standards", None)
        if std is not None:
            b = bouts(std, unit, ts[0])
            wbs += b[0]
            strides += b[1]
            ics += b[2]
    o.mkdir(parents=True, exist_ok=True)
    if acc:
        pd.concat(acc).to_csv(o / "wrist.csv.gz", index=False, compression="gzip", float_format="%.6f")
    for name, rows in (("wb", wbs), ("strides", strides), ("ics", ics)):
        pd.DataFrame(rows).to_csv(o / f"{name}.csv.gz", index=False, compression="gzip")
    hours = sum(len(x) for x in acc) / 100 / 3600
    return dict(units=len(names), wrist_hours=round(hours, 3), n_wb=len(wbs), n_strides=len(strides),
                n_steps=len(ics)), sides


def reduce_participant(raw, out, cohort, pid):
    src, dst = raw / cohort / pid, out / cohort / pid
    row, sides, info = dict(cohort=cohort, id=pid), set(), None
    for session, folder in SESSIONS.items():
        mat = src / folder / "data.mat"
        if not mat.exists():
            row[f"{session}_units"] = 0
            continue
        stats, s = reduce_session(mat, session, dst / session)
        sides |= s
        row.update({f"{session}_{k}": v for k, v in stats.items()})
        ip = src / folder / "infoForAlgo.mat"
        if info is None and ip.exists():
            info = load(ip)["infoForAlgo"].TimeMeasure1
        print(f"{cohort} {pid} {session}: {stats}", flush=True)
    get = lambda k: getattr(info, k, np.nan) if info is not None else np.nan  # noqa: E731
    row.update(height_cm=get("Height"), weight_kg=get("Weight"), sensor_height_cm=get("SensorHeight"),
               handedness=get("Handedness"), walking_aid=get("WalkingAid_01"), wrist=";".join(sorted(sides)))
    dst.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(dst / "info.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", type=int, help="1-based participant index (defaults to SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ps = participants(a.raw)
    if a.list:
        for i, (c, p) in enumerate(ps, 1):
            print(i, c, p)
        print(f"{len(ps)} participants")
        return
    import os
    task = a.task or int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    if not 1 <= task <= len(ps):
        raise SystemExit(f"task {task} outside 1..{len(ps)}")
    c, p = ps[task - 1]
    if (a.out / c / p / "info.csv").exists() and not a.force:
        print(f"{c} {p}: already done", flush=True)
        return
    reduce_participant(a.raw, a.out, c, p)


if __name__ == "__main__":
    main()
