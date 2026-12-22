"""Mobilise-D TVS free-living (about 2.5 h per participant): wrist accelerometer + INDIP reference, without keeping the
~500 MB data.mat files. Each participant's Free-living/data.mat and infoForAlgo.mat are fetched from the Zenodo zip
(record 15861907, CC-BY-NC-ND) with HTTP range requests (scripts/fetch_mobilised_lab.py), reduced, and deleted.

  python scripts/prepare_mobilised_free_living.py --tmp /path/outside/dropbox --out data/mobilised_free_living

Per participant (resumable: skipped when <cohort>/<id>/info.csv exists):
  <out>/<cohort>/<id>/wrist.csv.gz     recording,time_s,x,y,z  (g, 100 Hz; time_s = unix seconds; only recordings
                                       that have a wrist sensor in SU_INDIP)
  <out>/<cohort>/<id>/wb.csv.gz        one row per INDIP ContinuousWalkingPeriod: recording,wb,start_s,end_s (unix s),
                                       duration,n_strides,cadence (steps/min),walking_speed (m/s),stride_length (m),
                                       termination
  <out>/<cohort>/<id>/strides.csv.gz   one row per INDIP stride: recording,wb,ic_start_s,ic_end_s (unix s),
                                       duration,length,speed
  <out>/<cohort>/<id>/ics.csv.gz       one row per INDIP initial contact (= step): recording,wb,time_s (unix s),foot
  <out>/<cohort>/<id>/info.csv         height, weight, handedness, wrist side, sensor type, recordings, written last
INDIP event times in the .mat are seconds from the start of the recording; they are converted to unix seconds with
the wrist Timestamp of that recording, so every table shares one time axis.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_mobilised_lab as F  # noqa: E402

import time  # noqa: E402
import urllib.error  # noqa: E402
import http.client  # noqa: E402


def _retry(fn, tries=8, wait=30):
    """Zenodo answers some range requests with 5xx or drops them mid-transfer; retry with growing waits."""
    def wrapped(*args, **kwargs):
        for k in range(tries):
            try:
                return fn(*args, **kwargs)
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError,
                    http.client.IncompleteRead, http.client.RemoteDisconnected) as e:
                code = getattr(e, "code", None)
                if code is not None and code < 500 and code != 429:
                    raise
                if k == tries - 1:
                    raise
                print(f"    retry {k + 1}/{tries - 1} after {e!r}", flush=True)
                time.sleep(wait * (k + 1))
    return wrapped


F.rng = _retry(F.rng)          # fetch() and members() call F.rng, so both get retries
F.members = _retry(F.members)  # members() also sends a HEAD request


def load(p):
    return sio.loadmat(p, struct_as_record=False, squeeze_me=True)


def reduce_participant(data_mat, info_mat, cohort, pid, out):
    d = load(data_mat)["data"].TimeMeasure1
    info = load(info_mat)["infoForAlgo"].TimeMeasure1
    acc_rows, wbs, strides, ics, sides = [], [], [], [], set()
    for r in d._fieldnames:
        rec = getattr(d, r)
        su = rec.SU_INDIP
        wrist = [s for s in su._fieldnames if s.endswith("Wrist")]
        if not wrist:
            continue
        side = wrist[0]
        sides.add(side)
        w = getattr(su, side)
        ts = np.asarray(w.Timestamp, float)
        acc = np.asarray(w.Acc, float)
        acc_rows.append(pd.DataFrame({"recording": r, "time_s": ts, "x": acc[:, 0], "y": acc[:, 1], "z": acc[:, 2]}))
        t0 = ts[0]
        ind = getattr(rec.Standards, "INDIP", None)
        if ind is None:
            continue
        fs = float(ind.Fs)
        for k, b in enumerate(np.atleast_1d(getattr(ind, "ContinuousWalkingPeriod", []))):
            wbs.append(dict(recording=r, wb=k, start_s=t0 + float(b.Start), end_s=t0 + float(b.End),
                            duration=float(b.Duration), n_strides=int(b.NumberStrides), cadence=float(b.Cadence),
                            walking_speed=float(b.WalkingSpeed), stride_length=float(b.AverageStrideLength),
                            termination=str(b.TerminationReason)))
            sic = np.atleast_2d(np.asarray(b.Stride_InitialContacts, float))
            if sic.size:
                for (a, e), du, ln, sp in zip(sic, np.atleast_1d(b.Stride_Duration), np.atleast_1d(b.Stride_Length),
                                              np.atleast_1d(b.Stride_Speed)):
                    strides.append(dict(recording=r, wb=k, ic_start_s=t0 + a / fs, ic_end_s=t0 + e / fs,
                                        duration=float(du), length=float(ln), speed=float(sp)))
            for t, f in zip(np.atleast_1d(b.InitialContact_Event), np.atleast_1d(b.InitialContact_LeftRight)):
                if np.isfinite(t):
                    ics.append(dict(recording=r, wb=k, time_s=t0 + float(t), foot=str(f)))
    o = out / cohort / str(pid)
    o.mkdir(parents=True, exist_ok=True)
    if acc_rows:
        pd.concat(acc_rows).to_csv(o / "wrist.csv.gz", index=False, compression="gzip", float_format="%.6f")
    pd.DataFrame(wbs).to_csv(o / "wb.csv.gz", index=False)
    pd.DataFrame(strides).to_csv(o / "strides.csv.gz", index=False)
    pd.DataFrame(ics).to_csv(o / "ics.csv.gz", index=False)
    get = lambda k: getattr(info, k, np.nan)  # noqa: E731
    pd.DataFrame([dict(cohort=cohort, id=pid, height_cm=get("Height"), weight_kg=get("Weight"),
                       handedness=get("Handedness"), wrist=";".join(sorted(sides)), sensor=get("SensorType_SU"),
                       walking_aid=get("WalkingAid_01"), recordings=";".join(d._fieldnames),
                       n_wb=len(wbs), n_strides=len(strides), n_steps=len(ics),
                       wrist_hours=sum(len(a) for a in acc_rows) / 100 / 3600)]).to_csv(o / "info.csv", index=False)
    return len(wbs), len(ics), sides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["HA", "MS", "PD", "PFF", "COPD", "CHF"])
    ap.add_argument("--out", default="data/mobilised_free_living")
    ap.add_argument("--tmp", required=True, help="where each data.mat is held while it is reduced (outside Dropbox)")
    a = ap.parse_args()
    out, tmp = Path(a.out), Path(a.tmp)
    for c in a.cohorts:
        url = F.URL.format(c=c)
        mem = {m[0]: m for m in F.members(url)}
        pids = sorted({n.split("/")[1] for n in mem if n.endswith("Free-living/data.mat")})
        print(f"{c}: {len(pids)} participants with free-living data", flush=True)
        for pid in pids:
            if (out / c / pid / "info.csv").exists():
                print(f"  skip {c} {pid}", flush=True)
                continue
            paths = {}
            try:
                for f in ("data.mat", "infoForAlgo.mat"):
                    name, usz, csz, lho = mem[f"{c}/{pid}/Free-living/{f}"]
                    paths[f] = tmp / c / pid / f
                    F.fetch(url, csz, lho, paths[f])
                n_wb, n_ic, sides = reduce_participant(paths["data.mat"], paths["infoForAlgo.mat"], c, pid, out)
                print(f"  {c} {pid}: {n_wb} walking bouts, {n_ic} steps, wrist {sorted(sides)}", flush=True)
            except Exception as e:  # keep going; the participant is retried on the next run
                print(f"  FAILED {c} {pid}: {e!r}", flush=True)
            finally:
                for p in paths.values():
                    p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
