"""Extract wrist-accelerometer bouts (running + reference activities) from public HAR datasets.

These datasets have activity labels but NO step annotations. They are used to check whether
step counters produce plausible counts during running (a near-zero count while running is a
failure), with walking as a positive control and sitting/standing as a false-positive control.

Sources (download yourself; none may be redistributed here):
  pamap2     data/pamap2/PAMAP2_Dataset/{Protocol,Optional}/subject1XX.dat
             UCI 231. Hand IMU (dominant wrist), +/-16 g accelerometer, 100 Hz, m/s^2.
  wisdm      data/wisdm2019/wisdm-dataset/raw/watch/accel/data_16XX_accel_watch.txt
             UCI 507. Smartwatch (dominant hand), ~20 Hz (a few ~50 Hz), m/s^2, ns timestamps.
  realworld  data/realworld2016/proband{1..15}/data/acc_<activity>_csv.zip (or unzipped csv)
             Uni Mannheim RealWorld (HAR). "forearm" position, 50 Hz, m/s^2, ms timestamps.

Output (default data/har_running/):
  <dataset>/<activity>/<subject>_b<NN>.csv   timestamp,x,y,z  (g, uniform sampling, timestamp in s)
  manifest.csv   one row per bout: dataset, subject, activity, group (run/walk/stairs/jump/static),
                 file, fs, n_samples, duration_s, median_norm_g (calibration QC), filled_frac

Bouts are contiguous runs of one activity label; gaps > MAX_GAP_S split a bout, shorter gaps
(dropped packets) are linearly interpolated. Bouts shorter than MIN_BOUT_S are dropped.

  python scripts/prepare_har_running.py [--datasets pamap2 wisdm realworld] [--out data/har_running]
"""
import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

G = 9.80665
MAX_GAP_S = 1.0
MIN_BOUT_S = 20.0

PAMAP2_ACT = {1: "lying", 2: "sitting", 3: "standing", 4: "walking", 5: "running", 6: "cycling",
              7: "nordic_walking", 12: "ascending_stairs", 13: "descending_stairs", 24: "rope_jumping"}
WISDM_ACT = {"A": "walking", "B": "jogging", "C": "stairs", "D": "sitting", "E": "standing"}
REALWORLD_ACT = ["walking", "running", "climbingup", "climbingdown", "jumping", "sitting", "standing"]
GROUP = {"running": "run", "jogging": "run", "walking": "walk", "nordic_walking": "walk",
         "ascending_stairs": "stairs", "descending_stairs": "stairs", "stairs": "stairs",
         "climbingup": "stairs", "climbingdown": "stairs", "rope_jumping": "jump", "jumping": "jump",
         "cycling": "other"}


def to_uniform(t, xyz, fs):
    """t (s, increasing), xyz (N,3) possibly with NaN -> list of (t0, uniform xyz, filled_frac) pieces,
    split where the gap between valid samples exceeds MAX_GAP_S."""
    ok = np.isfinite(xyz).all(1) & np.isfinite(t)
    t, xyz = t[ok], xyz[ok]
    if len(t) < 2:
        return []
    order = np.argsort(t, kind="stable")
    t, xyz = t[order], xyz[order]
    keep = np.r_[True, np.diff(t) > 0]
    t, xyz = t[keep], xyz[keep]
    cuts = np.flatnonzero(np.diff(t) > MAX_GAP_S) + 1
    out = []
    for tt, xx in zip(np.split(t, cuts), np.split(xyz, cuts)):
        if tt[-1] - tt[0] < MIN_BOUT_S:
            continue
        grid = np.arange(tt[0], tt[-1], 1.0 / fs)
        u = np.column_stack([np.interp(grid, tt, xx[:, k]) for k in range(3)])
        # fraction of grid points farther than 1.5 sample periods from any real sample
        j = np.clip(np.searchsorted(tt, grid), 1, len(tt) - 1)
        near = np.minimum(np.abs(tt[j] - grid), np.abs(tt[j - 1] - grid))
        out.append((tt[0], u, float((near > 1.5 / fs).mean())))
    return out


def iter_pamap2(root):
    for sub in ["Protocol", "Optional"]:
        for f in sorted((root / "PAMAP2_Dataset" / sub).glob("subject*.dat")):
            d = pd.read_csv(f, sep=" ", header=None, usecols=[0, 1, 4, 5, 6])
            d.columns = ["t", "act", "x", "y", "z"]
            sid = f"S{f.stem[-3:]}"
            seg = (d.act != d.act.shift()).cumsum()
            for _, g in d.groupby(seg):
                a = int(g.act.iloc[0])
                if a not in PAMAP2_ACT:
                    continue
                for piece in to_uniform(g.t.to_numpy(float), g[["x", "y", "z"]].to_numpy(float) / G, 100.0):
                    yield sid, PAMAP2_ACT[a], 100.0, piece, sub


def iter_wisdm(root):
    for f in sorted((root / "wisdm-dataset/raw/watch/accel").glob("data_*_accel_watch.txt")):
        d = pd.read_csv(f, header=None, names=["s", "a", "t", "x", "y", "z"])
        d["z"] = d.z.astype(str).str.rstrip(";").astype(float)
        sid = f"S{int(d.s.iloc[0])}"
        for a, g in d[d.a.isin(list(WISDM_ACT))].groupby("a"):
            t = g.t.to_numpy(np.float64) / 1e9
            dt = np.diff(np.sort(t))
            fs = float(np.round(1.0 / np.median(dt[dt > 0])))   # 20 for most, ~50 for a few watches
            for piece in to_uniform(t, g[["x", "y", "z"]].to_numpy(float) / G, fs):
                yield sid, WISDM_ACT[a], fs, piece, ""


def _realworld_tables(pdir, act):
    """Yield (part, DataFrame) for the forearm accelerometer of one activity, zipped or not."""
    pat = re.compile(rf"acc_{act}(?:_(\d+))?_forearm\.csv$")
    z = pdir / "data" / f"acc_{act}_csv.zip"
    if z.exists():
        with zipfile.ZipFile(z) as zf:
            for n in sorted(zf.namelist()):
                m = pat.search(Path(n).name)
                if m:
                    yield m.group(1) or "1", pd.read_csv(io.BytesIO(zf.read(n)))
            return
    for f in sorted((pdir / "data").rglob(f"acc_{act}*_forearm.csv")):
        m = pat.search(f.name)
        if m:
            yield m.group(1) or "1", pd.read_csv(f)


def iter_realworld(root):
    probands = sorted(root.rglob("proband*"), key=lambda p: int(re.sub(r"\D", "", p.name) or 0))
    for pdir in [p for p in probands if p.is_dir() and (p / "data").exists()]:
        sid = "S%02d" % int(re.sub(r"\D", "", pdir.name))
        for act in REALWORLD_ACT:
            for part, d in _realworld_tables(pdir, act):
                low = {c.lower(): c for c in d.columns}
                t = d[low["attr_time"]].to_numpy(np.float64) / 1e3
                xyz = d[[low["attr_x"], low["attr_y"], low["attr_z"]]].to_numpy(float) / G
                for piece in to_uniform(t, xyz, 50.0):
                    yield sid, act, 50.0, piece, f"part{part}"


SOURCES = {"pamap2": (iter_pamap2, "data/pamap2"), "wisdm": (iter_wisdm, "data/wisdm2019"),
           "realworld": (iter_realworld, "data/realworld2016")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    p.add_argument("--out", default="data/har_running")
    a = p.parse_args()
    out = Path(a.out)
    man_f = out / "manifest.csv"
    old = pd.read_csv(man_f) if man_f.exists() else pd.DataFrame(columns=["dataset"])
    rows = []
    for ds in a.datasets:
        fn, src = SOURCES[ds]
        if not Path(src).exists():
            print(f"skip {ds}: {src} not found")
            continue
        count = {}
        for sid, act, fs, (t0, u, filled), note in fn(Path(src)):
            k = (sid, act)
            count[k] = count.get(k, 0) + 1
            rel = Path(ds) / act / f"{sid}_b{count[k]:02d}.csv"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"timestamp": np.round(np.arange(len(u)) / fs, 4), "x": u[:, 0], "y": u[:, 1],
                          "z": u[:, 2]}).to_csv(out / rel, index=False, float_format="%.5f")
            rows.append(dict(dataset=ds, subject=sid, activity=act, group=GROUP.get(act, "static"),
                             file=str(rel), fs=fs, n_samples=len(u), duration_s=round(len(u) / fs, 2),
                             t0_source_s=round(t0, 3), median_norm_g=round(float(np.median(np.linalg.norm(u, axis=1))), 3),
                             filled_frac=round(filled, 4), note=note))
        print(f"{ds}: {sum(count.values())} bouts")
    new = pd.DataFrame(rows)
    keep = old[~old.dataset.isin(new.dataset.unique())] if len(new) else old
    pd.concat([keep, new], ignore_index=True).to_csv(man_f, index=False)
    print(f"manifest -> {man_f}")


if __name__ == "__main__":
    main()
