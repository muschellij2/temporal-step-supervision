"""Does the walk detector reject running? StrikeWatch as an external check on the MAREA result.

StrikeWatch has NO step times (see docs/free_living_benchmark.md section 11), so step accuracy is not
answerable here. What is answerable is the thing that actually broke on MAREA: whether a method's
walk/non-walk gate fires during running, and what cadence it reports when it does. That needs only the
raw signal and the knowledge that every sample is running.

  PYTHONNOUSERSITE=1 ~/miniconda3/envs/stepcount/bin/python analysis/strikewatch_stepcount.py
  python analysis/strikewatch_stepcount.py --unet        # main env: the U-Nets, cadence only

Caveat that must travel with any number from here: the BMI323 was configured at +-2 g, so the arm-swing
peaks are clipped (the paper's Fig. 4 shows the flat tops). NHANES-class devices run at +-6-8 g. A
detector that rejects clipped running may behave differently on unclipped running, so this corroborates
the MAREA result; it cannot stand in for it.

Input: data/strikewatch/repo/data/csv/person<N>_<forefoot|heel>strike.csv -- columns x,y,z,a in m/s^2,
100 Hz, no timestamps, cropped and concatenated (not continuous).

Output: analysis/cache/strikewatch_stepcount.csv -- person, strike, method, n_win, frac_walk, spm
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "strikewatch" / "repo" / "data" / "csv"
CACHE = ROOT / "analysis" / "cache"
FS = 100                 # stated in the paper, section IV; the files carry no timestamps
G = 9.81
RAIL = 19.60             # +-2 g in m/s^2
MODEL_FILES = {"ssl": "ssl-20230208.joblib.lzma", "rf": "20230713.joblib.lzma"}
UNETS = ["clemson", "oxwalk", "combined", "all3"]


def recordings():
    for f in sorted(CSV.glob("person*_*strike.csv")):
        person, strike = f.stem.split("_")
        d = pd.read_csv(f)
        xyz = d[["x", "y", "z"]].to_numpy(float)
        clipped = float(np.mean((np.abs(xyz) >= RAIL).any(1)))
        yield person, strike.replace("strike", ""), xyz / G, clipped


def to_frame(xyz, fs_out=None):
    t = np.arange(len(xyz)) / FS
    if fs_out is not None:
        grid = np.arange(0, t[-1], 1.0 / fs_out)
        xyz = np.column_stack([np.interp(grid, t, xyz[:, k]) for k in range(3)])
        t = grid
    idx = pd.Timestamp("2000-01-01") + pd.to_timedelta(t, unit="s")
    return pd.DataFrame(xyz, columns=["x", "y", "z"], index=pd.DatetimeIndex(idx, name="time"))


def run_stepcount(types):
    import stepcount
    from stepcount.stepcount import load_model
    pkg = pathlib.Path(stepcount.__file__).parent
    rows = []
    for mt in types:
        model = load_model(pkg / MODEL_FILES[mt], mt, check_md5=False)
        model.verbose = model.wd.verbose = False
        if mt == "ssl":
            model.wd.device = "cpu"
        fs = 30 if mt == "ssl" else FS
        model.sample_rate = fs
        model.window_len = int(np.ceil(fs * model.window_sec))
        model.wd.sample_rate = fs
        for person, strike, xyz, clipped in recordings():
            Y, W, _ = model.predict_from_frame(to_frame(xyz, 30 if mt == "ssl" else None))
            y, w = Y.to_numpy(float), W.to_numpy(float)
            rows.append(dict(person=person, strike=strike, method=f"stepcount_{mt}", clipped=clipped,
                             n_win=len(y), frac_walk=float(np.nanmean(w)),
                             spm=float(np.nansum(y)) / (len(y) * model.window_sec / 60)))
            print(f"  {mt} {person} {strike}: {len(y)} win, walk {np.nanmean(w):.2f}, "
                  f"{rows[-1]['spm']:.0f} spm", flush=True)
    return rows


def run_unets():
    sys.path.insert(0, str(ROOT))
    from step_counting.inference import make_counter
    rows = []
    for name in UNETS:
        sc = make_counter(name)
        lw = sc.spec["label_width"]
        for person, strike, xyz, clipped in recordings():
            res = sc.predict(xyz, fs=FS)
            dur_min = len(xyz) / FS / 60
            rows.append(dict(person=person, strike=strike, method=name, clipped=clipped, n_win=np.nan,
                             frac_walk=np.nan, spm=float(res.prob.sum()) / lw / dur_min))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", nargs="+", default=["ssl", "rf"])
    ap.add_argument("--unet", action="store_true")
    a = ap.parse_args()
    rows = run_unets() if a.unet else run_stepcount(a.types)
    f = CACHE / "strikewatch_stepcount.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    d = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    d = d.drop_duplicates(["person", "strike", "method"], keep="last")
    CACHE.mkdir(parents=True, exist_ok=True)
    d.to_csv(f, index=False)
    print("\n=== all running; reference cadence for outdoor running is ~150-180 spm ===")
    print(d.groupby("method").agg(n=("person", "count"), frac_walk=("frac_walk", "mean"),
                                  spm_median=("spm", "median"), spm_min=("spm", "min"),
                                  spm_max=("spm", "max")).round(2).to_string())
    print(f"\nmean fraction of samples railed at +-2 g: {d.clipped.mean():.2f}")
    print(f"-> {f}")


if __name__ == "__main__":
    sys.exit(main())
