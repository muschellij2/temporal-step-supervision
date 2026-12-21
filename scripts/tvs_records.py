"""Mobilise-D TVS wrist recordings as training/test records (15 Hz, gravity removed) for scripts/orient_cv.py --cohorts ... tvs.

Each record: subject 'tvs_<id>', condition '<Test>_<Trial>', xyz (gravity-removed, 15 Hz), events (reference initial contacts = steps, sample idx),
mask (bool per sample: inside an INDIP walking bout padded by 0.5 s; the reference defines steps only there), span (first bout start - 1 s, last bout end + 1 s),
cohort 'tvs', wrist 'left'/'right'. Last trial of Tests 4-11 with reference steps only (as in analysis/orient_tvs.py).

TRAINING uses train_view(r): the recording cropped to `span` (so leading/trailing non-walking, which has no labels, is not trained as 'no steps') and
flagged allow_short (recordings shorter than 60 s are zero-padded into one window). TESTING uses the full record and scores the count inside `mask`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from step_counting.clemson.code.train_utils import preprocess_xyz  # noqa: E402
from step_counting.inference import resample_xyz  # noqa: E402

FS = 15
BOUT_PAD_S = 0.5   # INDIP bout Start/End sit ON the first/last step; padding keeps that step's whole probability pulse (width 0.33 s) inside the count


def load_tvs_records(root=ROOT / "data/mobilised_tvs", tests=range(4, 12)):
    root = Path(root)
    man = pd.read_csv(root / "manifest.csv")
    man = man[man.is_last_trial & (man.n_steps > 0) & man.test.str.extract(r"(\d+)")[0].astype(int).isin(list(tests))]
    ev, bt = pd.read_csv(root / "events.csv.gz"), pd.read_csv(root / "bouts.csv.gz")
    recs = []
    for r in man.itertuples():
        d = pd.read_csv(root / r.file)
        x = resample_xyz(d[["acc_x", "acc_y", "acc_z"]].to_numpy(float), r.fs, FS).astype(np.float32)
        x = preprocess_xyz(x, FS, "gravity_only")
        side = r.wrist.capitalize() + "Wrist"
        e = ev[(ev.id == r.id) & (ev.test == r.test) & (ev.trial == r.trial) & (ev.wrist == side)]["time_s"].to_numpy() * FS
        b = bt[(bt.id == r.id) & (bt.test == r.test) & (bt.trial == r.trial) & (bt.wrist == side)]
        t = np.arange(len(x)) / FS
        mask = np.zeros(len(x), bool)
        for a, c in zip(b.start_s, b.end_s):
            mask |= (t >= a - BOUT_PAD_S) & (t <= c + BOUT_PAD_S)
        if not len(b):
            continue
        span = (max(0, int(np.floor(b.start_s.min() * FS)) - FS), min(len(x), int(np.ceil(b.end_s.max() * FS)) + FS))
        recs.append(dict(subject=f"tvs_{r.id}", condition=f"{r.test}_{r.trial}", sensor="wrist", xyz=x,
                         events=np.unique(np.clip(np.round(e).astype(np.int64), 0, len(x) - 1)), length=len(x), source=r.file,
                         cohort="tvs", wrist=r.wrist, mask=mask, span=span))
    return recs


def train_view(r):
    """Cropped, short-record-friendly copy for training (no-op for the other cohorts). Free-living TVS segments
    (load_tvs_fl_records) are already cropped; they train on train_events (CWP + MicroWB steps)."""
    if r.get("train_events") is not None:
        return dict(r, events=r["train_events"], allow_short=True, mask=None, span=None)
    if r.get("span") is None:
        return r
    s0, e1 = r["span"]
    ev = r["events"]
    return dict(r, xyz=r["xyz"][s0:e1], events=ev[(ev >= s0) & (ev < e1)] - s0, length=e1 - s0, allow_short=True, mask=None, span=None)


# ------------------------------------------------------------------------------------------------ free living
FL_GAP_S, FL_EDGE_S = 10.0, 2.0


def load_tvs_fl_records(root=ROOT / "data/tvs", session="free_living", cache=ROOT / "analysis/cache/tvs_fl_records.pkl"):
    """Mobilise-D TVS free-living walking as records (from scripts/reduce_mobilised_tvs.py output, data/tvs).

    INDIP ContinuousWalkingPeriod bouts closer than FL_GAP_S are merged into one segment, cut with FL_EDGE_S on each side,
    so every record is a stretch of free living around reference walking. Per record:
      events        CWP initial contacts (TEST reference; mask = CWP bouts padded by BOUT_PAD_S, as in the lab records)
      train_events  CWP + MicroWB initial contacts (training labels: short bouts between CWPs are steps too, so they are
                    not trained as 'no step')
      subject 'tvs_<id>' (the same subject id as the lab records, so a participant's lab and free-living data are always
      in the same fold), cohort 'tvs_fl', clin = clinical cohort (CHF, COPD, HA, MS, PD, PFF), wrist 'left'/'right'.
    Cached as a pickle (several minutes to build from 108 x 2.5 h of 100 Hz csv)."""
    import pickle
    cache = Path(cache)
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    recs = []
    for clin in ("CHF", "COPD", "HA", "MS", "PD", "PFF"):
        for pdir in sorted((Path(root) / clin).glob("*")):
            d = pdir / session
            try:
                w = pd.read_csv(d / "wrist.csv.gz")
                wb, ics = pd.read_csv(d / "wb.csv.gz"), pd.read_csv(d / "ics.csv.gz")
            except (FileNotFoundError, pd.errors.EmptyDataError):
                continue
            info = pd.read_csv(pdir / "info.csv").iloc[0]
            side = "right" if "Right" in str(info.get("wrist", "")) else "left"
            wb, ics = wb[wb.system == "INDIP"], ics[ics.system == "INDIP"]
            for unit, wu in w.groupby("unit", sort=False):
                t = wu.time_s.to_numpy(float)
                cw = wb[(wb.unit == unit) & (wb.level == "ContinuousWalkingPeriod")].sort_values("start_s")
                if cw.empty:
                    continue
                segs, cur = [], [cw.start_s.iloc[0], cw.end_s.iloc[0]]
                for a, b in zip(cw.start_s.iloc[1:], cw.end_s.iloc[1:]):
                    if a - cur[1] <= FL_GAP_S:
                        cur[1] = max(cur[1], b)
                    else:
                        segs.append(cur); cur = [a, b]
                segs.append(cur)
                xyz_all = wu[["x", "y", "z"]].to_numpy(float)
                ic_u = ics[ics.unit == unit]
                for k, (a, b) in enumerate(segs):
                    s0, s1 = a - FL_EDGE_S, b + FL_EDGE_S
                    grid = np.arange(s0, s1, 0.01)
                    if grid[0] < t[0] or grid[-1] > t[-1]:
                        grid = grid[(grid >= t[0]) & (grid <= t[-1])]
                    if len(grid) < 200:
                        continue
                    raw = np.column_stack([np.interp(grid, t, xyz_all[:, j]) for j in range(3)])
                    x = preprocess_xyz(resample_xyz(raw, 100.0, FS).astype(np.float32), FS, "gravity_only")
                    g0 = grid[0]
                    tt = g0 + np.arange(len(x)) / FS
                    to_idx = lambda v: np.unique(np.clip(np.round((v - g0) * FS).astype(np.int64), 0, len(x) - 1))  # noqa: E731
                    e_cwp = ic_u[(ic_u.level == "ContinuousWalkingPeriod") & ic_u.time_s.between(g0, tt[-1])].time_s.to_numpy()
                    e_all = ic_u[ic_u.time_s.between(g0, tt[-1])].time_s.to_numpy()
                    in_seg = cw[(cw.end_s >= g0) & (cw.start_s <= tt[-1])]
                    mask = np.zeros(len(x), bool)
                    for ba, bb in zip(in_seg.start_s, in_seg.end_s):
                        mask |= (tt >= ba - BOUT_PAD_S) & (tt <= bb + BOUT_PAD_S)
                    recs.append(dict(subject=f"tvs_{pdir.name}", condition=f"{unit}_seg{k:03d}", sensor="wrist", xyz=x,
                                     events=to_idx(e_cwp), train_events=to_idx(e_all), length=len(x), source=str(d),
                                     cohort="tvs_fl", clin=clin, wrist=side, mask=mask, span=None))
            print(f"tvs_fl {clin} {pdir.name}: {sum(r['subject'] == f'tvs_{pdir.name}' for r in recs)} segments", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(recs))
    return recs
