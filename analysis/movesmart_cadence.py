"""MoveSmart: a high-speed running cadence check for the U-Nets, with a force-plate reference.

MoveSmart (Ghaffarzadeh et al., Sci Data 2026; Zenodo 17376717) was initially rejected for this benchmark on two
grounds, one of which was wrong. Re-checked against the files:

  * WRONG: "a single plate, one deliberate footfall per trial". There are THREE AMTI BP600900-6-2000 plates on a
    Gen 5 amplifier (serials 4853.1 / 4854.1 / 4855.1, one per `_f_7` / `_f_6` / `_f_8` file). A running trial
    registers a median of 3 contacts across them (max 4), so each trial carries 2-3 CONSECUTIVE step intervals --
    a genuine cadence reference, which is exactly the readout used for StrikeWatch but there without ground truth.
  * STANDS, for the window-based methods: trials are a single pass of a 10 m walkway, median 4.90 s, only 4 of 203
    running/jogging trials >= 10 s. stepcount (SSL and RF) and ElderNet need a 10 s window and cannot score one.
    The U-Nets are fully convolutional and do run on 5 s (verified), so they alone can be scored here.

Trial-level pairing of wrist to plate is NOT possible from the released files: the Apple Watch epoch timestamps and
the plate TIME_STAMP headers disagree by 1.5-2.5 min with no constant offset within a subject. So the comparison is
made at the SUBJECT x ACTIVITY level, which needs no pairing: both sides summarise the same person doing the same
activity in the same session, over ~7-10 trials each.

  python analysis/movesmart_cadence.py            # -> analysis/cache/movesmart_cadence.csv, _summary.csv

Reference  per trial, 60 / median gap between consecutive plate contacts (>= 2 contacts); per subject x activity,
           the median over trials. Consecutive contacts are consecutive steps (alternating feet), which the walking
           value checks: a stride reading would come out at half the plausible cadence.
Estimate   per wrist trial, the U-Net probability mass over the trial divided by its duration; per subject x
           activity, the median over trials. Apple `userAcceleration` + `gravity` = total acceleration in g.
"""
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "movesmart_zenodo" / "Dataset"
CACHE = ROOT / "analysis" / "cache"
UNETS = ["clemson", "oxwalk", "combined", "all3"]
ACTS = {"run": "Running", "jog": "Jogging", "walk": "Walking"}
FS_HZ = 1000.0          # force plates
MIN_CONTACT_MS = 30     # ignore sub-30 ms blips


def plate_contacts(f):
    """Onset times (s, within file) of foot contacts on one plate."""
    lines = f.read_text(encoding="utf-8-sig").splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("SAMPLE,"))
    d = pd.read_csv(io.StringIO("\n".join(lines[h:])))
    fz = np.abs(pd.to_numeric(d.Force_Z, errors="coerce").to_numpy(float))
    fz = fz[np.isfinite(fz)]
    if len(fz) == 0 or fz.max() < 50:
        return []
    on = fz > max(50.0, 0.05 * fz.max())
    edges = np.flatnonzero(np.diff(np.r_[0, on.view(np.int8), 0]) != 0).reshape(-1, 2)
    return [a / FS_HZ for a, b in edges if b - a >= MIN_CONTACT_MS]


def reference():
    """Per trial reference cadence from the three plates."""
    rows = []
    for f in DATA.rglob("*_f_*.csv"):
        m = re.match(r"(run|jog|walk)(\d+)_f_(\d+)$", f.stem)
        if not m:
            continue
        for t in plate_contacts(f):
            rows.append(dict(subject=f.parent.name, act=m.group(1), trial=m.group(2), plate=m.group(3), t=t))
    c = pd.DataFrame(rows)
    out = []
    for (sub, act, tr), g in c.groupby(["subject", "act", "trial"]):
        ts = np.sort(g.t.to_numpy())
        if len(ts) < 2:
            continue
        gaps = np.diff(ts)
        gaps = gaps[(gaps > 0.15) & (gaps < 1.5)]          # a step interval, not a double hit or a separate pass
        if not len(gaps):
            continue
        out.append(dict(subject=sub, act=act, trial=tr, n_contacts=len(ts),
                        ref_spm=60.0 / float(np.median(gaps))))
    return pd.DataFrame(out)


def wrist_trials():
    for f in DATA.rglob("*_Wrist_Trial_*.csv"):
        act = f.name.split("_")[0]
        if act not in ACTS.values():
            continue
        d = pd.read_csv(f)
        t = d.timestamp.to_numpy(float) / 1000.0
        dur = t[-1] - t[0]
        if dur < 2.0:
            continue
        xyz = (d[["userAccelerationX", "userAccelerationY", "userAccelerationZ"]].to_numpy(float)
               + d[["gravityX", "gravityY", "gravityZ"]].to_numpy(float))
        yield f.parent.name, {v: k for k, v in ACTS.items()}[act], xyz, (len(t) - 1) / dur, dur


def main():
    sys.path.insert(0, str(ROOT))
    from step_counting.inference import make_counter
    ref = reference()
    CACHE.mkdir(exist_ok=True)
    trials = list(wrist_trials())
    print(f"{len(trials)} wrist trials, {len(ref)} plate trials with a usable step interval", flush=True)
    rows = []
    for name in UNETS:
        sc = make_counter(name)
        lw = sc.spec["label_width"]
        for sub, act, xyz, fs, dur in trials:
            res = sc.predict(xyz, fs=fs)
            rows.append(dict(subject=sub, act=act, method=name, dur_s=dur,
                             spm=float(res.prob.sum()) / lw / (dur / 60)))
        print(f"  {name} done", flush=True)
    est = pd.DataFrame(rows)
    est.to_csv(CACHE / "movesmart_cadence.csv", index=False)
    r = ref.groupby(["subject", "act"], as_index=False).agg(ref_spm=("ref_spm", "median"),
                                                            ref_trials=("ref_spm", "size"))
    e = est.groupby(["subject", "act", "method"], as_index=False).agg(spm=("spm", "median"),
                                                                      est_trials=("spm", "size"))
    s = e.merge(r, on=["subject", "act"], how="inner")
    s["pe"] = 100 * (s.spm / s.ref_spm - 1)
    s.to_csv(CACHE / "movesmart_cadence_summary.csv", index=False)
    print("\nreference cadence by activity (subject medians):")
    print(r.groupby("act").ref_spm.describe()[["count", "mean", "50%", "min", "max"]].round(1).to_string())
    print("\nreported cadence vs force-plate reference, median over subjects:")
    piv = s.pivot_table(index="method", columns="act", values="pe", aggfunc="median").round(1)
    got = s.pivot_table(index="method", columns="act", values="spm", aggfunc="median").round(0)
    print(pd.concat({"reported spm": got, "% error": piv}, axis=1).to_string())


if __name__ == "__main__":
    main()
