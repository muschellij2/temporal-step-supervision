"""How much of a U-Net's undercount is just the bout being short?

The U-Nets are trained on 60 s windows. A short bout gives the model little context and spends a larger share of
its samples on the edges, where the probability trace has not ramped up. This measures that directly, on MAREA
walking, where the truth is known and the full-recording error is already established.

Two uses:
  * TVS. The median free-living CWP bout is ~11 s (docs/free_living_benchmark.md section 5, secondary endpoint 4),
    so whatever penalty applies at ~10 s applies to most of the benchmark's reference bouts.
  * MoveSmart. Its trials are a single 10 m pass, median 4.90 s; this says what a 5 s clip costs before any
    question about its force-plate reference is even reached (analysis/movesmart_cadence.py).

  python analysis/clip_length_bias.py              # -> analysis/cache/clip_length_bias.csv

Method: cut each MAREA walking recording into non-overlapping clips of each length, count reference heel strikes
inside the clip, run the model on the clip alone, and take probability mass / label_width as the estimate. Clips
with fewer than 3 reference steps are skipped. 999 s = the whole recording, the reference condition.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "analysis" / "cache"
UNETS = ["clemson", "oxwalk", "combined", "all3"]
WALK = ["indoor_walk", "outdoor_walk", "treadmill_walk", "treadmill_slopewalk"]
CLIPS = [5.0, 10.0, 11.0, 15.0, 30.0, 60.0, 999.0]


def main():
    sys.path.insert(0, str(ROOT))
    from step_counting.inference import make_counter
    d = pd.read_csv(ROOT / "data/marea.csv.gz",
                    usecols=["X", "Y", "Z", "id_subject", "cat_activity", "ind_step", "sample_rate"])
    d = d[d.cat_activity.isin(WALK)]
    rows = []
    for name in UNETS:
        sc = make_counter(name)
        lw = sc.spec["label_width"]
        for (sub, act), g in d.groupby(["id_subject", "cat_activity"], sort=False):
            xyz = g[["X", "Y", "Z"]].to_numpy(float)
            fs = float(g.sample_rate.iloc[0])
            steps = np.flatnonzero(g.ind_step.to_numpy() > 0)
            for clip_s in CLIPS:
                n = len(xyz) if clip_s > 900 else int(clip_s * fs)
                if n > len(xyz):
                    continue
                for s0 in range(0, len(xyz) - n + 1, n):
                    true = int(((steps >= s0) & (steps < s0 + n)).sum())
                    if true < 3:
                        continue
                    est = float(sc.predict(xyz[s0:s0 + n], fs=fs).prob.sum()) / lw
                    rows.append(dict(method=name, clip_s=clip_s, subject=sub, activity=act,
                                     start=s0 / fs, true=true, est=est, pe=100 * (est / true - 1)))
        print(f"  {name} done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(CACHE / "clip_length_bias.csv", index=False)
    per = r.groupby(["method", "clip_s", "subject"], as_index=False).pe.median()
    tab = per.pivot_table(index="method", columns="clip_s", values="pe", aggfunc="median").round(1)
    print("\nMAREA walking, median % count error by clip length (subject medians):")
    print(tab.to_string())
    full = tab[999.0]
    print("\npenalty relative to the whole recording (percentage points):")
    print(tab.sub(full, axis=0).round(1).drop(columns=999.0).to_string())


if __name__ == "__main__":
    main()
