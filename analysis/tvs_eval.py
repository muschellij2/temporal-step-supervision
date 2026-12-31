"""Score every step model on Mobilise-D TVS (reduced by scripts/reduce_mobilised_tvs.py into data/tvs): free living
(~2.5 h per participant) against INDIP, and the lab trials against INDIP and Stereophoto (optical motion capture).
One participant per call, so it runs as a Slurm array (analysis/tvs_eval.sh); --summarise pools them.

  python analysis/tvs_eval.py --task 7                       # 1-based participant index (default SLURM_ARRAY_TASK_ID)
  python analysis/tvs_eval.py --summarise                    # -> summary_*.csv and summary.txt

Models (all scored on the axes AS RECORDED; none chooses a rotation at test time):
  clemson, oxwalk, combined, all3                final models (step_counting/inference.py); never saw TVS
  released_clemson, released_oxwalk              the original authors' released CV folds, ensembled (mean probability);
                                                 each fold is also kept in the per-unit totals (released_<ds>_fXX)
  orient_<arm>                                   runs/orient/full/<arm>/full, three-cohort orientation arms; never saw TVS
  eldernet, eldernet_windows                     ElderNet via analysis/eldernet_tvs_eval.py (same schema); fine-tuned on TVS
                                                 free living, so flagged in_training_tvs_lab = True and reported separately
  fuller_<arm>                                   runs/orient_fuller/full/<arm>/full: trained WITH the TVS LAB trials of these same
                                                 participants (in_training_tvs_lab = True). Free living is a different session
                                                 but the same people and device, so it is not an independent test for these.

Reference: initial contacts (= steps) of the ContinuousWalkingPeriod (CWP) level. A model's count for a bout is
sum(prob)/label_width inside the bout padded by PAD_S (bout Start/End sit on the first/last step), and peaks = the
peak decoder's events in the same span. Outside every bout of any level (CWP or MicroWB, padded), the reference has no
steps, so model mass there is either false positives or steps INDIP did not register (it is reported, not scored).

Clock alignment (the wrist stream and INDIP events share one time axis only if the reducer's t0 is right and neither
clock drifts over 2.5 h). Per 15-min segment with >= 30 reference steps:
  fine:   lag in [-3, 3] s maximising the correlation of the all3 step probability with the reference step train
          (Gaussian, sd 0.1 s), at the model rate; with the correlation at that lag and at lag 0 (ambiguous by ~1 step period)
  mid:    the same two signals smoothed to step RATE (Gaussian, sd 1 s), lag in [-10, 10] s: the offset and drift estimate
  coarse: lag in [-120, 120] s maximising the correlation, at 1 Hz, of wrist activity (SD of |acc| per second) with the
          inside-a-bout indicator
A constant fine lag of about +-0.2 s is the arm-swing vs heel-strike phase; a lag that grows along the recording is drift.

Outputs, per participant (<out>/per_participant/<cohort>_<id>_*): bouts.csv.gz (bout x model), units.csv.gz
(unit x system x model totals), epochs.npz (1 s epochs: reference coverage + model mass), align.csv.gz, done.json last.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COHORTS = ["CHF", "COPD", "HA", "MS", "PD", "PFF"]
CWP, MICRO = "ContinuousWalkingPeriod", "MicroWB"
# Which reference levels count as "walking" for the endpoint.  The protocol's primary analysis is CWP alone;
# sensitivity analysis (ii) counts MicroWB too.  "Outside every bout" always means every level, either way.
#
# In TVS free living the levels NEST: a ContinuousWalkingPeriod groups consecutive MicroWB bouts, so every MicroWB
# interval lies inside a CWP one and most repeat it exactly.  Measured over the 100 free-living participants, the
# union of the two levels is 34.9384 h and 190,063 ICs -- the same, to rounding, as CWP alone (34.9384 h, 190,071
# ICs), while MicroWB alone is 32.7 h and 179,407 ICs.  So cwp_micro is a null analysis here by construction, and
# it is kept only to show that: it must never be built by concatenating the two levels, which double-counts the
# same walking in bout_s, ref_steps and the per-bout table.  See merge_spans.
REF_LEVELS = {"cwp": (CWP,), "cwp_micro": (CWP, MICRO)}
PAD_S = 0.5
FS_IN = 100.0
STD = ["clemson", "oxwalk", "combined", "all3", "released_clemson", "released_oxwalk"]

# The only TVS participants with no wrist IMU: 106 of 108 are scorable. Their absence is a property
# of the data, not a failed transfer. Everything ELSE that scores no units is a failure -- see the
# guard in run_participant(). `read()` turns a missing file into an empty frame, so without that
# guard a participant whose wrist.csv.gz never arrived is written out as a completed participant
# with zero rows and reported `done` on every later call. The count silently drops by one and no
# task fails.
NO_WRIST = {"MS_2024", "PFF_4059"}


def participants(tvs):
    return [(c, p.name) for c in COHORTS if (tvs / c).is_dir()
            for p in sorted((tvs / c).iterdir()) if (p / "info.csv").exists()]


def read(p):
    try:
        return pd.read_csv(p)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


# ------------------------------------------------------------------------------------------------------------- models
class Model:
    def __init__(self, name, kind, key, device):
        from step_counting.inference import make_counter
        from step_counting.orient_model import LABEL_WIDTH, OrientPredictor
        self.name = name
        self.in_training_tvs_lab = kind == "fuller"
        if kind == "std":
            self.net = make_counter(key, device=device)
            self.fs, self.lw, self.orient = self.net.fs, self.net.spec["label_width"], False
        else:
            # a held-out arm (tier E, and the matched tier F CV arm) passes the run directory itself: which one
            # depends on the participant being scored, because each model may only see the fold / clinical cohort
            # that was held out of its training.
            run = Path(key) if kind == "heldout" else \
                ROOT / "runs" / ("orient" if kind == "orient" else "orient_fuller") / "full" / key / "full"
            self.net, self.fs, self.lw, self.orient = OrientPredictor(run, device=device), 15, LABEL_WIDTH, True

    def probs(self, xyz):
        """{name: prob at self.fs} (ensembles also return their members)."""
        if self.orient:
            return {self.name: self.net.predict_prob(xyz, FS_IN)}
        res = self.net.predict(xyz, FS_IN)
        return {self.name: res.prob, **(res.member_probs or {})}


ORIENT_FL_RUNS = ROOT / "runs/orient_fl"
ORIENT_FL_SCORES = ROOT / "analysis/cache/orient_fl"
FULLER_RUNS = ROOT / "runs/orient_fuller"
FULLER_SCORES = ROOT / "analysis/cache/orient_fuller"


def _cv_heldout(runs, scores, prefix, subject, out):
    """CV folds under `runs` that did NOT train on `subject`, added to `out` as {model name: run dir}.

    orient_cv.py writes one scored CSV per split listing the subjects that split held out, so the assignment is read
    back from those rather than re-deriving the folds (same seed, same cohort order, but no need to load every
    record to find out). A TVS participant keeps one fold for both its lab and free-living records, so a held-out
    participant is held out of both sessions. Adds nothing for a participant that appears in no split, so it is
    never scored by a model that trained on it.
    """
    for arm_dir in sorted(p for p in (runs / "cv").glob("*") if p.is_dir()):
        arm = arm_dir.name
        for fold_dir in sorted(p for p in arm_dir.glob("fold*") if (p / "model.pt").exists()):
            csv = scores / f"cv_{arm}_{fold_dir.name}.csv"
            if not csv.exists():
                continue
            d = read(csv)
            if len(d) and subject in set(d[d.cohort.isin(["tvs", "tvs_fl"])].subject):
                out[f"{prefix}_cv_{arm}"] = fold_dir
                break                                   # a participant is held out by exactly one fold


def heldout_runs(cohort, pid):
    """Run directories that held THIS participant out: {model name: run dir}.

    Tier E (`orient_fl_cv_*`, trained on Clemson + OxWalk + MAREA + TVS lab + TVS FREE LIVING) and the matched
    tier F CV arm (`fuller_cv_*`, the same arms trained on Clemson + OxWalk + MAREA + TVS lab, i.e. everything
    except TVS free living). Scoring both held out makes `fuller_cv_<arm>` vs `orient_fl_cv_<arm>` a contrast in
    exactly one thing -- whether free-living training data was present -- which the in-sample `fuller_*` rows
    (the `full` protocol, in_training_tvs_lab=True) cannot give. Leave-one-clinical-cohort-out is simply the
    model for this participant's own cohort.
    """
    out = {}
    subject = f"tvs_{pid}"
    if ORIENT_FL_RUNS.is_dir():
        _cv_heldout(ORIENT_FL_RUNS, ORIENT_FL_SCORES, "orient_fl", subject, out)
        for arm_dir in sorted(p for p in (ORIENT_FL_RUNS / "loco_clin").glob("*") if p.is_dir()):
            run = arm_dir / f"clin_{cohort}"
            if (run / "model.pt").exists():
                out[f"orient_fl_loco_{arm_dir.name}"] = run
    if FULLER_RUNS.is_dir():
        _cv_heldout(FULLER_RUNS, FULLER_SCORES, "fuller", subject, out)
    return out


def load_models(device, only=None, cohort=None, pid=None):
    from step_counting.inference import ALL_SPECS, ENSEMBLES
    specs = []
    for n in STD:
        run_ok = (n in ENSEMBLES and all((ROOT / "runs" / ALL_SPECS[m]["run"] / "model.pt").exists() for m in ENSEMBLES[n])) or \
                 (n in ALL_SPECS and (ROOT / "runs" / ALL_SPECS[n]["run"] / "model.pt").exists())
        if run_ok:
            specs.append((n, "std", n))
    for kind, tag in (("orient", "orient"), ("fuller", "orient_fuller")):
        base = ROOT / "runs" / tag / "full"
        if base.is_dir():
            for arm in sorted(p.name for p in base.iterdir() if (p / "full/model.pt").exists()):
                specs.append((f"{kind}_{arm}", kind, arm))
    if cohort is not None and pid is not None:
        specs += [(n, "heldout", str(run)) for n, run in heldout_runs(cohort, pid).items()]
    if only:
        specs = [s for s in specs if s[0] in only]
    return [Model(n, k, key, device) for n, k, key in specs]


# ---------------------------------------------------------------------------------------------------------- helpers
def uniform(w):
    """Wrist samples of one unit on a uniform 100 Hz grid (linear interpolation over gaps); returns t0, xyz, n_gaps, max_gap."""
    t = w.time_s.to_numpy(float)
    xyz = w[["x", "y", "z"]].to_numpy(float)
    d = np.diff(t)
    gaps = d > 1.5 / FS_IN
    if not gaps.any():
        return t[0], xyz, 0, float(d.max()) if len(d) else 0.0
    grid = t[0] + np.arange(int(round((t[-1] - t[0]) * FS_IN)) + 1) / FS_IN
    xyz = np.column_stack([np.interp(grid, t, xyz[:, k]) for k in range(3)])
    return t[0], xyz, int(gaps.sum()), float(d.max())


def merge_spans(spans):
    """Union of [start, end] intervals.  The reference levels nest -- every MicroWB bout lies inside a
    ContinuousWalkingPeriod, and most repeat its interval exactly -- so a multi-level reference must be unioned,
    not concatenated, or the same walking is counted twice in bout_s, ref_steps and the per-bout table."""
    out = []
    for a, b in sorted((float(a), float(b)) for a, b in spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def inside(t, spans, pad=PAD_S):
    m = np.zeros(len(t), bool)
    for a, b in spans:
        i0, i1 = np.searchsorted(t, [a - pad, b + pad])
        m[i0:i1] = True
    return m


def plv(x, t):
    i = np.searchsorted(t, x) - 1
    ok = (i >= 0) & (i < len(t) - 1)
    i, x = i[ok], x[ok]
    if len(x) < 5:
        return np.nan
    ph = 2 * np.pi * (x - t[i]) / (t[i + 1] - t[i])
    return float(np.abs(np.exp(1j * ph).mean()))


def best_lag(a, b, max_lag):
    """Lag L (samples) maximising corr(a[t], b[t - L]) within +-max_lag; returns L, r(L), r(0)."""
    a, b = (a - a.mean()) / (a.std() + 1e-12), (b - b.mean()) / (b.std() + 1e-12)
    n, rs = len(a), {}
    for L in range(-max_lag, max_lag + 1):
        if L >= 0:
            rs[L] = float(np.dot(a[L:], b[:n - L]) / (n - abs(L)))
        else:
            rs[L] = float(np.dot(a[:n + L], b[-L:]) / (n - abs(L)))
    L = max(rs, key=rs.get)
    return L, rs[L], rs[0]


def alignment(unit, session, t0, xyz, p_all3, fs, ic_t, spans):
    rows = []
    dur = len(xyz) / FS_IN
    seg = 900.0
    vm = np.linalg.norm(xyz, axis=1)
    n1 = int(dur)
    act = vm[:n1 * int(FS_IN)].reshape(n1, int(FS_IN)).std(axis=1) if n1 else np.array([])
    tsec = t0 + np.arange(n1) + 0.5
    ind = inside(tsec, spans, pad=0.0).astype(float)
    tm = t0 + np.arange(len(p_all3)) / fs
    for s0 in np.arange(0, max(dur, 1), seg):
        a, b = t0 + s0, t0 + min(s0 + seg, dur)
        k = ic_t[(ic_t >= a) & (ic_t < b)]
        if len(k) < 30:
            continue
        i0, i1 = np.searchsorted(tm, [a, b])
        g = np.zeros(i1 - i0)
        sd = 0.1 * fs
        for e in (k - a) * fs:
            lo, hi = int(max(0, e - 4 * sd)), int(min(len(g), e + 4 * sd + 1))
            idx = np.arange(lo, hi)
            g[lo:hi] += np.exp(-0.5 * ((idx - e) / sd) ** 2)
        Lf, rf, rf0 = best_lag(p_all3[i0:i1], g, int(3 * fs))
        # mid: step RATE (both smoothed with a Gaussian, sd 1 s) -> no one-step ambiguity; used for offset and drift
        ker = np.exp(-0.5 * (np.arange(-4 * fs, 4 * fs + 1) / fs) ** 2)
        Lm, rm, rm0 = best_lag(np.convolve(p_all3[i0:i1], ker, "same"), np.convolve(g, ker, "same"), int(10 * fs))
        j0, j1 = int(s0), int(min(s0 + seg, n1))
        Lc, rc, rc0 = best_lag(act[j0:j1], ind[j0:j1], 120) if j1 - j0 > 300 and ind[j0:j1].std() > 0 else (np.nan,) * 3
        rows.append(dict(session=session, unit=unit, seg_start_s=s0, n_ref_steps=len(k), fine_lag_s=Lf / fs, fine_r=rf,
                         fine_r0=rf0, mid_lag_s=Lm / fs, mid_r=rm, mid_r0=rm0, coarse_lag_s=Lc, coarse_r=rc, coarse_r0=rc0))
    return rows


# -------------------------------------------------------------------------------------------------------- per unit
def ref_epochs(t0, n_sec, esec, spans, any_spans, ic_t):
    """One system's reference arrays on the 1 s epoch grid, as stored in <stem>_epochs.npz.

    cov        seconds of this epoch covered by a CWP bout (detection calls an epoch walking at >= 0.5)
    any        a bout of ANY level within 2 s, so 'not walking' can exclude the edges of unused bout levels
    ref_steps  reference initial contacts falling in the epoch

    Shared with analysis/stepcount_tvs.py so both write the same grid; detection_table() reads only these keys
    plus mass|<model>.
    """
    cov = np.zeros(n_sec)
    for a, b in spans:
        lo, hi = int(max(0, np.floor(a - t0))), int(min(n_sec, np.ceil(b - t0)))
        for s in range(lo, hi):
            cov[s] += max(0.0, min(b, esec[s] + 1) - max(a, esec[s]))
    return {"cov": cov.astype(np.float16), "any": inside(esec + 0.5, any_spans, pad=2.0),
            "ref_steps": np.histogram(ic_t - t0, np.arange(n_sec + 1))[0].astype(np.int16)}


def score_unit(session, unit, w, wb, ics, models, epochs, info, levels=(CWP,)):
    t0, xyz, n_gaps, max_gap = uniform(w)
    dur = len(xyz) / FS_IN
    probs = {}
    for m in models:
        for name, p in m.probs(xyz).items():
            probs[name] = (p, m.fs, m.lw, m.in_training_tvs_lab, name == m.name)
    bouts, units = [], []
    systems = sorted(wb.system.unique()) if len(wb) else []
    n_sec = int(np.ceil(dur))
    esec = t0 + np.arange(n_sec)
    ep = {"t0": np.asarray(t0)}
    for sysn in systems:
        cw = wb[(wb.system == sysn) & wb.level.isin(levels)].sort_values("start_s")
        cw = cw.drop_duplicates(["start_s", "end_s"])
        anyb = wb[wb.system == sysn]
        ic = ics[(ics.system == sysn) & ics.level.isin(levels)]
        spans = merge_spans(zip(cw.start_s, cw.end_s))
        any_spans = merge_spans(zip(anyb.start_s, anyb.end_s))
        ic_t = np.unique(np.round(ic.time_s.to_numpy(float), 3))
        for k, v in ref_epochs(t0, n_sec, esec, spans, any_spans, ic_t).items():
            ep[f"{sysn}|{k}"] = v
        for name, (p, fs, lw, intr, primary) in probs.items():
            from step_counting.inference import peak_steps
            tm = t0 + np.arange(len(p)) / fs
            pk = tm[peak_steps(p, fs)]
            m_in, m_any = inside(tm, spans), inside(tm, any_spans)
            units.append(dict(session=session, unit=unit, system=sysn, model=name, in_training_tvs_lab=intr,
                              duration_s=dur, n_gaps=n_gaps, max_gap_s=max_gap, bout_s=float(sum(b - a for a, b in spans)),
                              ref_steps=len(ic_t), mass_in=float(p[m_in].sum() / lw), mass_out=float(p[~m_any].sum() / lw),
                              mass_all=float(p.sum() / lw), peaks_in=int(inside(pk, spans).sum()),
                              peaks_out=int((~inside(pk, any_spans)).sum()), out_s=float((~m_any).sum() / fs)))
            if not primary:
                continue
            if sysn == systems[0]:
                ep[f"mass|{name}"] = (np.histogram(tm - t0, np.arange(n_sec + 1), weights=p)[0] / lw).astype(np.float16)
            for b in cw.itertuples():
                mb = inside(tm, [(b.start_s, b.end_s)])
                pb = pk[(pk >= b.start_s - PAD_S) & (pk <= b.end_s + PAD_S)]
                kb = ic_t[(ic_t >= b.start_s - 0.01) & (ic_t <= b.end_s + 0.01)]
                bouts.append(dict(session=session, unit=unit, system=sysn, wb=b.wb, level=b.level, start_s=b.start_s, duration=b.duration,
                                  ref_steps=len(kb), ref_cadence=b.cadence, ref_speed=b.walking_speed,
                                  ref_stride_length=b.stride_length, model=name, in_training_tvs_lab=intr,
                                  mass=float(p[mb].sum() / lw), peaks=len(pb), plv=plv(pb, kb)))
    for sysn in systems:
        if sysn != "INDIP":
            continue
        cw = wb[(wb.system == sysn) & wb.level.isin(levels)]
        ic_t = np.unique(np.round(ics[(ics.system == sysn) & ics.level.isin(levels)].time_s.to_numpy(float), 3))
        if "all3" in probs:
            p, fs = probs["all3"][0], probs["all3"][1]
            info["align"] += alignment(unit, session, t0, xyz, p, fs, ic_t, merge_spans(zip(cw.start_s, cw.end_s)))
    epochs[f"{session}|{unit}"] = ep
    return bouts, units


def run_participant(a, cohort, pid, models):
    src = a.tvs / cohort / pid
    dst = a.out / "per_participant"
    stem = dst / f"{cohort}_{pid}{a.tag}"
    if Path(f"{stem}_done.json").exists() and not a.force:
        print(f"{cohort} {pid}: done", flush=True)
        return
    dst.mkdir(parents=True, exist_ok=True)
    info = dict(align=[])
    bouts, units, epochs = [], [], {}
    for session in ("free_living", "lab"):
        d = src / session
        w = read(d / "wrist.csv.gz")
        if w.empty:
            continue
        wb, ics = read(d / "wb.csv.gz"), read(d / "ics.csv.gz")
        for unit, wu in w.groupby("unit", sort=False):
            wbu = wb[wb.unit == unit] if len(wb) else wb
            icu = ics[ics.unit == unit] if len(ics) else ics
            if wbu.empty or len(wu) < FS_IN * 2:
                continue
            b, u = score_unit(session, unit, wu, wbu, icu, models, epochs, info, REF_LEVELS[a.ref_levels])
            bouts += b
            units += u
            print(f"  {cohort} {pid} {session} {unit}: {len(wu) / FS_IN / 60:.1f} min", flush=True)
    key = f"{cohort}_{pid}"
    if not units and key not in NO_WRIST:
        absent = [s for s in ("free_living", "lab") if not (src / s / "wrist.csv.gz").exists()]
        raise RuntimeError(
            f"{key}: scored no unit rows"
            + (f"; wrist.csv.gz absent for {', '.join(absent)}" if absent else
               "; wrist data present but no unit met the bout/length requirements")
            + f". Failing rather than writing an empty {key}_done.json, because a missing "
              f"transfer and a participant with no wrist device are indistinguishable once "
              f"that file exists. If this participant genuinely has no wrist IMU, add "
              f"{key!r} to NO_WRIST.")

    meta = pd.read_csv(src / "info.csv").iloc[0].to_dict()
    for df, name in ((bouts, "bouts"), (units, "units"), (info["align"], "align")):
        out = pd.DataFrame(df)
        out.insert(0, "id", pid)
        out.insert(0, "cohort", cohort)
        out.to_csv(f"{stem}_{name}.csv.gz", index=False)
    np.savez_compressed(f"{stem}_epochs.npz", **{f"{k}|{kk}": v for k, ep in epochs.items() for kk, v in ep.items()})
    Path(f"{stem}_done.json").write_text(json.dumps(dict(cohort=cohort, id=pid, wrist=meta.get("wrist"),
                                                         handedness=meta.get("handedness"), walking_aid=meta.get("walking_aid"),
                                                         models=[m.name for m in models]), default=str))
    print(f"{cohort} {pid}: {len(bouts)} bout rows, {len(units)} unit rows", flush=True)


# ------------------------------------------------------------------------------------------------------- summarise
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


def detection_table(pp, session="free_living", system="INDIP"):
    """Per participant x model: 1 s epochs; reference walking = >= 50 % inside a CWP bout, not walking = no bout of any
    level within 2 s; method walking = >= 1 step (probability mass) in the centred 3 s neighbourhood."""
    rows = []
    for f in sorted(pp.glob("*_epochs.npz")):
        cohort, pid = f.name.split("_")[:2]
        z = np.load(f)
        units = sorted({k.split("|")[1] for k in z.files if k.startswith(session + "|")})
        acc = {}
        for u in units:
            pre = f"{session}|{u}|"
            if pre + f"{system}|cov" not in z.files:
                continue
            walk = z[pre + f"{system}|cov"].astype(float) >= 0.5
            rest = ~z[pre + f"{system}|any"]
            for k in z.files:
                if not k.startswith(pre + "mass|"):
                    continue
                m = k.split("|")[-1]
                mm = np.convolve(z[k].astype(float), np.ones(3), "same") >= 1.0
                tp, fn = int((mm & walk).sum()), int((~mm & walk).sum())
                tn, fp = int((~mm & rest).sum()), int((mm & rest).sum())
                a = acc.setdefault(m, [0, 0, 0, 0])
                a[0] += tp; a[1] += fn; a[2] += tn; a[3] += fp
        for m, (tp, fn, tn, fp) in acc.items():
            se, sp = tp / max(1, tp + fn), tn / max(1, tn + fp)
            rows.append(dict(cohort=cohort, id=pid, model=m, sens=se, spec=sp, bal_acc=(se + sp) / 2,
                             walk_s=tp + fn, rest_s=tn + fp))
    return pd.DataFrame(rows)


MID_MAX_LAG_S = 10.0   # the mid-lag search bound in alignment(); |mid lag| at the bound means the true lag is outside it


def unit_flags(al):
    """Per-unit clock-alignment QC (see docs/free_living_benchmark.md section 3).

    A unit is flagged if its median |coarse lag| > 5 s, its median |mid lag| > 1 s, or its mid lag drifts.
    The drift test is noise-aware: free-living units give a median of 5 usable segments over ~2 h, so the
    standard error of the fitted slope (median ~0.49 s/h) is about five times the 0.1 s/h threshold the
    spec originally named, and a fixed threshold flags ~80% of units on noise alone. Drift therefore counts
    only when the slope exceeds 0.1 s/h AND differs from zero at |t| > 2. The fixed-threshold verdict is kept
    as f_drift_fixed so the amendment stays auditable."""
    out = []
    for (co, pid, unit), g in al.groupby(["cohort", "id", "unit"]):
        g = g.sort_values("seg_start_s")
        mid = g.dropna(subset=["mid_lag_s"])
        med_mid = float(np.nanmedian(np.abs(g.mid_lag_s))) if len(mid) else np.nan
        med_coarse = float(np.nanmedian(np.abs(g.coarse_lag_s))) if g.coarse_lag_s.notna().any() else np.nan
        b = se = t = np.nan
        if len(mid) >= 3:
            x, y = mid.seg_start_s.values / 3600.0, mid.mid_lag_s.values
            sxx = float(((x - x.mean()) ** 2).sum())
            if sxx > 0:
                b, a0 = np.polyfit(x, y, 1)
                resid = y - (b * x + a0)
                s2 = float((resid ** 2).sum()) / (len(x) - 2)
                se = float(np.sqrt(s2 / sxx))
                t = b / se if se > 0 else np.nan
        out.append(dict(cohort=co, id=pid, unit=unit, n_seg=len(g), n_seg_mid=len(mid),
                        span_h=float(g.seg_start_s.max() - g.seg_start_s.min()) / 3600.0,
                        med_abs_coarse_s=med_coarse, med_abs_mid_s=med_mid,
                        drift_s_per_h=b, drift_se=se, drift_t=t))
    f = pd.DataFrame(out)
    if f.empty:
        return f
    f["f_coarse"] = f.med_abs_coarse_s > 5
    f["f_mid"] = f.med_abs_mid_s > 1
    f["f_saturated"] = f.med_abs_mid_s >= MID_MAX_LAG_S - 1e-9   # lag outside the +-10 s search window
    f["f_drift"] = (f.drift_s_per_h.abs() > 0.1) & (f.drift_t.abs() > 2)
    f["f_drift_fixed"] = f.drift_s_per_h.abs() > 0.1             # the spec's original, noise-dominated test
    f["flagged"] = f[["f_coarse", "f_mid", "f_drift"]].any(axis=1)
    return f


def align_report(f):
    if f.empty:
        return "free-living alignment: no units with usable segments"
    n = len(f)
    return ("free-living alignment QC, per unit (n=%d with a segment of >=100 reference steps)\n"
            "  flagged %d (%.0f%%): coarse |lag| > 5 s %d, mid |lag| > 1 s %d, drift %d "
            "(of which lag outside the +-10 s search window: %d)\n"
            "  drift slope SE: median %.3f s/h vs the 0.1 s/h threshold; the fixed threshold alone "
            "would flag %d units (%.0f%%), %d of them with a slope indistinguishable from zero"
            % (n, int(f.flagged.sum()), 100 * f.flagged.mean(), int(f.f_coarse.sum()), int(f.f_mid.sum()),
               int(f.f_drift.sum()), int(f.f_saturated.sum()), float(f.drift_se.median()),
               int(f.f_drift_fixed.sum()), 100 * f.f_drift_fixed.mean(),
               int((f.f_drift_fixed & ~f.f_drift).sum())))


# The protocol's section 7 fixes the comparisons and asks for a Holm correction over them.  Three families:
# tiers A-C against all3; the augmentation arms against orient_xyz; each tier E arm against its tier A
# counterpart.  Holm is applied ONCE over the union of all three, which is the conservative reading of
# "Holm correction over the pre-specified comparisons (...; ...; ...)".
AUG_ARMS = ("orient_xyz_mirror", "orient_xyz_rot", "orient_xyz_vm", "orient_xyz_vm_mirror",
            "orient_xyz_place8", "orient_xyz_place16")
FAMILIES = (
    ("tiers A-C vs all3", "all3",
     ("clemson", "oxwalk", "combined", "orient_xyz", "released_clemson", "released_oxwalk",
      "stepcount_ssl", "stepcount_rf")),
    ("augmentation vs orient_xyz", "orient_xyz", AUG_ARMS),
) + tuple(
    (f"tier E vs tier A ({arm})", f"orient_{arm}", (f"orient_fl_cv_{arm}", f"orient_fl_loco_{arm}"))
    for arm in ("xyz", "xyz_place16", "xyz_vm_mirror"))


def holm(p):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    run, out = 0.0, np.empty(len(p))
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        out[j] = min(1.0, run)
    return out


def boot_p(diff):
    """Two-sided bootstrap p for 'the difference is zero', from B resampled differences."""
    b = len(diff)
    lo = (np.sum(diff <= 0) + 1) / (b + 1)
    hi = (np.sum(diff >= 0) + 1) / (b + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def prespecified(part, out, value="ape_mass_in", session="free_living", system="INDIP", name="summary_prespecified"):
    """The protocol's paired comparisons, with participant-bootstrap CIs and one Holm correction over all of them.

    value="ape_mass_in" is the registered analysis: section 7 defines the comparisons on the primary endpoint.
    Re-running the same families on "ape_mass_all" (sensitivity analysis (iii)'s endpoint) is NOT registered --
    it was added once the whole-recording result showed the primary endpoint has no false-positive term and so
    ranks liberal detectors first.  Each endpoint gets its own Holm correction over its own 20 comparisons; the
    two sets are not pooled, and the unregistered one must be labelled as such wherever it is reported."""
    piv, draws = _draws(part, value, session, system)
    cols = list(piv.columns)
    rows = []
    for fam, ref, members in FAMILIES:
        if ref not in cols:
            continue
        r = cols.index(ref)
        for m in members:
            if m not in cols:
                continue
            j = cols.index(m)
            d = draws[:, j] - draws[:, r]
            obs = float(np.nanmean(piv.iloc[:, j]) - np.nanmean(piv.iloc[:, r]))
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            rows.append(dict(family=fam, model=m, vs=ref, delta=obs, lo=lo, hi=hi, p=boot_p(d)))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df.p)
        df["sig_holm"] = df.p_holm < 0.05
    df.to_csv(out / f"{name}.csv", index=False)
    return df


def sensitivity(units, meta, align, out):
    """The protocol's sensitivity analyses (i) and (iv), beside the primary.  (ii) needs its own scoring run
    (--ref_levels cwp_micro), and is a null -- MicroWB nests inside CWP, so the union is CWP; see REF_LEVELS.
    (iii) is the MAPE_all column of the main table."""
    flagged = unit_flags(align[(align.session == "free_living") & (align.n_ref_steps >= 100)])
    bad = set(map(tuple, flagged.loc[flagged.flagged, ["cohort", "id", "unit"]].astype(str).to_numpy()))
    key = list(zip(units.cohort.astype(str), units.id.astype(str), units.unit.astype(str)))
    keep_align = ~(pd.Series(key, index=units.index).isin(bad) & units.session.eq("free_living"))
    right = set(meta.loc[meta.wrist.fillna("").str.contains("RightWrist"), "id"])
    rows = []
    for name, u in (("primary", units),
                    ("(i) alignment-flagged units excluded", units[keep_align]),
                    ("(iv) right-wrist participants excluded", units[~units.id.astype(str).isin(right)])):
        t = participant_totals(u, meta)
        t = t[(t.session == "free_living") & (t.system == "INDIP")]
        g = t.groupby("model").agg(n=("id", "nunique"), MAPE=("ape_mass_in", "mean"),
                                   MAPE_all=("ape_mass_all", "mean")).reset_index()
        g.insert(0, "analysis", name)
        rows.append(g)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / "summary_sensitivity.csv", index=False)
    return df


def participant_totals(units, meta):
    """Per participant x model totals and their errors, the unit of analysis the protocol specifies."""
    part = units.groupby(["session", "system", "model", "in_training_tvs_lab", "cohort", "id"], as_index=False)[
        ["ref_steps", "mass_in", "peaks_in", "mass_out", "peaks_out", "out_s", "mass_all", "bout_s", "duration_s"]].sum()
    part = part[part.ref_steps > 0].merge(meta[["id", "wrist", "walking_aid"]], on="id", how="left")
    # mass_in is the primary endpoint (steps inside the reference bouts).  mass_all is every step the method
    # reports over the whole recording, against the same reference total: sensitivity analysis (iii), and the
    # only view in which steps invented outside the reference bouts are charged for.
    for k in ("mass_in", "peaks_in", "mass_all"):
        part[f"pe_{k}"] = 100 * (part[k] / part.ref_steps - 1)
        part[f"ape_{k}"] = part[f"pe_{k}"].abs()
    part["out_steps_per_h"] = part.mass_out / (part.out_s / 3600).clip(lower=1e-6)
    part["out_peaks_per_h"] = part.peaks_out / (part.out_s / 3600).clip(lower=1e-6)
    return part


B_BOOT, BOOT_SEED = 2000, 20261222


def _draws(part, value, session, system, B=B_BOOT, seed=BOOT_SEED):
    """(participants x models) of `value`, and B resampled column means.

    Participants are drawn once per (session, system) and the SAME draw is applied to every model, so the intervals
    are paired: a difference between two models uses the same resampled people in both, which is what makes the
    contrast intervals in contrasts() legitimate.
    """
    d = part[(part.session == session) & (part.system == system)]
    piv = d.pivot_table(index="id", columns="model", values=value, aggfunc="mean")
    idx = np.random.RandomState(seed).randint(0, len(piv), size=(B, len(piv)))
    return piv, np.nanmean(piv.to_numpy(float)[idx], axis=1)


def boot(part, value, stat):
    """Percentile participant-bootstrap CI for the mean of `value`, per session x system x model."""
    rows = []
    for ses, sysn in part[["session", "system"]].drop_duplicates().itertuples(index=False):
        piv, draws = _draws(part, value, ses, sysn)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        rows += [dict(session=ses, system=sysn, model=m, stat=stat, lo=lo[j], hi=hi[j])
                 for j, m in enumerate(piv.columns)]
    return pd.DataFrame(rows)


def contrasts(part, out, ref="stepcount_ssl"):
    """Each model's MAPE minus the reference model's, with a paired participant-bootstrap CI.

    An interval excluding 0 is a difference that survives resampling the participants; it says nothing about
    whether the two models were trained on comparable data (see in_training_tvs_lab, and tier E in the spec).
    """
    rows = []
    for value, stat in (("ape_mass_in", "MAPE"), ("ape_mass_all", "MAPE_all")):
        for ses, sysn in part[["session", "system"]].drop_duplicates().itertuples(index=False):
            piv, draws = _draws(part, value, ses, sysn)
            if ref not in piv.columns:
                continue
            r = list(piv.columns).index(ref)
            diff = draws - draws[:, [r]]
            obs = np.nanmean(piv.to_numpy(float), axis=0) - np.nanmean(piv[ref].to_numpy(float))
            lo, hi = np.nanpercentile(diff, [2.5, 97.5], axis=0)
            rows += [dict(session=ses, system=sysn, model=m, stat=stat, vs=ref, delta=obs[j], lo=lo[j], hi=hi[j])
                     for j, m in enumerate(piv.columns) if m != ref]
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary_contrasts.csv", index=False)
    return df


def summarise(a):
    pp = a.out / "per_participant"
    cat = lambda n: pd.concat([read(f) for f in sorted(pp.glob(f"*_{n}.csv.gz"))], ignore_index=True)  # noqa: E731
    units, bouts, align = cat("units"), cat("bouts"), cat("align")
    for df in (units, bouts, align):
        df["id"] = df["id"].astype(str)
    # One metadata record per participant, from the untagged run only: comparators (--models) and tagged runs
    # (--tag, e.g. tier E) write their own <stem>_done.json, and loading those too would duplicate every
    # participant in the merge below.  Name the files we want rather than denylisting each known tag.
    base = {f"{c}_{i}_done.json" for c, i in units[["cohort", "id"]].drop_duplicates().itertuples(index=False)}
    meta = pd.DataFrame([json.loads(f.read_text()) for f in sorted(pp.glob("*_done.json")) if f.name in base])
    meta["id"] = meta["id"].astype(str)
    if meta.id.duplicated().any() or not base <= {f"{c}_{i}_done.json" for c, i in meta[["cohort", "id"]].itertuples(index=False)}:
        raise SystemExit("summarise: expected exactly one untagged *_done.json per participant in " + str(pp))
    L = [f"{meta.shape[0]} participants scored"]

    # participant totals: free living vs INDIP, lab vs INDIP and vs Stereophoto
    part = participant_totals(units, meta)
    part.to_csv(a.out / "summary_participants.csv", index=False)
    g = part.groupby(["session", "system", "model", "in_training_tvs_lab"])
    s = g.agg(n=("id", "nunique"), MAPE=("ape_mass_in", "mean"), MPE=("pe_mass_in", "mean"),
              MAPE_peaks=("ape_peaks_in", "mean"), MPE_peaks=("pe_peaks_in", "mean"),
              MAPE_all=("ape_mass_all", "mean"), MPE_all=("pe_mass_all", "mean"),
              out_steps_per_h=("out_steps_per_h", "median"), out_peaks_per_h=("out_peaks_per_h", "median")).reset_index()
    ci = pd.concat([boot(part, "ape_mass_in", "MAPE"), boot(part, "ape_mass_all", "MAPE_all")], axis=0)
    s = s.merge(ci.pivot_table(index=["session", "system", "model"], columns="stat",
                               values=["lo", "hi"]).pipe(lambda d: d.set_axis(
                                   [f"{b}_{c}" for c, b in d.columns], axis=1)).reset_index(),
                on=["session", "system", "model"], how="left")
    s.to_csv(a.out / "summary_models.csv", index=False)
    con = contrasts(part, a.out)
    pre = prespecified(part, a.out)
    pre_all = prespecified(part, a.out, value="ape_mass_all", name="summary_prespecified_whole_recording")
    sens = sensitivity(units, meta, align, a.out)
    agree = []
    for (ses, sysn, model), d in part.groupby(["session", "system", "model"]):
        diff = d.mass_in - d.ref_steps
        agree.append(dict(session=ses, system=sysn, model=model, n=len(d), icc21=icc21(d.mass_in, d.ref_steps),
                          ba_bias=diff.mean(), ba_loa_lo=diff.mean() - 1.96 * diff.std(), ba_loa_hi=diff.mean() + 1.96 * diff.std()))
    agree = pd.DataFrame(agree)
    agree.to_csv(a.out / "summary_agreement.csv", index=False)
    det = detection_table(pp)
    det.to_csv(a.out / "summary_detection.csv", index=False)
    coh = part.groupby(["session", "system", "model", "cohort"]).ape_mass_in.mean().unstack()
    coh.to_csv(a.out / "summary_by_cohort.csv")

    # bout level: cadence agreement and phase-locking, by bout length
    bouts["dur_bin"] = pd.cut(bouts.duration, [0, 10, 30, 60, np.inf], labels=["<10 s", "10-30 s", "30-60 s", ">60 s"])
    bouts["cad_mass"] = 60 * bouts.mass / bouts.duration
    bouts["cad_err"] = bouts.cad_mass - bouts.ref_cadence
    bs = bouts.groupby(["session", "system", "model", "dur_bin"], observed=True).agg(
        n=("ref_steps", "size"), ref=("ref_steps", "sum"), mass=("mass", "sum"), peaks=("peaks", "sum"),
        cad_bias=("cad_err", "median"), cad_mae=("cad_err", lambda x: x.abs().median()), plv=("plv", "median")).reset_index()
    bs["pe"] = 100 * (bs.mass / bs.ref - 1)
    bs.to_csv(a.out / "summary_bouts.csv", index=False)
    align = align[align.n_ref_steps >= 100]          # fewer steps: the lag estimates are noise (see the spec)
    al = align.groupby(["session"]).agg(segments=("fine_lag_s", "size"), fine_lag_median=("fine_lag_s", "median"),
                                        fine_lag_iqr=("fine_lag_s", lambda x: x.quantile(.75) - x.quantile(.25)),
                                        fine_r=("fine_r", "median"), mid_lag_median=("mid_lag_s", "median"),
                                        mid_abs_gt1=("mid_lag_s", lambda x: float((x.abs() > 1).mean())),
                                        coarse_lag_median=("coarse_lag_s", "median"),
                                        coarse_abs_gt5=("coarse_lag_s", lambda x: float((x.abs() > 5).mean())))
    al.to_csv(a.out / "summary_align.csv")
    flags = unit_flags(align[align.session == "free_living"])
    flags.to_csv(a.out / "summary_align_flags.csv", index=False)
    drift = flags.set_index(["cohort", "id", "unit"]).drift_s_per_h
    drift.reset_index().to_csv(a.out / "summary_drift.csv", index=False)
    pd.set_option("display.width", 220)
    L += ["", "=== clock alignment (lag of the wrist stream vs INDIP; + = wrist late) ===", al.round(3).to_string(),
          align_report(flags),
          "", "=== participant level (MAPE %, mean over participants, 95% participant-bootstrap CI) ===",
          "  MAPE = steps inside CWP bouts (pre-specified).  MAPE_all = every step reported over the whole recording,",
          "  against the same reference total, so steps outside the reference bouts are charged for.",
          s.round(1).to_string(index=False),
          "", "=== MAPE difference vs stepcount_ssl (paired bootstrap; free living / INDIP; - = better) ===",
          con[(con.session == "free_living") & (con.system == "INDIP")].round(1).to_string(index=False),
          "", "=== pre-specified comparisons (protocol section 7), Holm over all families ===",
          "  Registered endpoint: steps inside CWP bouts (ape_mass_in).",
          pre.round(3).to_string(index=False),
          "", "=== the same families on the WHOLE-RECORDING endpoint (ape_mass_all) -- NOT PRE-REGISTERED ===",
          "  Section 7 defines these comparisons on the primary endpoint only.  This repeat was added after the",
          "  whole-recording result showed the primary endpoint charges nothing for steps outside the reference",
          "  bouts.  Holm is applied within this table, separately from the registered one above.  Report it as",
          "  an unregistered secondary analysis, never in place of the registered table.",
          pre_all.round(3).to_string(index=False),
          "", "=== sensitivity analyses (free living / INDIP; MAPE %) ===",
          sens.pivot_table(index="model", columns="analysis", values=["MAPE", "MAPE_all"]).round(1).to_string(),
          "", "=== agreement of participant totals (free living / lab) ===",
          agree.round(2).to_string(index=False), "", "=== walking detection, 1 s epochs (free living, INDIP) ===",
          det.groupby("model")[["sens", "spec", "bal_acc"]].mean().round(3).to_string(), "", "=== by cohort, MAPE % ===", coh.round(1).to_string(),
          "", "=== bouts by duration ===", bs.round(2).to_string(index=False)]
    (a.out / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tvs", type=Path, default=ROOT / "data/tvs")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/cache/tvs_eval")
    ap.add_argument("--task", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models", nargs="+", default=None, help="subset of model names (default: all found)")
    ap.add_argument("--tag", default="", help="suffix for the per-participant files, e.g. _orientfl for the tier E "
                                              "run, so it does not overwrite the main one (summarise pools them all)")
    ap.add_argument("--ref_levels", choices=sorted(REF_LEVELS), default="cwp",
                    help="reference bout levels counted as walking: cwp (the protocol's primary analysis) or "
                         "cwp_micro (sensitivity analysis (ii), which is a null here -- MicroWB nests inside CWP, "
                         "see REF_LEVELS).  A cwp_micro run must use its own --out directory: the model names are "
                         "the same, so summarise would pool the two.")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.summarise:
        return summarise(a)
    ps = participants(a.tvs)
    if a.list:
        for i, (c, p) in enumerate(ps, 1):
            print(i, c, p)
        return print(f"{len(ps)} participants")
    task = a.task or int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    if not 1 <= task <= len(ps):
        raise SystemExit(f"task {task} outside 1..{len(ps)}")
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    cohort, pid = ps[task - 1]
    models = load_models(a.device, a.models, cohort, pid)
    print("models:", [m.name for m in models], flush=True)
    if not models:
        return print(f"{cohort} {pid}: no model holds this participant out; nothing to score", flush=True)
    run_participant(a, cohort, pid, models)


if __name__ == "__main__":
    main()
