"""Re-score ElderNet's TVS output in the schema analysis/tvs_eval.py and analysis/stepcount_tvs.py share, so it can be
pooled into the same tables (per_participant/<cohort>_<id>_eldernet_{units,bouts}.csv.gz, model eldernet).

analysis/eldernet_tvs.py writes window- and bout-level files of its own; its headline numbers are therefore not computed
the way every other method's are (steps inside CWP bouts padded by PAD_S, per participant). This adapter closes that gap.

Counting. ElderNet predicts a step count per 10 s window at a 1 s stride, so the windows overlap about tenfold and the
counts must NOT be summed: on CHF_2079 the naive sum is 5551 steps against a 1189-step reference. Each window is instead
read as a rate, pred_step_count / WINDOW_S steps per second spread over the window, and a span's count is that rate
integrated over the span. Where several windows cover an instant the rate is the mean over the windows that have a step
count; windows without one (ElderNet called them not walking) are left out of that mean rather than entered as zeros.
That matters: entering them as zeros dilutes every bout towards its edges and roughly halves a participant's total
(CHF_2079: 555 steps against a 1189-step reference, where gaitquality's own pipeline reports 1138). Checked against
gaitquality's own per-bout totals on CHF_2079, this estimator returns 151.7 / 24.8 / 48.6 steps where it reports
147 / 25 / 47.

One view, not two. The comparable view is the rate integrated over every CWP bout, the denominator every other method is
scored on, and a >= 10 s restriction is deliberately NOT baked in: summary_bouts.csv carries `duration` for every model,
so comparing on bouts of >= 10 s is a filter applied equally to all of them, which is the point of putting ElderNet in
this schema at all.

gaitquality's end-to-end pipeline (its own detected bouts, the configuration running about +0.1% against INDIP steps in
bouts >= 10 s and about -9.8% against all INDIP steps) is NOT reproduced here. It cannot be rebuilt from the cached
window files: gaitquality reports step counts for short bouts whose windows carry no step count at all in
<cohort>_<id>_fl_windows.csv.gz (CHF_2079 has bouts of 12, 10 and 10 s credited 16, 12 and 11 steps over windows that
are entirely empty), so any reconstruction here would be a guess at its internals dressed as a measurement. Those
end-to-end numbers stay where they are computed, in analysis/eldernet_tvs.py's own summary, and are quoted as a
pipeline-level figure rather than scored in this table.

ElderNet was fine-tuned on TVS, so both rows stay tier D (in-sample, best case) regardless of what they score.

  python analysis/eldernet_adapter.py --task 7       (default SLURM_ARRAY_TASK_ID; --all to loop over everyone)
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
from tvs_eval import CWP, FS_IN, PAD_S, inside, participants, plv, read, uniform  # noqa: E402

WINDOW_S = 10.0        # gaitquality WINDOW_SEC; windows advance 1 s at a time
GRID_HZ = 15.0         # integration grid, as in tvs_eval's epoch grid


def rate_grid(win, t0, dur):
    """Step rate (steps/s) on a GRID_HZ grid from overlapping window counts.

    win: frame with start_s (window start, same clock as t0) and pred_step_count (steps in that 10 s window).
    At an instant covered by k windows the rate is the mean of their individual rates, so a stretch covered
    uniformly integrates back to the window count rather than k times it. Only windows that carry a step count
    enter the mean; a window ElderNet called not walking has no count and is skipped, not read as zero steps
    (reading it as zero drags the mean down wherever walking and non-walking windows overlap, i.e. at every
    bout edge, and roughly halves short bouts).
    """
    n = int(np.ceil(dur * GRID_HZ))
    t = t0 + np.arange(n) / GRID_HZ
    if win.empty:
        return t, np.zeros(n)
    counted = win[win.pred_step_count.notna()]
    if counted.empty:
        return t, np.zeros(n)
    starts = counted.start_s.to_numpy(float)
    counts = counted.pred_step_count.to_numpy(float)
    i0 = np.searchsorted(t, starts)
    i1 = np.searchsorted(t, starts + WINDOW_S)
    # difference arrays: each window adds a constant over [i0, i1)
    dn = np.zeros(n + 1)
    dd = np.zeros(n + 1)
    np.add.at(dn, np.clip(i0, 0, n), counts / WINDOW_S)
    np.add.at(dn, np.clip(i1, 0, n), -counts / WINDOW_S)
    np.add.at(dd, np.clip(i0, 0, n), 1.0)
    np.add.at(dd, np.clip(i1, 0, n), -1.0)
    num, den = np.cumsum(dn)[:n], np.cumsum(dd)[:n]
    return t, np.divide(num, den, out=np.zeros(n), where=den > 0)


def mass(t, r, lo, hi):
    """Integrate the rate over [lo, hi]."""
    k = (t >= lo) & (t <= hi)
    return float(r[k].sum() / GRID_HZ)


def mass_spans(t, r, spans):
    if not spans:
        return 0.0
    return float(r[inside(t, spans)].sum() / GRID_HZ)


def score_participant(cohort, pid, tvs, eld, out, force=False):
    stem = out / "per_participant" / f"{cohort}_{pid}_eldernet"
    if pathlib.Path(f"{stem}_done.json").exists() and not force:
        print(f"{cohort} {pid}: done")
        return
    stem.parent.mkdir(parents=True, exist_ok=True)
    units, bouts_out = [], []
    for session, wfile in (("free_living", "fl_windows"), ("lab", "lab_windows")):
        wpath = eld / "per_participant" / f"{cohort}_{pid}_{wfile}.csv.gz"
        d = tvs / cohort / pid / session
        if not wpath.exists() or not (d / "wrist.csv.gz").exists():
            continue
        win_all = read(wpath)
        w = read(d / "wrist.csv.gz")
        if w.empty or win_all.empty:
            continue
        wb, ics = read(d / "wb.csv.gz"), read(d / "ics.csv.gz")
        for unit, wu in w.groupby("unit", sort=False):
            wbu = wb[wb.unit == unit] if len(wb) else wb
            icu = ics[ics.unit == unit] if len(ics) else ics
            win = win_all[win_all.unit == unit]
            if wbu.empty or win.empty:
                continue
            t0, xyz, n_gaps, max_gap = uniform(wu)
            dur = len(xyz) / FS_IN
            t, r = rate_grid(win, t0, dur)
            for name, rr in {"eldernet": r}.items():
                for sysn in sorted(wbu.system.unique()):
                    cw = wbu[(wbu.system == sysn) & (wbu.level == CWP)]
                    sysb = wbu[wbu.system == sysn]
                    spans = [(s - PAD_S, e + PAD_S) for s, e in zip(cw.start_s, cw.end_s)]
                    any_spans = list(zip(sysb.start_s, sysb.end_s))
                    ic_t = np.sort(icu[(icu.system == sysn) & (icu.level == CWP)].time_s.to_numpy(float))
                    tm = t0 + np.arange(int(dur * GRID_HZ)) / GRID_HZ
                    out_s = float((~inside(tm, any_spans)).sum() / GRID_HZ)
                    m_in = mass_spans(t, rr, spans)
                    m_out = float(rr[~inside(t, any_spans)].sum() / GRID_HZ)
                    units.append(dict(cohort=cohort, id=pid, session=session, unit=unit, system=sysn, model=name,
                                      in_training_tvs_lab=True, duration_s=dur, n_gaps=n_gaps, max_gap_s=max_gap,
                                      bout_s=float(cw.duration.sum()), ref_steps=len(ic_t), mass_in=m_in,
                                      mass_out=m_out, mass_all=float(rr.sum() / GRID_HZ),
                                      peaks_in=m_in, peaks_out=m_out, out_s=out_s))
                    for b in cw.itertuples():
                        kb = ic_t[(ic_t >= b.start_s - 0.01) & (ic_t <= b.end_s + 0.01)]
                        mb = mass(t, rr, b.start_s - PAD_S, b.end_s + PAD_S)
                        bouts_out.append(dict(cohort=cohort, id=pid, session=session, unit=unit, system=sysn, wb=b.wb,
                                              start_s=b.start_s, duration=b.duration, ref_steps=len(kb),
                                              ref_cadence=b.cadence, ref_speed=b.walking_speed,
                                              ref_stride_length=b.stride_length, model=name,
                                              in_training_tvs_lab=True, mass=mb, peaks=mb, plv=np.nan))
            print(f"  {cohort} {pid} {session} {unit}", flush=True)
    if not units:
        print(f"{cohort} {pid}: nothing to score")
        return
    pd.DataFrame(units).to_csv(f"{stem}_units.csv.gz", index=False)
    pd.DataFrame(bouts_out).to_csv(f"{stem}_bouts.csv.gz", index=False)
    pathlib.Path(f"{stem}_done.json").write_text(json.dumps(dict(cohort=cohort, id=pid,
                                                                 models=["eldernet"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tvs", type=pathlib.Path, default=ROOT / "data/tvs")
    ap.add_argument("--eldernet", type=pathlib.Path, default=ROOT / "analysis/cache/eldernet_tvs")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "analysis/cache/tvs_eval")
    ap.add_argument("--task", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ps = participants(a.tvs)
    if a.all:
        for cohort, pid in ps:
            score_participant(cohort, pid, a.tvs, a.eldernet, a.out, a.force)
        return
    task = a.task or int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    cohort, pid = ps[task - 1]
    score_participant(cohort, pid, a.tvs, a.eldernet, a.out, a.force)


if __name__ == "__main__":
    sys.exit(main())
