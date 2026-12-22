"""Does the INDIP reference cover the whole free-living recording, or only part of it?

The free-living accuracy tables rest on an assumption: a step a method reports outside every INDIP bout is spurious.
That holds only if INDIP was labelling throughout, so that a gap between bouts means "not walking" rather than
"not observed".  If the reference stops early, or leaves long unlabelled stretches, then some out-of-bout steps are
real walking and the whole-recording endpoint (MAPE_all in tvs_eval.summarise) overstates the error.

Reports, per participant x unit, free living, INDIP:
  lead_s / trail_s    unlabelled time before the first bout and after the last
  span_frac           (last bout end - first bout start) / wrist duration
  gap_*               gaps between consecutive bouts of ANY level (CWP and MicroWB merged)
  enmo_*              a model-free look at what the out-of-bout time contains.  ENMO = mean | |a| - 1 | per second.
                      amb_frac is the share of out-of-bout seconds whose ENMO is at least the 25th percentile of
                      in-bout seconds: an upper bound on how much of that time could plausibly be unlabelled walking.

"Out of bout" here matches tvs_eval.detection_table exactly: no bout of any level within 2 s.

  python analysis/indip_coverage.py                 # writes analysis/cache/indip_coverage.csv
  python analysis/indip_coverage.py --summarise     # pools it and prints the report
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from tvs_eval import CWP, FS_IN, participants, read, ref_epochs, uniform  # noqa: E402


def merge(spans):
    """Union of [start, end) intervals, sorted."""
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def unit_row(cohort, pid, unit, wu, wbu):
    t0, xyz, n_gaps, max_gap = uniform(wu)
    dur = len(xyz) / FS_IN
    t_end = t0 + dur
    ind = wbu[wbu.system == "INDIP"]
    if ind.empty:
        return None
    spans = merge(list(zip(ind.start_s.astype(float), ind.end_s.astype(float))))
    cwp = merge(list(zip(*[ind[ind.level == CWP][c].astype(float) for c in ("start_s", "end_s")]))) \
        if len(ind[ind.level == CWP]) else []
    first, last = spans[0][0], spans[-1][1]
    gaps = np.array([spans[i + 1][0] - spans[i][1] for i in range(len(spans) - 1)], float)

    # 1 s epochs, same grid and the same 2 s margin as tvs_eval.detection_table
    n_sec = int(np.ceil(dur))
    esec = t0 + np.arange(n_sec)
    ep = ref_epochs(t0, n_sec, esec, [tuple(s) for s in cwp], [tuple(s) for s in spans], np.array([]))
    in_cwp = ep["cov"].astype(float) >= 0.5      # identical to tvs_eval.detection_table's "reference walking"
    rest = ~ep["any"]                            # ... and to its "not walking"
    enmo = np.abs(np.linalg.norm(xyz, axis=1) - 1.0)
    sec = np.minimum((np.arange(len(enmo)) / FS_IN).astype(int), n_sec - 1)
    e1 = np.bincount(sec, weights=enmo, minlength=n_sec) / np.maximum(1, np.bincount(sec, minlength=n_sec))
    thr = float(np.percentile(e1[in_cwp], 25)) if in_cwp.sum() else np.nan
    return dict(
        cohort=cohort, id=pid, unit=unit, duration_s=dur, n_gaps=n_gaps, max_sample_gap_s=max_gap,
        n_bouts=len(ind), n_cwp=int((ind.level == CWP).sum()), n_micro=int((ind.level != CWP).sum()),
        lead_s=first - t0, trail_s=t_end - last, span_frac=(last - first) / dur,
        covered_s=float(sum(b - a for a, b in spans)), cwp_s=float(sum(b - a for a, b in cwp)),
        gap_max_s=float(gaps.max()) if len(gaps) else np.nan,
        gap_med_s=float(np.median(gaps)) if len(gaps) else np.nan,
        gap_over_300s=int((gaps > 300).sum()), gap_over_600s=int((gaps > 600).sum()),
        rest_s=float(rest.sum()), in_cwp_s=float(in_cwp.sum()),
        enmo_in_med=float(np.median(e1[in_cwp])) if in_cwp.sum() else np.nan,
        enmo_rest_med=float(np.median(e1[rest])) if rest.sum() else np.nan,
        enmo_in_p25=thr,
        amb_frac=float((e1[rest] >= thr).mean()) if rest.sum() and np.isfinite(thr) else np.nan)


def summarise(path):
    d = pd.read_csv(path)
    p = d.groupby(["cohort", "id"]).agg(
        duration_h=("duration_s", lambda x: x.sum() / 3600), lead_s=("lead_s", "max"), trail_s=("trail_s", "max"),
        span_frac=("span_frac", "min"), gap_max_s=("gap_max_s", "max"), gap_over_600s=("gap_over_600s", "sum"),
        rest_h=("rest_s", lambda x: x.sum() / 3600), amb_frac=("amb_frac", "mean"),
        enmo_in_med=("enmo_in_med", "mean"), enmo_rest_med=("enmo_rest_med", "mean")).reset_index()
    L = [f"INDIP free-living coverage: {len(p)} participants, {len(d)} units",
         "",
         "=== is the reference on for the whole recording? ===",
         p[["duration_h", "lead_s", "trail_s", "span_frac", "gap_max_s", "gap_over_600s"]].describe().round(2).to_string(),
         "",
         f"  participants whose bouts span < 90 % of the recording: {int((p.span_frac < 0.9).sum())} of {len(p)}",
         f"  participants with an unlabelled gap > 10 min:          {int((p.gap_over_600s > 0).sum())} of {len(p)}",
         f"  participants with > 5 min unlabelled before the first bout: {int((p.lead_s > 300).sum())}",
         f"  participants with > 5 min unlabelled after the last bout:   {int((p.trail_s > 300).sum())}",
         "",
         "=== what is in the out-of-bout time? (ENMO, g) ===",
         p[["enmo_in_med", "enmo_rest_med", "amb_frac"]].describe().round(4).to_string(),
         "",
         f"  median ENMO in CWP bouts:  {p.enmo_in_med.median():.4f} g",
         f"  median ENMO out of bouts:  {p.enmo_rest_med.median():.4f} g"
         f"  ({100 * p.enmo_rest_med.median() / p.enmo_in_med.median():.0f} % of the in-bout level)",
         f"  out-of-bout seconds as active as the quietest quarter of walking: "
         f"median {100 * p.amb_frac.median():.1f} % (IQR {100 * p.amb_frac.quantile(.25):.1f}-"
         f"{100 * p.amb_frac.quantile(.75):.1f} %)",
         "",
         "  amb_frac is an UPPER bound on unlabelled walking: non-walking arm movement clears the threshold too."]
    print("\n".join(L))
    pathlib.Path(path).with_suffix(".txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tvs", type=pathlib.Path, default=ROOT / "data/tvs")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "analysis/cache/indip_coverage.csv")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    if a.summarise:
        return summarise(a.out)
    rows = []
    for cohort, pid in participants(a.tvs):
        d = a.tvs / cohort / pid / "free_living"
        w = read(d / "wrist.csv.gz")
        if w.empty:
            continue
        wb = read(d / "wb.csv.gz")
        if wb.empty:
            continue
        for unit, wu in w.groupby("unit", sort=False):
            wbu = wb[wb.unit == unit]
            if wbu.empty or len(wu) < FS_IN * 12:
                continue
            r = unit_row(cohort, pid, unit, wu, wbu)
            if r:
                rows.append(r)
        print(f"  {cohort} {pid}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    summarise(a.out)


if __name__ == "__main__":
    sys.exit(main())
