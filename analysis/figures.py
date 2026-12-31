"""The two figures the argument rests on.

  python analysis/figures.py            # -> analysis/fig_endpoints.{png,pdf}, analysis/fig_running.{png,pdf}

fig_endpoints  Reported steps against INDIP reference steps, one point per participant, one panel per endpoint.
               Two of the three cross the identity line between the panels: an undercount inside the bouts becomes
               an overcount over the recording, which is the benchmark's headline stated as a picture. Third panel: the matched
               held-out contrast (tier F vs tier E, same arm, differing only in whether TVS free living was in
               training), one segment per participant, which shows the same inversion causally within one arm.
fig_running    Reported cadence against true cadence on MAREA, one point per recording, small multiples by method.
               All four failure modes read at once: silence (oxwalk, stepcount_rf flat on zero), the walking-tempo
               lock (combined, flattening near 110), accuracy (stepcount_ssl, with_marea on the identity) and the
               ElderNet inversion (bending back down above ~140 steps/min).

Palette: slots 1-3 of the validated categorical palette (#257de0, #f47230, #00b894), which pass the all-pairs CVD
and normal-vision floors; the contrast WARN against white is answered by direct labels on every series.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "analysis" / "cache"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
RUN = {"indoor_run", "outdoor_run", "treadmill_run"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def identity(ax, lo, hi, label=None):
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    if label:
        ax.annotate(label, xy=(hi, hi), xytext=(-2, 4), textcoords="offset points",
                    ha="right", va="bottom", color=MUTED, fontsize=6.5)


# --------------------------------------------------------------------------------------- figure 1: the endpoints
def fig_endpoints():
    p = pd.read_csv(CACHE / "tvs_eval/fig_participants.csv")
    p = p[p.session == "free_living"]
    series = [("stepcount_ssl", "stepcount SSL", BLUE),
              ("all3", "all3", AQUA),
              ("orient_fl_cv_xyz_place16", "+ TVS free living (held out)", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))

    for ax, col, title, sub in (
            (axes[0], "mass_in", "Steps inside reference bouts", "the pre-registered endpoint"),
            (axes[1], "mass_all", "Steps over the whole recording", "sensitivity analysis (iii)")):
        hi = 9500
        for name, lab, c in series:
            d = p[p.model == name]
            ax.scatter(d.ref_steps, d[col], s=10, facecolor=c, edgecolor="white", linewidth=0.3,
                       alpha=.85, zorder=3, label=lab)
        ax.plot([0, hi], [0, hi], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.annotate("reported = reference", xy=(hi * .62, hi * .62), xytext=(3, -3),
                    textcoords="offset points", ha="left", va="top", color=MUTED, fontsize=6.5,
                    rotation=38, rotation_mode="anchor")
        # the inversion, stated: mean signed error per series, in its own colour
        for k, (name, lab, c) in enumerate(series):
            d = p[p.model == name]
            mpe = (100 * (d[col] / d.ref_steps - 1)).mean()
            ax.annotate(f"{lab}:  {mpe:+.0f}%", xy=(.035, .95 - .072 * k), xycoords="axes fraction",
                        color=c, fontsize=7.4, fontweight="bold", va="top")
        ax.set_xlim(0, hi); ax.set_ylim(0, hi)
        ax.set_xlabel("INDIP reference steps (participant total)")
        ax.set_ylabel("steps reported")
        ax.set_title(f"{title}\n{sub}", color=INK, loc="left", pad=8)
        tidy(ax)

    # panel 3: the matched contrast, one segment per participant
    ax = axes[2]
    a = p[p.model == "fuller_cv_xyz_place16"].set_index("id")
    b = p[p.model == "orient_fl_cv_xyz_place16"].set_index("id")
    both = a.index.intersection(b.index)
    ea = 100 * (a.loc[both, "mass_in"] / a.loc[both, "ref_steps"] - 1)
    eb = 100 * (b.loc[both, "mass_in"] / b.loc[both, "ref_steps"] - 1)
    aa = 100 * (a.loc[both, "mass_all"] / a.loc[both, "ref_steps"] - 1)
    ab = 100 * (b.loc[both, "mass_all"] / b.loc[both, "ref_steps"] - 1)
    for x, (u, v), c, lab in ((0, (ea, eb), ORANGE, "inside bouts"),
                              (1.15, (aa, ab), BLUE, "whole recording")):
        for s_, t in zip(u, v):
            ax.plot([x - .17, x + .17], [s_, t], color=c, lw=.4, alpha=.28, zorder=2)
        ax.plot([x - .17, x + .17], [u.mean(), v.mean()], color=c, lw=2.6, zorder=4,
                solid_capstyle="round")
        ax.scatter([x - .17, x + .17], [u.mean(), v.mean()], s=28, color=c, zorder=5,
                   edgecolor="white", linewidth=.6)
        ax.annotate(f"{lab}\n{u.mean():+.0f}% to {v.mean():+.0f}%", xy=(x, 88), ha="center",
                    va="top", color=c, fontsize=7.2, fontweight="bold")
    ax.axhline(0, color=MUTED, lw=.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate("no error", xy=(1.72, 0), xytext=(0, 3), textcoords="offset points",
                ha="right", va="bottom", color=MUTED, fontsize=6.5)
    ax.set_xticks([-.17, .17, .98, 1.32])
    ax.set_xticklabels(["lab\nonly", "+ free\nliving", "lab\nonly", "+ free\nliving"], fontsize=6.8)
    ax.set_xlim(-.5, 1.72); ax.set_ylim(-100, 100)
    ax.set_ylabel("signed % error vs INDIP total")
    ax.set_title(f"Adding free-living training data\nsame arm, both held out, n = {len(both)}",
                 color=INK, loc="left", pad=8)
    tidy(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"analysis/fig_endpoints.{ext}")
    print("wrote analysis/fig_endpoints.png / .pdf")


# ----------------------------------------------------------------------------------------- figure 2: running
def running_rows():
    """Per MAREA recording: true cadence and reported cadence, for every method."""
    rows = []
    c = pd.read_csv(CACHE / "marea_counts.csv")
    for _, r in c.iterrows():
        rows.append(dict(method=r.model, subject=r.subject, activity=r.activity,
                         true=60 * r.true / r.duration_s, pred=60 * r.mass / r.duration_s))
    cv = pd.concat([pd.read_csv(f) for f in sorted((CACHE / "cv_marea").glob("with_marea_fold*.csv"))])
    cv = cv[cv.cohort == "marea"]
    for _, r in cv.iterrows():
        rows.append(dict(method="with_marea", subject=r.subject, activity=r.activity,
                         true=60 * r.true / r.duration_s, pred=60 * r["mass"] / r.duration_s))
    # stepcount scores whole 10 s windows, so it does not cover the whole recording: a dropped tail
    # window is up to 10 s of a ~180 s run. Dividing its counts by the covered span while dividing the
    # reference by the full recording duration compares two different spans and biases every stepcount
    # percentage (it put SSL's running median at -5.3% instead of -2.0%). marea_stepcount.py already
    # counts reference events inside the span it actually scored; use that rather than recomputing.
    mr = pd.read_csv(CACHE / "marea_running.csv")
    # to_dict, not itertuples: the column is named `count`, which a namedtuple field would shadow
    for r in mr[mr.method.isin(("stepcount_ssl", "stepcount_rf"))].to_dict("records"):
        if not (r["covered_s"] > 0 and r["true"] > 0):
            continue
        rows.append(dict(method=r["method"], subject=r["subject"], activity=r["activity"],
                         true=60 * r["true"] / r["covered_s"],
                         pred=60 * r["count"] / r["covered_s"]))
    w = pd.read_csv(CACHE / "eldernet_marea_force/windows.csv.gz")
    w = w[w.pred_step_count.notna()]
    for (s_, cond), g in w.groupby(["subject", "condition"]):
        g = g.sort_values("start_s")
        nov = g[(g.start_s - g.start_s.iloc[0]) % 10 < 1e-6]
        if nov.ref_steps.sum() == 0:
            continue
        rows.append(dict(method="eldernet", subject=s_, activity=cond,
                         true=6 * nov.ref_steps.mean(), pred=6 * nov.pred_step_count.mean()))
    return pd.DataFrame(rows)


def fig_running():
    d = running_rows()
    d["run"] = d.activity.isin(RUN)
    d.to_csv(CACHE / "running_cadence.csv", index=False)   # the paper summarises this per method
    order = [("stepcount_ssl", "stepcount SSL"), ("with_marea", "U-Net + running data"),
             ("clemson", "clemson"), ("combined", "combined"),
             ("eldernet", "ElderNet (heads forced)"), ("stepcount_rf", "stepcount RF"),
             ("oxwalk", "oxwalk")]
    order = [(k, v) for k, v in order if k in set(d.method)]
    n = len(order)
    fig, axes = plt.subplots(1, n, figsize=(1.62 * n, 2.65), sharex=True, sharey=True)
    lo, hi = 70, 200
    for ax, (key, lab) in zip(np.atleast_1d(axes), order):
        g = d[d.method == key]
        identity(ax, lo, hi)
        ax.axvspan(140, hi, color="#f4f4f4", zorder=0)
        for isrun, c, mk in ((False, MUTED, "o"), (True, ORANGE, "o")):
            s = g[g.activity.isin(RUN)] if isrun else g[~g.activity.isin(RUN)]
            ax.scatter(s.true, s.pred, s=11, marker=mk, facecolor=c if isrun else "none",
                       edgecolor=c, linewidth=.7, alpha=.9, zorder=3)
        ax.set_xlim(lo, hi); ax.set_ylim(0, hi)
        ax.set_title(lab, color=INK, fontsize=7.5)
        ax.set_xticks([100, 150, 200])
        tidy(ax)
    np.atleast_1d(axes)[0].set_ylabel("reported cadence (steps/min)")
    fig.supxlabel("true cadence (steps/min)", fontsize=8, color=INK, y=0.02)
    np.atleast_1d(axes)[0].annotate("walking", xy=(0.04, 0.93), xycoords="axes fraction",
                                    color=MUTED, fontsize=6.5, fontweight="bold")
    np.atleast_1d(axes)[0].annotate("running", xy=(0.04, 0.84), xycoords="axes fraction",
                                    color=ORANGE, fontsize=6.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"analysis/fig_running.{ext}")
    print("wrote analysis/fig_running.png / .pdf")
    print(d.groupby("method").size().to_string())


if __name__ == "__main__":
    which = sys.argv[1:] or ["endpoints", "running"]
    if "endpoints" in which:
        fig_endpoints()
    if "running" in which:
        fig_running()
