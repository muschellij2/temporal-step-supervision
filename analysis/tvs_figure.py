#!/usr/bin/env python
"""The benchmark's headline figure: MAPE with participant-bootstrap error bars on both endpoints.

Panel A  each model's free-living MAPE on the pre-registered in-bout endpoint and on the whole recording,
         with 95% participant-bootstrap CIs.  Same units on both, so one axis.
Panel B  the paired contrast against stepcount_ssl on each endpoint, with its own paired CI.  A contrast
         whose interval excludes 0 survives resampling the participants; the point of the panel is that
         orient_fl crosses from one side to the other, which no other model does.

Run after --summarise:   python analysis/tvs_figure.py --out analysis/cache/tvs_eval
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import pandas as pd                      # noqa: E402

# dataviz categorical slots 1 and 2 (light surface), used in fixed order, one hue per endpoint.
IN_BOUT, WHOLE = "#257de0", "#f47230"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#d8d8d8", "#ffffff"

# The models the protocol actually compares; the per-fold released_* rows are left out, they are not
# separate methods.  Order is fixed here and both panels reuse it, so colour never tracks rank.
MODELS = [
    ("orient_fl_cv_xyz", "orient_fl cv (E)", False),
    ("orient_fl_loco_xyz", "orient_fl loco (E)", False),
    ("orient_fl_cv_xyz_place16", "orient_fl cv place16 (E)", False),
    ("stepcount_ssl", "stepcount SSL (C)", False),
    ("stepcount_rf", "stepcount RF (C)", False),
    ("fuller_xyz_place8", "fuller place8 (F)", True),
    ("orient_xyz", "orient_xyz (A)", False),
    ("all3", "all3 (A)", False),
    ("combined", "combined (A)", False),
    ("clemson", "clemson (A)", False),
    ("oxwalk", "oxwalk (A)", False),
    ("released_oxwalk", "released oxwalk (B)", False),
    ("released_clemson", "released clemson (B)", False),
    ("eldernet", "ElderNet (D)", True),
]


def panel(ax, df, cols, title, xlabel, zero=False):
    ys = range(len(MODELS))
    for y, (m, _, _) in zip(ys, MODELS):
        ax.axhline(y, color=GRID, lw=0.5, zorder=0)
    for (val, lo, hi), colour, label, off in cols:
        xs, los, his, yy = [], [], [], []
        for y, (m, _, _) in zip(ys, MODELS):
            r = df[df.model == m]
            if r.empty:
                continue
            xs.append(float(r[val].iloc[0])); los.append(float(r[lo].iloc[0])); his.append(float(r[hi].iloc[0]))
            yy.append(y + off)
        ax.errorbar(xs, yy, xerr=[[a - b for a, b in zip(xs, los)], [b - a for a, b in zip(xs, his)]],
                    fmt="o", ms=5.5, lw=1.6, capsize=0, color=colour, label=label, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=0.8)
    if zero:
        ax.axvline(0, color=TEXT, lw=1.0, zorder=2)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([lab + ("  *" if insample else "") for _, lab, insample in MODELS], fontsize=8.5, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left", pad=8)
    ax.tick_params(axis="x", labelsize=8.5, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("analysis/cache/tvs_eval"))
    a = ap.parse_args()
    s = pd.read_csv(a.out / "summary_models.csv")
    s = s[(s.session == "free_living") & (s.system == "INDIP")]
    c = pd.read_csv(a.out / "summary_contrasts.csv")
    c = c[(c.session == "free_living") & (c.system == "INDIP")]
    ci = c[c.stat == "MAPE"].rename(columns={"delta": "d_in", "lo": "lo_in", "hi": "hi_in"})
    ca = c[c.stat == "MAPE_all"].rename(columns={"delta": "d_all", "lo": "lo_all", "hi": "hi_all"})
    con = ci.merge(ca[["model", "d_all", "lo_all", "hi_all"]], on="model", how="outer")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), facecolor=SURFACE,
                             gridspec_kw=dict(wspace=0.08, width_ratios=[1, 1]))
    for ax in axes:
        ax.set_facecolor(SURFACE)
    panel(axes[0], s,
          [(("MAPE", "MAPE_lo", "MAPE_hi"), IN_BOUT, "Inside reference bouts (pre-registered)", -0.16),
           (("MAPE_all", "MAPE_all_lo", "MAPE_all_hi"), WHOLE, "Whole recording", +0.16)],
          "A  Free-living MAPE, 95% participant-bootstrap CI", "MAPE (%)")
    panel(axes[1], con,
          [(("d_in", "lo_in", "hi_in"), IN_BOUT, None, -0.16),
           (("d_all", "lo_all", "hi_all"), WHOLE, None, +0.16)],
          "B  Difference vs stepcount SSL (paired)", "MAPE difference (pp);  < 0 = better", zero=True)
    axes[1].set_yticklabels([])
    leg = axes[0].legend(fontsize=8.5, loc="lower right", labelcolor=TEXT, framealpha=1.0,
                         facecolor=SURFACE, edgecolor="none")
    leg.set_zorder(5)
    fig.text(0.008, 0.015, "*  trained on these participants' data (not an independent comparison).  "
                           "n = 100 free-living participants, INDIP reference, B = 2000 participant resamples.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"tvs_endpoints.{ext}", dpi=200, facecolor=SURFACE)
    print("wrote", a.out / "tvs_endpoints.png")


if __name__ == "__main__":
    main()
