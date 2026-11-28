"""Figures other than the maps (docs/ANALYSIS_PLAN.md section 5; docs/DEVIATIONS.md D1).

  fig_forest_by_source     adjusted percentage-point differences from public facilities, by first source of care,
                           one panel per outcome, NFHS-5 and NFHS-4 side by side
  figS_districts_abx       ranked district empirical Bayes estimates with 95% credible intervals, antibiotic use
  figS_districts_orszinc   the same for ORS with zinc
Legends for the manuscript are written next to each figure as *_legend.txt.

Usage:  python -I src/06_figures.py      reads outputs/a1_adjusted_by_source.csv and outputs/a3_districts.csv
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "outputs")
FIG = os.path.join(OUT, "figures")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ROUND = {5: ("NFHS-5 (2019-21)", "#0072B2"), 4: ("NFHS-4 (2015-16)", "#E69F00")}   # validated pair (05_maps palette)
SOURCES = [("private_hospital_doctor", "Private hospital or doctor"), ("pharmacy", "Pharmacy"),
           ("community_health_worker", "Community health worker"), ("informal_other", "Informal or other"),
           ("no_care", "No advice or treatment")]
OUTCOMES = ["Antibiotic", "Antibiotic without ORS", "ORS", "ORS with zinc", "Antimotility drug"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK})


def save(fig, name, legend):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    with open(os.path.join(FIG, f"{name}_legend.txt"), "w", encoding="utf-8") as f:
        f.write(legend + "\n")
    plt.close(fig)


def forest():
    a = pd.read_csv(os.path.join(OUT, "a1_adjusted_by_source.csv"))
    missing = set(s for s, _ in SOURCES) - set(a["level"])
    if missing:
        raise SystemExit(f"levels not in a1_adjusted_by_source.csv: {missing}")
    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(15, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, oc in zip(axes, OUTCOMES):
        for k, (lev, _) in enumerate(SOURCES):
            for r, off in ((5, -0.15), (4, 0.15)):
                x = a[(a["round"] == r) & (a["outcome"] == oc) & (a["level"] == lev)]
                if x.empty:
                    continue
                x = x.iloc[0]
                y = k + off
                ax.plot([x["diff_low"], x["diff_high"]], [y, y], color=ROUND[r][1], lw=2, solid_capstyle="round")
                ax.plot(x["diff_pp"], y, "o", ms=6, color=ROUND[r][1], mec="white", mew=1.2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(oc, fontsize=9.5, weight="bold", loc="left")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Difference from public facility\n(percentage points)", fontsize=8)
    # common x-axis within each family of outcomes so that magnitudes compare across panels
    for group in (["Antibiotic", "Antibiotic without ORS", "Antimotility drug"], ["ORS", "ORS with zinc"]):
        sub = a[a["outcome"].isin(group) & (a["level"] != "public_facility")]
        lo, hi = sub["diff_low"].min(), sub["diff_high"].max()
        pad = 0.06 * (hi - lo)
        for ax, oc in zip(axes, OUTCOMES):
            if oc in group:
                ax.set_xlim(min(lo - pad, -1), max(hi + pad, 1))
    axes[0].set_yticks(range(len(SOURCES)), [lab for _, lab in SOURCES])
    axes[0].invert_yaxis()
    handles = [Line2D([], [], color=c, marker="o", lw=2, mec="white", label=lab) for lab, c in ROUND.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, "fig_forest_by_source",
         "Treatment of non-bloody diarrhoea by first source of care. Adjusted percentage-point differences (95% CIs) from "
         "public facilities, children under 5 years, NFHS-5 (2019-21) and NFHS-4 (2015-16). Survey-weighted logistic "
         "regression adjusted for child age, sex, birth order, mother's education, wealth quintile, caste or tribe, religion, "
         "residence and State; differences by marginal standardisation. The antibiotic, antibiotic-without-ORS and "
         "antimotility panels share one horizontal scale and the two ORS panels another. ORS, oral rehydration salts.")


def districts(m, col, label, name, national):
    """Ranked within State; States ordered by their median district estimate."""
    states = m.groupby("state_name")[f"eb_{col}"].median().sort_values(ascending=False).index.tolist()
    ncol = 6
    nrow = math.ceil(len(states) / ncol)
    lo, hi = m[f"cri_low_{col}"].min(), m[f"cri_high_{col}"].max()
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 1.9 * nrow), sharey=True,
                             gridspec_kw={"hspace": 0.6, "wspace": 0.06})
    fig.subplots_adjust(top=0.95)
    for ax, st in zip(axes.flat, states):
        x = m[m["state_name"] == st].sort_values(f"eb_{col}", ascending=False).reset_index(drop=True)
        flag = x["flag_high_abx"] if col == "abx" else x["flag_low_orszinc"]
        c = ["#B2182B" if f else "#6b6b6b" for f in flag]
        ax.vlines(x.index, x[f"cri_low_{col}"], x[f"cri_high_{col}"], colors=c, lw=0.8, alpha=0.7)
        ax.scatter(x.index, x[f"eb_{col}"], s=7, c=c, zorder=3, linewidths=0)
        ax.axhline(national, color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.set_title(f"{st} ({len(x)})", fontsize=7.5, loc="left")
        ax.set_xticks([])
        ax.set_xlim(-1, max(len(x), 4))
        ax.set_ylim(lo - 2, hi + 2)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
    for ax in list(axes.flat)[len(states):]:
        ax.axis("off")
    rule = "above" if col == "abx" else "below"
    handles = [Line2D([], [], color="#B2182B", marker="o", ms=4, lw=0.8, label=f"Flagged: posterior probability >= 0.9 {rule} national"),
               Line2D([], [], color="#6b6b6b", marker="o", ms=4, lw=0.8, label="Not flagged"),
               Line2D([], [], color=INK2, lw=0.7, ls=(0, (3, 2)), label=f"National value ({national:.1f}%)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False, fontsize=8)
    fig.supylabel(f"{label} (%)", fontsize=9)
    save(fig, name,
         f"{label} for non-bloody diarrhoea by district, NFHS-5 (2019-21). Three-level empirical Bayes estimates (districts "
         f"within States, States toward the national mean) with 95% credible intervals, districts ranked within State and "
         f"States ordered by median district estimate (number of districts in brackets). Children under 5 years with "
         f"non-bloody diarrhoea in the previous 2 weeks. Flags are screening results: allowing for clustering within "
         f"districts reduces their number (Supplementary Table S11).")


def dag():
    """Directed acyclic graph of the assumed relations (ADC recommends one for observational studies)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    nodes = {
        "src": (2.6, 3.0, "First source of care\n(exposure)", "#0072B2", "solid"),
        "out": (8.2, 3.0, "Treatment received\nantibiotic, ORS, zinc,\nantimotility drug (outcomes)", "#B2182B", "solid"),
        "child": (1.5, 5.4, "Child: age, sex,\nbirth order", INK2, "solid"),
        "hh": (5.5, 5.4, "Household: mother's education,\nwealth, caste or tribe,\nreligion, residence", INK2, "solid"),
        "state": (9.5, 5.4, "State\n(health system, supply)", INK2, "solid"),
        "ind": (1.9, 0.7, "Bloody diarrhoea, severe wasting\n(guideline indications)", INK2, "solid"),
        "sev": (6.9, 0.7, "Illness severity: fever, cough with\nfast breathing, dehydration,\nduration (partly measured)", INK2, "dashed"),
    }
    box = {}
    for k, (x, y, lab, col, ls) in nodes.items():
        w, h = (2.5, 0.95) if k not in ("hh", "sev", "out") else (3.1, 1.05)
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc="white",
                           ec=col, lw=1.6 if k in ("src", "out") else 1.0, ls=ls)
        ax.add_patch(p)
        ax.text(x, y, lab, ha="center", va="center", fontsize=8.5, color=INK, weight="bold" if k in ("src", "out") else "normal")
        box[k] = (x, y, w, h)

    def border(k, tx, ty, pad=0.08):
        """Point where the segment from the centre of box k toward (tx, ty) leaves the box."""
        x, y, w, h = box[k]
        dx, dy = tx - x, ty - y
        s = min((w / 2 + pad) / abs(dx) if dx else np.inf, (h / 2 + pad) / abs(dy) if dy else np.inf)
        return x + s * dx, y + s * dy

    def edge(a, b, ls="solid", col=INK2, lw=1.0):
        xa, ya = box[a][:2]
        xb, yb = box[b][:2]
        ax.add_patch(FancyArrowPatch(border(a, xb, yb), border(b, xa, ya), arrowstyle="-|>", mutation_scale=12, color=col,
                                     lw=lw, ls=ls, shrinkA=0, shrinkB=0))
    edge("src", "out", col=INK, lw=1.8)
    for c in ("child", "hh", "state", "ind"):
        edge(c, "src")
        edge(c, "out")
    edge("sev", "src", ls="dashed")
    edge("sev", "out", ls="dashed")
    handles = [Line2D([], [], color=INK2, lw=1.0, label="Adjusted for, or handled by restriction (indications)"),
               Line2D([], [], color=INK2, lw=1.0, ls="dashed", label="Partly measured: addressed by adjustment for, and restriction on, fever and cough with fast breathing")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False, fontsize=8)
    save(fig, "figS_dag",
         "Directed acyclic graph of the assumed relations between first source of care and treatment. Child, household "
         "and State characteristics were adjusted for in all models. Guideline indications (bloody diarrhoea, severe "
         "wasting) were handled by restricting the source-of-care analyses to non-bloody diarrhoea and analysed as "
         "exposures in the targeting analysis. Illness severity is only partly measured; analyses restricted to children "
         "without fever or cough with fast breathing test its influence. ORS, oral rehydration salts.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dag()
    forest()
    m = pd.read_csv(os.path.join(OUT, "a3_districts.csv"))
    s = pd.read_csv(os.path.join(OUT, "a3_summary.csv")).iloc[0]
    districts(m, "abx", "Antibiotic use", "figS_districts_abx", s["national_abx_pct"])
    districts(m, "orszinc", "ORS with zinc", "figS_districts_orszinc", s["national_orszinc_pct"])
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
