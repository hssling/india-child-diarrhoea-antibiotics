"""District maps on official boundaries (docs/DEVIATIONS.md D1): empirical Bayes antibiotic use for non-bloody
diarrhoea, ORS-with-zinc coverage, and the "high antibiotic, low ORS-zinc" flags, NFHS-5.

Boundaries: data_raw/boundaries/districts_lgd.geojson (LGD / Survey of India / Bhuvan compilation; official boundary).
Linking: docs/district_crosswalk_nfhs5_to_lgd.csv. Polygons without an estimate are drawn light grey with hatching.
Sequential single-hue scales for estimates; categorical palette for flags validated with the dataviz validator.

Usage:  python -I src/05_maps.py      writes outputs/figures/fig_map_districts.png and .pdf
"""
import os
import sys

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colorbar
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "outputs", "figures")
INK, INK2 = "#191919", "#666666"
NOEST = "#e9e9e9"
FLAG = {"High antibiotic and low ORS-zinc": "#B2182B", "High antibiotic only": "#E69F00", "Low ORS-zinc only": "#0072B2",
        "Neither": "#f4f4f4"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    g = gpd.read_file(os.path.join(REPO, "data_raw", "boundaries", "districts_lgd.geojson"))
    states = g[g["district"].isna()]                      # whole-State outlines in the file
    d = g[g["district"].notna()].copy()
    cw = pd.read_csv(os.path.join(REPO, "docs", "district_crosswalk_nfhs5_to_lgd.csv"))
    est = pd.read_csv(os.path.join(REPO, "outputs", "a3_districts.csv"))
    m = cw.merge(est, left_on="nfhs5_district", right_on="district", how="left")[["polygon_index", "eb_abx", "eb_orszinc",
                                                                                   "flag_high_abx", "flag_low_orszinc"]]
    d = d.join(m.set_index("polygon_index"), how="left")
    d["flag"] = "Neither"
    d.loc[d["flag_high_abx"] == True, "flag"] = "High antibiotic only"        # noqa: E712
    d.loc[d["flag_low_orszinc"] == True, "flag"] = "Low ORS-zinc only"        # noqa: E712
    d.loc[(d["flag_high_abx"] == True) & (d["flag_low_orszinc"] == True), "flag"] = "High antibiotic and low ORS-zinc"  # noqa: E712
    d.loc[d["eb_abx"].isna(), "flag"] = None
    d = d.to_crs(7755)                                   # India-centred Lambert conformal conic
    states = states.to_crs(7755)
    fig, axes = plt.subplots(1, 3, figsize=(17, 7.2), gridspec_kw={"wspace": 0.02})
    panels = [("eb_abx", "Antibiotic use, non-bloody diarrhoea (%)", "Reds"), ("eb_orszinc", "ORS with zinc, non-bloody diarrhoea (%)", "Blues"), ("flag", "Districts flagged", None)]
    for ax, (col, title, cmap) in zip(axes, panels):
        na = d[d[col].isna()]
        na.plot(ax=ax, color=NOEST, edgecolor="#bdbdbd", linewidth=0.15, hatch="////")
        if cmap:
            d[d[col].notna()].plot(ax=ax, column=col, cmap=cmap, edgecolor="white", linewidth=0.15, legend=True,
                                   legend_kwds={"orientation": "horizontal", "shrink": 0.6, "pad": 0.01, "aspect": 30,
                                                "label": "Empirical Bayes estimate (%)"})
        else:
            for lab, c in FLAG.items():
                sub = d[d["flag"] == lab]
                if len(sub):
                    sub.plot(ax=ax, color=c, edgecolor="white" if lab != "Neither" else "#d0d0d0", linewidth=0.15)
            # no counts in the legend: flags are counted by district in the text; polygons differ (parents, Delhi)
            handles = [Patch(facecolor=c, edgecolor="#999999", label=lab) for lab, c in FLAG.items()]
            handles.append(Patch(facecolor=NOEST, edgecolor="#bdbdbd", hatch="////", label="No district estimate"))
            # reserve the same slot a colourbar takes in the other panels, so all three maps share one geometry
            cax, _ = matplotlib.colorbar.make_axes(ax, orientation="horizontal", shrink=0.6, pad=0.01, aspect=30)
            cax.axis("off")
            cax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.6), ncol=2, frameon=False, fontsize=8)
        states.boundary.plot(ax=ax, color=INK2, linewidth=0.45)
        ax.set_title(title, loc="center", fontsize=10.5, weight="bold", pad=4)
        ax.axis("off")
    note = ("District antibiotic use and ORS-with-zinc coverage for non-bloody diarrhoea, NFHS-5 (2019-21). Children under 5 years with "
             "non-bloody diarrhoea in the previous 2 weeks. District estimates shrunk by three-level empirical Bayes "
             "(districts within States, States toward the national mean). Flags: posterior probability >= 0.9 of being above (antibiotic) or below "
             "(ORS with zinc) the national value; flags are screening results and fall in number when clustering within districts is allowed for "
             "(Supplementary Table S11). Boundaries as published by the Government of India (Local Government Directory, Survey of India and "
             "Bhuvan compilation). Hatched: no estimate (districts created after the survey frame with unconfirmed or multiple parents; Mumbai and "
             "Delhi not delineated by NFHS district; Leh, whose official polygon is mostly outside the surveyed area; areas not surveyed). "
             "ORS, oral rehydration salts.")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "fig_map_districts_legend.txt"), "w", encoding="utf-8") as f:   # legend goes in the manuscript
        f.write(note + "\n")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_map_districts.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    print("map written;", d["eb_abx"].notna().sum(), "polygons shaded of", len(d))


if __name__ == "__main__":
    main()
