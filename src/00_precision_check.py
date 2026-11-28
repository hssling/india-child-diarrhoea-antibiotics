"""Go/no-go precision check before the analysis plan is frozen. Sample sizes only.

Reports, for children under five with non-bloody diarrhoea: numbers by first source of care, with anthropometry and
with severe wasting, and per district; the Kish effective sample size from the weights; and minimum detectable
differences for assumed (not observed) proportions and design effects. No treatment variable is read.

Usage:  python -I src/00_precision_check.py      writes outputs/precision_*.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
Z_A, Z_B = 1.959964, 0.841621          # two-sided 5%, 80% power


def kish(w):
    return w.sum() ** 2 / (w ** 2).sum()


def mde(n1, n2, p, deff):
    """Minimum detectable difference between two proportions around p, with design effect deff."""
    return (Z_A + Z_B) * np.sqrt(deff * p * (1 - p) * (1 / n1 + 1 / n2))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    rows, groups, dist = [], [], []
    for r in (5, 4):
        d = pd.read_parquet(os.path.join(REPO, "data_local", f"nfhs{r}_diarrhoea.parquet"),
                            columns=["round", "psu", "district", "weight", "age_m", "first_source", "any_source", "h11b", "hw72", "hw70"])
        nb = d[d["h11b"] == 0].copy()
        nb["first_source"] = nb["first_source"].where(nb["any_source"] == 1, "no_care")
        whz = nb["hw72"].where(nb["hw72"] < 9996) / 100
        haz = nb["hw70"].where(nb["hw70"] < 9996) / 100
        rows.append({"round": f"NFHS-{r}", "non_bloody": len(nb), "clusters": nb["psu"].nunique(), "kish_ess": round(kish(nb["weight"])),
                     "with_whz": int(whz.notna().sum()), "severe_wasting_whz_lt_-3": int((whz < -3).sum()),
                     "wasting_whz_lt_-2": int((whz < -2).sum()), "stunting_haz_lt_-2": int((haz < -2).sum()),
                     "first_source_missing_among_care": int((nb["any_source"] == 1).sum() - nb["first_source"].ne("no_care").sum() + nb["first_source"].isna().sum())})
        g = nb.groupby("first_source", dropna=False).agg(n=("weight", "size"), kish_ess=("weight", kish)).round(0).reset_index()
        g.insert(0, "round", f"NFHS-{r}")
        groups.append(g)
        per = nb.groupby("district").size()
        dist.append({"round": f"NFHS-{r}", "districts": per.size, "median_n": per.median(), "p25": per.quantile(.25),
                     "p75": per.quantile(.75), "min": per.min(), "districts_n_lt_10": int((per < 10).sum())})
    S, G, D = pd.DataFrame(rows), pd.concat(groups), pd.DataFrame(dist)
    print(S.to_string(index=False)); print(); print(G.to_string(index=False)); print(); print(D.to_string(index=False))
    # MDE: pharmacy vs public facility, severe wasting vs not, NFHS-5, at assumed proportions and design effects
    g5 = G[G["round"] == "NFHS-5"].set_index("first_source")["n"]
    s5 = S[S["round"] == "NFHS-5"].iloc[0]
    m = []
    for p in (0.2, 0.3, 0.5):
        for deff in (1.5, 2.5):
            m.append({"contrast": "pharmacy vs public facility", "assumed_p": p, "deff": deff,
                      "mde_pp": round(100 * mde(g5.get("pharmacy", np.nan), g5.get("public_facility", np.nan), p, deff), 1)})
            m.append({"contrast": "severe wasting vs not", "assumed_p": p, "deff": deff,
                      "mde_pp": round(100 * mde(s5["severe_wasting_whz_lt_-3"], s5["with_whz"] - s5["severe_wasting_whz_lt_-3"], p, deff), 1)})
    M = pd.DataFrame(m)
    print(); print(M.pivot_table(index=["contrast", "deff"], columns="assumed_p", values="mde_pp").to_string())
    os.makedirs(os.path.join(REPO, "outputs"), exist_ok=True)
    for n, t in (("summary", S), ("first_source", G), ("districts", D), ("mde", M)):
        t.to_csv(os.path.join(REPO, "outputs", f"precision_{n}.csv"), index=False)


if __name__ == "__main__":
    main()
