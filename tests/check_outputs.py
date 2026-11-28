"""Consistency checks on the published aggregate outputs (no survey microdata needed).

Usage:  python -I tests/check_outputs.py      exits 1 on any failure
"""
import os
import sys

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
fails = []


def check(ok, msg):
    if not ok:
        fails.append(msg)


rd = lambda f: pd.read_csv(os.path.join(OUT, f))  # noqa: E731
flow, desc = rd("desc_flow.csv"), rd("desc_by_source.csv")
for _, r in flow.iterrows():
    check(r["bloody"] + r["bloody_unknown"] + r["non_bloody"] == r["diarrhoea"], f"flow does not add up, round {r['round']}")
    n = desc[(desc["round"] == r["round"]) & (desc["variable"] == "n")].set_index("source")["n_level"]
    check(n.drop("all").sum() == n["all"] == r["non_bloody"], f"first-source groups do not sum to non-bloody total, round {r['round']}")
crude = rd("a1_crude_by_source.csv")
check(((crude["pct"] >= 0) & (crude["pct"] <= 100) & (crude["low"] <= crude["pct"]) & (crude["pct"] <= crude["high"])).all(), "crude estimates outside their CIs")
adj = rd("a1_adjusted_by_source.csv")
ref = adj[adj["level"] == "public_facility"]
check((ref[["diff_pp", "diff_low", "diff_high"]].abs().max().max() == 0), "reference differences not zero")
check(((adj["diff_low"] <= adj["diff_pp"]) & (adj["diff_pp"] <= adj["diff_high"])).all(), "adjusted differences outside CIs")
d = rd("a3_districts.csv")
check(len(d) == d["district"].nunique() == int(rd("a3_summary.csv")["districts"].iloc[0]), "district count mismatch")
check(((d["cri_low_abx"] <= d["eb_abx"]) & (d["eb_abx"] <= d["cri_high_abx"])).all(), "district estimates outside credible intervals")
check((d["flag_both"] == (d["flag_high_abx"] & d["flag_low_orszinc"])).all(), "flag_both inconsistent")
check(not d[["eb_abx", "eb_orszinc"]].isna().any().any(), "missing district estimates")
w = rd("a2_share_without_indication.csv")
check(w["pct_without_indication"].between(0, 100).all(), "share without indication out of range")
print(f"{'FAIL' if fails else 'OK'}: {len(fails)} failures")
for f in fails:
    print("  ", f)
sys.exit(1 if fails else 0)
