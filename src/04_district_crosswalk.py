"""Crosswalk from NFHS-5 districts (707, frame of 1 March 2017) to current official district polygons.

Boundaries: udit-001/india-maps-data district compilation (sourced from the Local Government Directory, Survey of
India and Bhuvan; follows India's official boundary), copied to data_raw/boundaries/districts_lgd.geojson. The 34
unnamed features in that file are whole-State outlines and are not districts.

Matching, in order (the `method` column records which):
  1. code: NFHS-5 district code equals the polygon's Census 2011 code (dt_code). Census codes (<= 640) are stable
     through renamings (Gulbarga/Kalaburagi), so they are accepted whatever the spelling; above 640 the names must
     also agree (similarity >= 0.6).
  2. name: within the same State, normalised names equal, one contains the other, or similarity >= 0.85.
  3. parent: districts created after the NFHS-5 frame take their parent's estimate, from the curated table
     docs/new_district_parents.csv (each row with its source). No geometric heuristic is used.
Anything else is written to docs/district_crosswalk_review.csv and left unshaded on maps.

Usage:  python -I src/04_district_crosswalk.py
"""
import difflib
import json
import os
import re
import sys
import unicodedata

import geopandas as gpd
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
GEO = os.path.join(REPO, "data_raw", "boundaries", "districts_lgd.geojson")


def key(s):
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(s)).lower())


def sim(a, b):
    return difflib.SequenceMatcher(None, key(a), key(b)).ratio()


def st_key(s):
    return key(s).replace("nctof", "").replace("andthe", "and")


def name_hits(pool, name):
    """Polygons in `pool` matching `name`: exact normalised name first (all parts, since a district may be stored as
    several features); otherwise a unique containment or similarity (>= 0.8) match."""
    if pool.empty:
        return pool
    k = key(name)
    exact = pool[pool["district"].map(key) == k]
    if len(exact):
        return exact
    loose = pool[pool["district"].map(lambda x: (min(len(key(x)), len(k)) >= 5 and (key(x) in k or k in key(x))) or sim(x, name) >= 0.8)]
    return loose if loose["district"].map(key).nunique() == 1 else pool.iloc[0:0]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    g = gpd.read_file(GEO).to_crs(4326)
    g = g[g["district"].notna()].copy()
    g["dt_code_n"] = pd.to_numeric(g["dt_code"], errors="coerce")
    nf = pd.read_csv(os.path.join(REPO, "docs", "district_names_nfhs5.csv"))
    codes = json.load(open(os.path.join(REPO, "docs", "state_codes_nfhs4_nfhs5.json")))["5"]
    ex = pd.read_parquet(os.path.join(REPO, "data_local", "nfhs5_diarrhoea.parquet"), columns=["state", "district"]).drop_duplicates()
    nf = nf.merge(ex, on="district", how="left")
    nf["state_name"] = nf["state"].astype("Int64").astype(str).map(codes)

    rows, used = [], set()
    for _, r in nf.iterrows():                                   # 1. code
        cand = g[(g["dt_code_n"] == r["district"]) & (~g.index.isin(used))]
        if len(cand) and cand["district"].map(key).nunique() == 1 and                 (r["district"] <= 640 or sim(cand.iloc[0]["district"], r["district_name"]) >= 0.6):
            for i in cand.index:
                rows.append({"nfhs5_district": r["district"], "nfhs5_name": r["district_name"], "state": r["state_name"],
                             "polygon_index": i, "polygon_name": g.at[i, "district"], "method": "code",
                             "similarity": round(sim(g.at[i, "district"], r["district_name"]), 2), "source": ""})
                used.add(i)
    # polygons that must stay unshaded (one polygon for several NFHS-5 districts; areas not surveyed)
    ns = pd.read_csv(os.path.join(REPO, "docs", "district_not_shaded.csv"))
    blocked = set(g[g["district"].map(key).isin(ns["polygon_name"].map(key))].index)
    rows = [x for x in rows if x["polygon_index"] not in blocked]
    used = {x["polygon_index"] for x in rows} | blocked
    aliases = dict(pd.read_csv(os.path.join(REPO, "docs", "district_name_aliases.csv"))[["nfhs5_name", "polygon_name"]].values)
    done = {x["nfhs5_district"] for x in rows}
    for _, r in nf[~nf["district"].isin(done)].iterrows():       # 2. name within State (documented aliases first)
        r = r.copy()
        r["district_name"] = aliases.get(r["district_name"], r["district_name"])
        pool = g[(~g.index.isin(used)) & (g["st_nm"].map(st_key) == st_key(r["state_name"]))]
        for i in name_hits(pool, r["district_name"]).index:
            rows.append({"nfhs5_district": r["district"], "nfhs5_name": r["district_name"], "state": r["state_name"],
                         "polygon_index": i, "polygon_name": g.at[i, "district"], "method": "name",
                         "similarity": round(sim(g.at[i, "district"], r["district_name"]), 2), "source": ""})
            used.add(i)
    pt = os.path.join(REPO, "docs", "new_district_parents.csv")  # 3. curated parents
    if os.path.exists(pt):
        for _, q in pd.read_csv(pt).dropna(subset=["nfhs5_parent_code"]).iterrows():
            hit = g[(g["district"].map(key) == key(q["polygon_name"])) & (~g.index.isin(used))]
            if len(hit) == 1:
                i = hit.index[0]
                rows.append({"nfhs5_district": int(q["nfhs5_parent_code"]), "nfhs5_name": q["nfhs5_parent_name"], "state": g.at[i, "st_nm"],
                             "polygon_index": i, "polygon_name": g.at[i, "district"], "method": "parent", "similarity": None,
                             "source": q["source"]})
                used.add(i)
    cw = pd.DataFrame(rows)
    cw.to_csv(os.path.join(REPO, "docs", "district_crosswalk_nfhs5_to_lgd.csv"), index=False)
    miss = nf[~nf["district"].isin(cw["nfhs5_district"])]
    free = g.loc[g.index.difference(list(used | blocked))]
    rev = pd.concat([miss.assign(issue="NFHS-5 district without a polygon")[["district", "district_name", "state_name", "issue"]],
                     free.assign(issue="polygon without an NFHS-5 district")[["dt_code", "district", "st_nm", "year", "issue"]]
                     .rename(columns={"dt_code": "district", "district": "district_name", "st_nm": "state_name"})])
    rev.to_csv(os.path.join(REPO, "docs", "district_crosswalk_review.csv"), index=False)
    print(cw["method"].value_counts().to_string())
    print(f"polygons deliberately unshaded: {len(blocked)} ({', '.join(sorted(g.loc[list(blocked), 'district']))})")
    print(f"NFHS-5 districts with a polygon: {nf['district'].isin(cw['nfhs5_district']).sum()} of {len(nf)}; "
          f"district polygons assigned: {len(used)} of {len(g)}")
    print("\ncode matches with dissimilar names (renamings, review):")
    print(cw[(cw["method"] == "code") & (cw["similarity"] < 0.6)][["nfhs5_name", "polygon_name", "state", "similarity"]].to_string(index=False))
    print("\nunresolved:"); print(rev.to_string(index=False))


if __name__ == "__main__":
    main()
