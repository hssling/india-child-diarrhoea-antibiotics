"""Primary analyses of the frozen plan (docs/ANALYSIS_PLAN.md v1.0): aims 1, 2 and 4, pooled pharmacy contrast and
sensitivity analyses. District estimates (aim 3) are in 03_districts.py.

Design: sampling weights, PSU clusters (Taylor linearisation via a cluster-robust sandwich). Adjusted percentages by
marginal standardisation with delta-method 95% CIs.

Usage:  python -I src/02_analysis.py      writes outputs/a1_*.csv, a2_*.csv, a4_*.csv, sens_*.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from patsy import dmatrix

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from survey_glm import fit_survey_logistic  # noqa: E402

OUT = os.path.join(REPO, "outputs")
Z = 1.959964
OUTCOMES = {"abx": "Antibiotic", "abx_no_ors": "Antibiotic without ORS", "ors": "ORS", "ors_zinc": "ORS with zinc",
            "antimot": "Antimotility drug"}
SOURCES = ["public_facility", "private_hospital_doctor", "pharmacy", "community_health_worker", "informal_other", "no_care"]
ADJ = "C(age_cat) + female + C(bord_cat) + C(educ) + C(wealth) + C(caste) + C(religion) + rural + C(state)"


def yn(s):
    """1/0 from a 0/1/8 item; don't know (8) and missing -> NaN."""
    return s.map({1: 1.0, 0: 0.0})


def prepare(r):
    d = pd.read_parquet(os.path.join(REPO, "data_local", f"nfhs{r}_diarrhoea.parquet"))
    o = pd.DataFrame(index=d.index)
    for c in ("round", "psu", "strata", "state", "district", "weight", "rural"):
        o[c] = d[c]
    o["bloody"] = yn(d["h11b"])
    pill, inj = yn(d["h15"]), yn(d["h15b"])
    o["abx"] = np.where((pill == 1) | (inj == 1), 1.0, np.where((pill == 0) & (inj == 0), 0.0, np.nan))
    o["abx_pill"] = pill
    o["ors"] = d["h13"].map({1: 1.0, 2: 1.0, 0: 0.0})
    zinc = yn(d["h15e"])
    o["ors_zinc"] = np.where((o["ors"] == 1) & (zinc == 1), 1.0, np.where((o["ors"] == 0) | (zinc == 0), 0.0, np.nan))
    o["abx_no_ors"] = np.where((o["abx"] == 1) & (o["ors"] == 0), 1.0,
                               np.where((o["abx"] == 0) | (o["ors"] == 1), 0.0, np.nan))
    o["antimot"] = yn(d["h15a"])
    src = d["first_source"].where(d["any_source"] == 1, "no_care").replace({"ayush": "informal_other"})
    o["source"] = src
    o["any_pharmacy"] = (d["h12k"] == 1).astype(float)
    whz = d["hw72"].where(d["hw72"] < 9996) / 100
    o["severe_wasting"] = (whz < -3).astype(float).where(whz.notna())
    o["age_cat"] = pd.cut(d["age_m"], [-1, 5, 11, 23, 35, 59], labels=["0-5", "6-11", "12-23", "24-35", "36-59"]).astype(str)
    o["female"] = (d["b4"] == 2).astype(float)
    o["bord_cat"] = pd.cut(d["bord"], [0, 1, 2, 3, 99], labels=["1", "2", "3", "4+"]).astype(str)
    o["educ"] = d["v106"].map({0: "none", 1: "primary", 2: "secondary", 3: "higher"})
    o["wealth"] = d["v190"].astype("Int64").astype(str)
    o["caste"] = d["s116"].map({1: "sc", 2: "st", 3: "obc", 4: "other"})
    o["religion"] = d["v130"].map({1: "hindu", 2: "muslim", 3: "christian"}).fillna("other").where(d["v130"].notna())
    o["state"] = o["state"].astype(int).astype(str)
    return o


def wmean(y, w, psu):
    """Weighted mean (%) with linearised SE (clusters as PSUs)."""
    ok = y.notna()
    y, w, psu = y[ok].to_numpy(float), w[ok].to_numpy(float), psu[ok].to_numpy()
    m = np.sum(w * y) / np.sum(w)
    z = w * (y - m) / np.sum(w)
    tot = pd.Series(z).groupby(psu).sum().to_numpy()
    g = len(tot)
    se = np.sqrt(g / (g - 1) * np.sum(tot ** 2))
    return 100 * m, 100 * se, int(ok.sum())


def standardised(fit, data, var, levels, ref):
    """Marginal standardisation: weighted mean predicted probability with `var` set to each level; delta-method CIs
    for each level and for differences from `ref`."""
    w = data["weight"].to_numpy()
    res, grads = {}, {}
    for lv in levels:
        dd = data.copy()
        dd[var] = lv
        X = np.asarray(dmatrix(fit.design_info, dd, return_type="dataframe"))
        p = 1 / (1 + np.exp(-(X @ fit.params.to_numpy())))
        res[lv] = np.sum(w * p) / np.sum(w)
        grads[lv] = (w * p * (1 - p)) @ X / np.sum(w)
    rows = []
    for lv in levels:
        se = np.sqrt(grads[lv] @ fit.cov @ grads[lv])
        g = grads[lv] - grads[ref]
        sed = np.sqrt(g @ fit.cov @ g)
        diff = res[lv] - res[ref]
        rows.append({"level": lv, "adj_pct": 100 * res[lv], "adj_low": 100 * (res[lv] - Z * se), "adj_high": 100 * (res[lv] + Z * se),
                     "diff_pp": 100 * diff, "diff_low": 100 * (diff - Z * sed), "diff_high": 100 * (diff + Z * sed)})
    return pd.DataFrame(rows)


def adjusted(data, outcome, var, levels, ref, extra=""):
    cols = [outcome, var, "weight", "psu", "age_cat", "female", "bord_cat", "educ", "wealth", "caste", "religion", "rural", "state"]
    cc = data[cols].dropna().copy()
    cc = cc[cc[var].isin(levels)]
    f = f"{outcome} ~ C({var}, Treatment('{ref}')) + {ADJ}{extra}"
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fit = fit_survey_logistic(f, cc, cc["weight"].to_numpy(), cc["psu"].to_numpy())
    bad = [n for n, v in zip(fit.exog_names, np.diag(fit.cov)) if not v > 0]
    if bad:
        touches = [n for n in bad if var in n]
        print(f"   [note] {outcome}/{var}: non-positive variance for {len(bad)} parameter(s) {bad[:4]}"
              f"{' - INCLUDES EXPOSURE' if touches else ' (nuisance terms only)'}")
    t = standardised(fit, cc, var, levels, ref)
    t.insert(0, "n_model", len(cc))
    return t


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    os.makedirs(OUT, exist_ok=True)
    D = {r: prepare(r) for r in (5, 4)}

    # ---------------- Aim 1: outcomes overall and by first source (non-bloody)
    crude, adj = [], []
    for r, d in D.items():
        nb = d[d["bloody"] == 0]
        for oc, lab in OUTCOMES.items():
            m, se, n = wmean(nb[oc], nb["weight"], nb["psu"])
            crude.append({"round": r, "outcome": lab, "source": "all", "n": n, "pct": m, "low": m - Z * se, "high": m + Z * se})
            for s in SOURCES:
                g = nb[nb["source"] == s]
                m, se, n = wmean(g[oc], g["weight"], g["psu"])
                crude.append({"round": r, "outcome": lab, "source": s, "n": n, "pct": m, "low": m - Z * se, "high": m + Z * se})
            t = adjusted(nb, oc, "source", SOURCES, "public_facility")
            t.insert(0, "outcome", lab)
            t.insert(0, "round", r)
            adj.append(t)
    C, A = pd.DataFrame(crude), pd.concat(adj)
    C.to_csv(os.path.join(OUT, "a1_crude_by_source.csv"), index=False)
    A.to_csv(os.path.join(OUT, "a1_adjusted_by_source.csv"), index=False)
    print("AIM 1 - NFHS-5, non-bloody diarrhoea: weighted % (95% CI)")
    c5 = C[C["round"] == 5].copy()
    c5["est"] = c5.apply(lambda x: f"{x.pct:.1f} ({x.low:.1f}-{x.high:.1f})", axis=1)
    print(c5.pivot(index="source", columns="outcome", values="est").reindex(["all"] + SOURCES).to_string())
    print("\nAdjusted difference from public facility, pp (95% CI), NFHS-5")
    a5 = A[A["round"] == 5].copy()
    a5["est"] = a5.apply(lambda x: f"{x.diff_pp:+.1f} ({x.diff_low:+.1f} to {x.diff_high:+.1f})", axis=1)
    print(a5.pivot(index="level", columns="outcome", values="est").reindex(SOURCES).to_string())

    # pooled pharmacy contrast (NFHS-4 + NFHS-5, round as covariate)
    P = pd.concat([D[5][D[5]["bloody"] == 0], D[4][D[4]["bloody"] == 0]])
    P["round_c"] = P["round"].astype(str)
    pool = []
    for oc, lab in OUTCOMES.items():
        # round-specific State effects absorb the round, so no separate round term is needed
        t = adjusted(P.assign(state=P["round_c"] + "_" + P["state"]), oc, "source", SOURCES, "public_facility")
        t.insert(0, "outcome", lab)
        pool.append(t[t["level"] == "pharmacy"])
    PP = pd.concat(pool)
    PP.to_csv(os.path.join(OUT, "a1_pooled_pharmacy.csv"), index=False)
    print("\nPooled NFHS-4+5, pharmacy vs public facility (pp):")
    print(PP[["outcome", "n_model", "diff_pp", "diff_low", "diff_high"]].round(1).to_string(index=False))

    # ---------------- Aim 2: targeting
    tg = []
    for r, d in D.items():
        d2 = d.copy()
        d2["blood_cat"] = d2["bloody"].map({1.0: "bloody", 0.0: "non_bloody"})
        t = adjusted(d2, "abx", "blood_cat", ["non_bloody", "bloody"], "non_bloody")
        t.insert(0, "contrast", "bloody vs non-bloody (all diarrhoea)")
        t.insert(0, "round", r)
        tg.append(t)
        nb = d[d["bloody"] == 0].copy()
        nb["sam"] = nb["severe_wasting"].map({1.0: "severe_wasting", 0.0: "not"})
        t = adjusted(nb, "abx", "sam", ["not", "severe_wasting"], "not")
        t.insert(0, "contrast", "severe wasting vs not (non-bloody)")
        t.insert(0, "round", r)
        tg.append(t)
    T = pd.concat(tg)
    T.to_csv(os.path.join(OUT, "a2_targeting.csv"), index=False)
    print("\nAIM 2 - targeting: adjusted antibiotic % and difference (pp)")
    print(T[["round", "contrast", "level", "n_model", "adj_pct", "diff_pp", "diff_low", "diff_high"]].round(1).to_string(index=False))
    share = []
    for r, d in D.items():
        a = d[d["abx"] == 1]
        no_ind = (a["bloody"] == 0) & (a["severe_wasting"] != 1)
        w = a["weight"]
        share.append({"round": r, "antibiotic_courses_n": len(a),
                      "pct_without_indication": 100 * (w[no_ind].sum() / w.sum()),
                      "pct_without_indication_known_whz": 100 * (w[no_ind & a["severe_wasting"].notna()].sum() / w[a["severe_wasting"].notna() | (a["bloody"] == 1)].sum())})
    S = pd.DataFrame(share)
    S.to_csv(os.path.join(OUT, "a2_share_without_indication.csv"), index=False)
    print(S.round(1).to_string(index=False))

    # ---------------- Aim 4: change between rounds, national and State
    codes = json.load(open(os.path.join(REPO, "docs", "state_codes_nfhs4_nfhs5.json")))
    ch = []
    for oc, lab in OUTCOMES.items():
        for level in ("national", "state"):
            groups = {"India": None} if level == "national" else None
            e = {}
            for r, d in D.items():
                nb = d[d["bloody"] == 0].copy()
                nb["sname"] = nb["state"].map(codes[str(r)]).fillna(nb["state"]).str.replace(r".*Delhi.*", "Delhi", regex=True)
                keys = ["India"] if level == "national" else sorted(nb["sname"].dropna().unique())
                for k in keys:
                    g = nb if k == "India" else nb[nb["sname"] == k]
                    e[(r, k)] = wmean(g[oc], g["weight"], g["psu"])
            names = sorted({k for (_, k) in e if (4, k) in e and (5, k) in e})
            for k in names:
                (m5, s5, n5), (m4, s4, n4) = e[(5, k)], e[(4, k)]
                dd, sd = m5 - m4, np.sqrt(s5 ** 2 + s4 ** 2)
                ch.append({"outcome": lab, "level": level, "area": k, "nfhs4_pct": m4, "nfhs5_pct": m5, "n4": n4, "n5": n5,
                           "change_pp": dd, "change_low": dd - Z * sd, "change_high": dd + Z * sd})
    CH = pd.DataFrame(ch)
    CH.to_csv(os.path.join(OUT, "a4_change.csv"), index=False)
    print("\nAIM 4 - national change NFHS-4 to NFHS-5 (non-bloody):")
    print(CH[CH.level == "national"][["outcome", "nfhs4_pct", "nfhs5_pct", "change_pp", "change_low", "change_high"]].round(1).to_string(index=False))

    # ---------------- Sensitivity analyses (antibiotic outcome, NFHS-5)
    sens = []
    d5 = D[5]
    variants = {"primary (non-bloody)": (d5[d5["bloody"] == 0], "abx"),
                "all diarrhoea incl. bloody": (d5, "abx"),
                "antibiotic = pills or syrups only": (d5[d5["bloody"] == 0], "abx_pill"),
                "care sought only": (d5[(d5["bloody"] == 0) & (d5["source"] != "no_care")], "abx")}
    for name, (dd, oc) in variants.items():
        lv = [s for s in SOURCES if s in set(dd["source"])]
        t = adjusted(dd, oc, "source", lv, "public_facility")
        t.insert(0, "variant", name)
        sens.append(t)
    nb = d5[d5["bloody"] == 0].copy()
    nb["pharm"] = nb["any_pharmacy"].map({1.0: "any_pharmacy", 0.0: "no_pharmacy"})
    t = adjusted(nb, "abx", "pharm", ["no_pharmacy", "any_pharmacy"], "no_pharmacy")
    t.insert(0, "variant", "any pharmacy contact (secondary exposure)")
    sens.append(t)
    SE = pd.concat(sens)
    SE.to_csv(os.path.join(OUT, "sens_antibiotic.csv"), index=False)
    print("\nSENSITIVITY - antibiotic, adjusted difference vs reference (pp), NFHS-5:")
    print(SE[SE["level"].isin(["pharmacy", "private_hospital_doctor", "informal_other", "no_care", "any_pharmacy"])][
        ["variant", "level", "n_model", "diff_pp", "diff_low", "diff_high"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
