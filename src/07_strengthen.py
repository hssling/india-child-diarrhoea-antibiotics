"""Post hoc analyses added at review (docs/DEVIATIONS.md D6); none was in the analysis plan.

1. Other possible indications. Antibiotics may be given for fever or acute respiratory infection (ARI) symptoms
   (cough with short, rapid breaths), which the surveys record. (a) Share of antibiotic courses with no indication
   when fever and ARI symptoms also count as indications; (b) adjusted antibiotic use by fever and by ARI symptoms;
   (c) the first-source contrasts among children with neither fever nor ARI symptoms.
2. Misclassification of antibiotics. Upper bound treating an unknown pill, syrup or injection as an antibiotic:
   share without indication, targeting and the pharmacy contrast.
3. Unmeasured confounding. E-values (VanderWeele and Ding) for the pharmacy-public risk ratios and their CI limits.
4. Doubly robust estimation. Augmented inverse probability weighting (AIPW) for pharmacy against public facility,
   with survey weights and an influence-function variance clustered on primary sampling units; propensity overlap.
5. Multiplicity. Benjamini-Hochberg q values across the 25 adjusted first-source contrasts per survey.

Usage:  python -I src/07_strengthen.py     writes outputs/x1_*.csv ... x5_*.csv
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "outputs")
spec = importlib.util.spec_from_file_location("an", os.path.join(HERE, "02_analysis.py"))
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
sys.path.insert(0, HERE)
from survey_glm import fit_survey_logistic  # noqa: E402

Z = an.Z
COV = ["age_cat", "female", "bord_cat", "educ", "wealth", "caste", "religion", "rural", "state"]


def fit(f, cc):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_survey_logistic(f, cc, cc["weight"].to_numpy(), cc["psu"].to_numpy())


def ratio_and_diff(data, outcome, var, lev, ref):
    """Marginal standardisation giving both the risk difference and the risk ratio (log scale delta method)."""
    cc = data[[outcome, var, "weight", "psu"] + COV].dropna().copy()
    cc = cc[cc[var].isin(set(cc[var]))]
    ft = fit(f"{outcome} ~ C({var}, Treatment('{ref}')) + {an.ADJ}", cc)
    w = cc["weight"].to_numpy()
    p, g = {}, {}
    for lv in (lev, ref):
        dd = cc.copy()
        dd[var] = lv
        X = np.asarray(dmatrix(ft.design_info, dd, return_type="dataframe"))
        pr = 1 / (1 + np.exp(-(X @ ft.params.to_numpy())))
        p[lv], g[lv] = np.sum(w * pr) / np.sum(w), (w * pr * (1 - pr)) @ X / np.sum(w)
    gd = g[lev] - g[ref]
    gl = g[lev] / p[lev] - g[ref] / p[ref]
    sd, sl = np.sqrt(gd @ ft.cov @ gd), np.sqrt(gl @ ft.cov @ gl)
    rr = p[lev] / p[ref]
    return {"n": len(cc), "p_exp": 100 * p[lev], "p_ref": 100 * p[ref], "diff": 100 * (p[lev] - p[ref]),
            "diff_low": 100 * (p[lev] - p[ref] - Z * sd), "diff_high": 100 * (p[lev] - p[ref] + Z * sd),
            "rr": rr, "rr_low": rr * np.exp(-Z * sl), "rr_high": rr * np.exp(Z * sl)}


def evalue(rr):
    rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))


def aipw(data, outcome, lev="pharmacy", ref="public_facility"):
    cc = data[data["source"].isin([lev, ref])][[outcome, "source", "weight", "psu"] + COV].dropna().copy()
    cc["A"] = (cc["source"] == lev).astype(float)
    w, y, A = cc["weight"].to_numpy(), cc[outcome].to_numpy(), cc["A"].to_numpy()
    om = fit(f"{outcome} ~ A + {an.ADJ}", cc)
    preds = {}
    for a in (1.0, 0.0):
        dd = cc.copy()
        dd["A"] = a
        X = np.asarray(dmatrix(om.design_info, dd, return_type="dataframe"))
        preds[a] = 1 / (1 + np.exp(-(X @ om.params.to_numpy())))
    pm = fit(f"A ~ {an.ADJ}", cc)
    Xp = np.asarray(dmatrix(pm.design_info, cc, return_type="dataframe"))
    ps_raw = 1 / (1 + np.exp(-(Xp @ pm.params.to_numpy())))
    ps = np.clip(ps_raw, 0.01, 0.99)
    m1, m0 = preds[1.0], preds[0.0]
    psi = m1 - m0 + A * (y - m1) / ps - (1 - A) * (y - m0) / (1 - ps)
    est = np.sum(w * psi) / np.sum(w)
    inf = w * (psi - est) / np.sum(w)
    tot = pd.Series(inf).groupby(cc["psu"].to_numpy()).sum().to_numpy()
    G = len(tot)
    se = np.sqrt(G / (G - 1) * np.sum(tot ** 2))
    return {"n": len(cc), "n_pharmacy": int(A.sum()), "aipw_diff": 100 * est, "aipw_low": 100 * (est - Z * se),
            "aipw_high": 100 * (est + Z * se), "ps_pharm_median": float(np.median(ps_raw[A == 1])),
            "ps_clipped_pct": float(100 * np.mean((ps_raw < 0.01) | (ps_raw > 0.99))),
            "ps_pharm_below_0.01_pct": float(100 * np.mean(ps_raw[A == 1] < 0.01))}


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for rank, i in reversed(list(enumerate(o, start=1))):
        prev = min(prev, p[i] * len(p) / rank)
        q[i] = prev
    return q


def share_without(d, extra_ok):
    """Weighted share of antibiotic courses given to children with none of the listed indications."""
    a = d[d["abx"] == 1]
    ind = (a["bloody"] == 1) | (a["severe_wasting"] == 1)
    for c in extra_ok:
        ind = ind | (a[c] == 1)
    return 100 * a.loc[~ind, "weight"].sum() / a["weight"].sum(), len(a)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    D = {r: an.prepare(r) for r in (5, 4)}

    # ---- 1. other possible indications
    rows = []
    for r, d in D.items():
        nb = d[d["bloody"] == 0]
        for c, lab in (("fever", "Fever"), ("ari", "ARI symptoms")):
            m, se, n = an.wmean(nb[c], nb["weight"], nb["psu"])
            rows.append({"round": r, "item": f"prevalence_{c}", "label": f"{lab} among non-bloody diarrhoea, %", "value": m,
                         "low": m - Z * se, "high": m + Z * se, "n": n})
        for extra, lab in (([], "bloody or severe wasting (primary)"), (["fever"], "plus fever"), (["ari"], "plus ARI symptoms"),
                           (["fever", "ari"], "plus fever or ARI symptoms")):
            v, n = share_without(d, extra)
            rows.append({"round": r, "item": "share_without_" + "_".join(["base"] + extra), "label": f"Courses without indication: {lab}, %",
                         "value": v, "low": np.nan, "high": np.nan, "n": n})
        for c in ("fever", "ari"):
            nb2 = nb.copy()
            nb2[c + "_g"] = nb2[c].map({1.0: "yes", 0.0: "no"})
            x = ratio_and_diff(nb2, "abx", c + "_g", "yes", "no")
            rows.append({"round": r, "item": f"abx_diff_{c}", "label": f"Antibiotic use, {c} yes minus no (adjusted pp)",
                         "value": x["diff"], "low": x["diff_low"], "high": x["diff_high"], "n": x["n"],
                         "p_exp": x["p_exp"], "p_ref": x["p_ref"]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "x1_other_indications.csv"), index=False)
    sub = []
    for r, d in D.items():
        nb = d[(d["bloody"] == 0) & (d["fever"] == 0) & (d["ari"] == 0)]
        for oc, lab in an.OUTCOMES.items():
            t = an.adjusted(nb, oc, "source", an.SOURCES, "public_facility")
            t.insert(0, "outcome", lab)
            t.insert(0, "round", r)
            sub.append(t)
    pd.concat(sub).to_csv(os.path.join(OUT, "x1_source_no_fever_no_ari.csv"), index=False)

    # ---- 2. misclassification upper bound
    rows = []
    for r, d in D.items():
        nb = d[d["bloody"] == 0]
        m, se, n = an.wmean(nb["abx_upper"], nb["weight"], nb["psu"])
        rows.append({"round": r, "item": "abx_upper_pct", "value": m, "low": m - Z * se, "high": m + Z * se, "n": n})
        a = d[d["abx_upper"] == 1]
        ind = (a["bloody"] == 1) | (a["severe_wasting"] == 1)
        rows.append({"round": r, "item": "share_without_upper", "value": 100 * a.loc[~ind, "weight"].sum() / a["weight"].sum(),
                     "low": np.nan, "high": np.nan, "n": len(a)})
        dd = d.copy()
        dd["bl_g"] = dd["bloody"].map({1.0: "bloody", 0.0: "non_bloody"})
        x = ratio_and_diff(dd, "abx_upper", "bl_g", "bloody", "non_bloody")
        rows.append({"round": r, "item": "target_bloody_upper", "value": x["diff"], "low": x["diff_low"], "high": x["diff_high"], "n": x["n"]})
        nb2 = nb.copy()
        nb2["sw_g"] = nb2["severe_wasting"].map({1.0: "sw", 0.0: "not"})
        x = ratio_and_diff(nb2, "abx_upper", "sw_g", "sw", "not")
        rows.append({"round": r, "item": "target_sw_upper", "value": x["diff"], "low": x["diff_low"], "high": x["diff_high"], "n": x["n"]})
        x = ratio_and_diff(nb, "abx_upper", "source", "pharmacy", "public_facility")
        rows.append({"round": r, "item": "pharmacy_upper", "value": x["diff"], "low": x["diff_low"], "high": x["diff_high"], "n": x["n"]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "x2_misclassification.csv"), index=False)

    # ---- 3. E-values and 4. AIPW, pharmacy against public facility, NFHS-5 and NFHS-4
    ev, ai = [], []
    for r, d in D.items():
        nb = d[d["bloody"] == 0]
        for oc, lab in an.OUTCOMES.items():
            x = ratio_and_diff(nb, oc, "source", "pharmacy", "public_facility")
            lim = x["rr_high"] if x["rr"] < 1 else x["rr_low"]
            crosses = x["rr_low"] <= 1 <= x["rr_high"]
            ev.append({"round": r, "outcome": lab, "rr": x["rr"], "rr_low": x["rr_low"], "rr_high": x["rr_high"],
                       "evalue_point": evalue(x["rr"]), "evalue_ci": 1.0 if crosses else evalue(lim)})
            y = aipw(nb, oc)
            y.update({"round": r, "outcome": lab, "ms_diff": x["diff"], "ms_low": x["diff_low"], "ms_high": x["diff_high"]})
            ai.append(y)
    EV, AI = pd.DataFrame(ev), pd.DataFrame(ai)
    EV.to_csv(os.path.join(OUT, "x3_evalues.csv"), index=False)
    AI.to_csv(os.path.join(OUT, "x4_aipw.csv"), index=False)

    # ---- 5. Benjamini-Hochberg q values for the first-source contrasts
    A = pd.read_csv(os.path.join(OUT, "a1_adjusted_by_source.csv"))
    A = A[A["level"] != "public_facility"].copy()
    se = (A["diff_high"] - A["diff_low"]) / (2 * Z)
    A["p"] = 2 * stats.norm.sf(np.abs(A["diff_pp"] / se))
    A["q_bh"] = A.groupby("round")["p"].transform(lambda p: bh(p.to_numpy()))
    A[["round", "outcome", "level", "diff_pp", "diff_low", "diff_high", "p", "q_bh"]].to_csv(os.path.join(OUT, "x5_qvalues.csv"), index=False)

    # ---- 6. robustness of the first-source contrasts and of targeting (reviewer requests)
    rob = []
    for r, d in D.items():
        nb = d[d["bloody"] == 0]
        variants = {
            "adjusted also for fever and ARI symptoms": (nb, " + fever + ari", ["fever", "ari"]),
            "single source of care (care-seekers with one source) and no care": (nb[(nb["n_sources"] <= 1)], "", []),
            "children aged 6-59 months": (nb[nb["age_cat"] != "0-5"], "", []),
        }
        for name, (dd, extra, ec) in variants.items():
            for oc, lab in an.OUTCOMES.items():
                t = an.adjusted(dd, oc, "source", an.SOURCES, "public_facility", extra=extra, extra_cols=ec)
                t = t[t["level"] != "public_facility"]
                t.insert(0, "outcome", lab)
                t.insert(0, "variant", name)
                t.insert(0, "round", r)
                rob.append(t)
    pd.concat(rob).to_csv(os.path.join(OUT, "x6_source_robustness.csv"), index=False)
    tg = []
    for r, d in D.items():
        dd = d.copy()
        dd["bl_g"] = dd["bloody"].map({1.0: "bloody", 0.0: "non_bloody"})
        nb2 = dd[dd["bloody"] == 0].copy()
        nb2["sw_g"] = nb2["severe_wasting"].map({1.0: "sw", 0.0: "not"})
        specs = [("bloody", "care sought only", dd[dd["source"] != "no_care"], "bl_g", "bloody", "non_bloody", "", []),
                 ("bloody", "care sought, adjusted for fever and ARI", dd[dd["source"] != "no_care"], "bl_g", "bloody", "non_bloody", " + fever + ari", ["fever", "ari"]),
                 ("bloody", "aged 6-59 months", dd[dd["age_cat"] != "0-5"], "bl_g", "bloody", "non_bloody", "", []),
                 ("severe wasting", "care sought only", nb2[nb2["source"] != "no_care"], "sw_g", "sw", "not", "", []),
                 ("severe wasting", "aged 6-59 months", nb2[nb2["age_cat"] != "0-5"], "sw_g", "sw", "not", "", [])]
        for contrast, name, data, var, lev, ref, extra, ec in specs:
            t = an.adjusted(data, "abx", var, [ref, lev], ref, extra=extra, extra_cols=ec)
            t = t[t["level"] == lev].iloc[0]
            tg.append({"round": r, "contrast": contrast, "variant": name, "n": t["n_model"], "diff": t["diff_pp"],
                       "low": t["diff_low"], "high": t["diff_high"]})
    pd.DataFrame(tg).to_csv(os.path.join(OUT, "x6_targeting_robustness.csv"), index=False)
    # ORS among children given an antibiotic, by first source (direct measure of co-treatment)
    co = []
    for r, d in D.items():
        a = d[(d["bloody"] == 0) & (d["abx"] == 1)]
        for s in ["all"] + an.SOURCES:
            g = a if s == "all" else a[a["source"] == s]
            if len(g) < 2:
                continue
            m, se, n = an.wmean(g["ors"], g["weight"], g["psu"])
            co.append({"round": r, "source": s, "n": n, "pct": m, "low": m - Z * se, "high": m + Z * se})
    pd.DataFrame(co).to_csv(os.path.join(OUT, "x6_ors_among_antibiotic.csv"), index=False)

    # ---- 7. district inference: design effect for clustering, expected false flags, shrinkage weight
    spec3 = importlib.util.spec_from_file_location("dist", os.path.join(HERE, "03_districts.py"))
    dist = importlib.util.module_from_spec(spec3)
    spec3.loader.exec_module(dist)
    d5 = D[5]
    nb = d5[d5["bloody"] == 0]
    out7 = {}
    for oc, upper, key in (("abx", True, "abx"), ("ors_zinc", False, "orszinc")):
        x = nb[nb[oc].notna()]
        m, se, _ = an.wmean(x[oc], x["weight"], x["psu"])
        p = m / 100
        w = x["weight"].to_numpy()
        n_kish = w.sum() ** 2 / (w ** 2).sum()
        deff = (se / 100) ** 2 / (p * (1 - p) / n_kish)
        nat = p
        dd = dist.district_direct(nb, oc)
        main, hyp = dist.shrink_hier(dd, nat, upper)
        col = "p_above_national" if upper else "p_below_national"
        flagged = main[main[col] >= 0.9]
        dd2 = dd.copy()
        dd2["n_eff"], dd2["y_eff"] = dd["n_eff"] / deff, dd["y_eff"] / deff
        alt, _ = dist.shrink_hier(dd2, nat, upper)
        out7.update({f"deff_{key}": deff, f"flags_{key}": len(flagged), f"flags_{key}_deff": int((alt[col] >= 0.9).sum()),
                     f"expected_false_{key}": float((1 - flagged[col]).sum()),
                     f"shrink_weight_median_{key}": float(np.median(dd["n_eff"] / (dd["n_eff"] + hyp["phi"])))})
        if key == "abx":
            fa, fb = main, alt
        else:
            both_main = (fa["p_above_national"].to_numpy() >= 0.9) & (main[col].to_numpy() >= 0.9)
            both_alt = (fb["p_above_national"].to_numpy() >= 0.9) & (alt[col].to_numpy() >= 0.9)
            out7.update({"flags_both": int(both_main.sum()), "flags_both_deff": int(both_alt.sum())})
    w4, w5 = D[4]["weight"][D[4]["bloody"] == 0].sum(), D[5]["weight"][D[5]["bloody"] == 0].sum()
    out7["pooled_weight_share_nfhs4"] = float(w4 / (w4 + w5))
    pd.DataFrame([out7]).to_csv(os.path.join(OUT, "x7_district_inference.csv"), index=False)
    print("\nROBUSTNESS (pharmacy):"); R6 = pd.read_csv(os.path.join(OUT, "x6_source_robustness.csv"))
    print(R6[R6["level"] == "pharmacy"][["round", "variant", "outcome", "n_model", "diff_pp", "diff_low", "diff_high"]].round(1).to_string(index=False))
    print("\nTARGETING ROBUSTNESS:"); print(pd.DataFrame(tg).round(1).to_string(index=False))
    print("\nORS AMONG ANTIBIOTIC-TREATED:"); print(pd.DataFrame(co).round(1).to_string(index=False))
    print("\nDISTRICT INFERENCE:"); print(pd.Series(out7).round(3).to_string())

    print("OTHER INDICATIONS:"); print(pd.DataFrame(rows if False else pd.read_csv(os.path.join(OUT, "x1_other_indications.csv"))).round(2).to_string(index=False))
    print("\nMISCLASSIFICATION:"); print(pd.read_csv(os.path.join(OUT, "x2_misclassification.csv")).round(2).to_string(index=False))
    print("\nE-VALUES:"); print(EV.round(2).to_string(index=False))
    print("\nAIPW vs marginal standardisation:"); print(AI.round(2).to_string(index=False))
    Q = pd.read_csv(os.path.join(OUT, "x5_qvalues.csv"))
    print("\nq<0.05 contrasts per round:", Q[Q["q_bh"] < 0.05].groupby("round").size().to_dict(),
          "| p<0.05:", Q[Q["p"] < 0.05].groupby("round").size().to_dict())
    X = pd.read_csv(os.path.join(OUT, "x1_source_no_fever_no_ari.csv"))
    print("\nNo fever/ARI subgroup, pharmacy contrasts:"); print(X[X["level"] == "pharmacy"].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
