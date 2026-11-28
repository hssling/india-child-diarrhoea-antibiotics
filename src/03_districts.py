"""Aim 3: district estimates of antibiotic use for non-bloody diarrhoea and of ORS with zinc, NFHS-5
(docs/ANALYSIS_PLAN.md section 4; implementation details docs/DEVIATIONS.md D1-D2).

For each district: weighted direct estimate and Kish effective sample size. Empirical Bayes shrinkage, three-level
(docs/DEVIATIONS.md D4): district p ~ Beta(mu_s * phi, (1 - mu_s) * phi), logit(mu_s) ~ Normal(mu0, tau^2), fitted by
marginal maximum likelihood on effective counts with State means integrated out. The plan-specified two-level prior
(State mean by ML) is kept as a sensitivity analysis (*_planprior columns).
A district is flagged "high antibiotic, low ORS-zinc" if P(antibiotic > national) >= 0.9 and
P(ORS-zinc < national) >= 0.9.

Usage:  python -I src/03_districts.py      writes outputs/a3_districts.csv, outputs/a3_summary.csv, outputs/a3_states.csv
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "outputs")
spec = importlib.util.spec_from_file_location("an", os.path.join(HERE, "02_analysis.py"))
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)


def district_direct(nb, oc):
    g = nb[nb[oc].notna()].groupby(["state", "district"])
    rows = []
    for (s, d), x in g:
        w = x["weight"].to_numpy()
        p = np.sum(w * x[oc].to_numpy()) / np.sum(w)
        neff = w.sum() ** 2 / (w ** 2).sum()
        rows.append({"state": s, "district": d, "n": len(x), "n_eff": neff, "direct": p, "y_eff": p * neff})
    return pd.DataFrame(rows)


def fit_prior(df):
    """Marginal ML for State means (logit scale) and a common log-precision."""
    states = sorted(df["state"].unique())
    idx = df["state"].map({s: i for i, s in enumerate(states)}).to_numpy()
    y, n = df["y_eff"].to_numpy(), df["n_eff"].to_numpy()

    def nll(theta):
        mu = special.expit(theta[:-1])[idx]
        phi = np.exp(theta[-1])
        a, b = mu * phi, (1 - mu) * phi
        ll = special.betaln(a + y, b + n - y) - special.betaln(a, b)
        return -np.sum(ll)
    m0 = df.groupby("state").apply(lambda x: np.clip(x["y_eff"].sum() / x["n_eff"].sum(), 0.01, 0.99), include_groups=False)
    theta0 = np.r_[special.logit(m0.reindex(states).to_numpy()), np.log(20.0)]
    res = optimize.minimize(nll, theta0, method="L-BFGS-B")
    if not res.success:
        raise SystemExit(f"prior fit failed: {res.message}")
    mu = pd.Series(special.expit(res.x[:-1]), index=states)
    return mu, float(np.exp(res.x[-1]))


GH_X, GH_W = np.polynomial.hermite.hermgauss(40)


def _hier_terms(theta, y, n, idx, S):
    """Per-State log marginal likelihood at each quadrature node of the State logit mean."""
    mu0, tau, phi = theta[0], np.exp(theta[1]), np.exp(theta[2])
    nodes = mu0 + np.sqrt(2.0) * tau * GH_X                      # State logit means at the nodes
    a = special.expit(nodes)[None, :] * phi
    b = (1 - special.expit(nodes))[None, :] * phi
    ll = special.betaln(a + y[:, None], b + (n - y)[:, None]) - special.betaln(a, b)   # district x node
    S_k = np.zeros((S, len(GH_X)))
    np.add.at(S_k, idx, ll)
    return S_k + np.log(GH_W)[None, :] - 0.5 * np.log(np.pi), a, b


def shrink_hier(df, national, upper):
    """Three-level empirical Bayes (docs/DEVIATIONS.md D4): district p ~ Beta(mu_s phi, (1 - mu_s) phi),
    logit(mu_s) ~ Normal(mu0, tau^2); mu0, tau, phi by marginal ML with the State means integrated out
    (40-node Gauss-Hermite). District posteriors are mixtures over the State-mean nodes, so uncertainty in a State's
    mean carries into its districts' intervals."""
    states = sorted(df["state"].unique())
    idx = df["state"].map({s: i for i, s in enumerate(states)}).to_numpy()
    y, n = df["y_eff"].to_numpy(), df["n_eff"].to_numpy()

    def nll(theta):
        T, _, _ = _hier_terms(theta, y, n, idx, len(states))
        return -np.sum(special.logsumexp(T, axis=1))
    p0 = np.clip(y.sum() / n.sum(), 0.01, 0.99)
    res = optimize.minimize(nll, np.r_[special.logit(p0), np.log(0.3), np.log(20.0)], method="L-BFGS-B")
    if not res.success:
        raise SystemExit(f"hierarchical prior fit failed: {res.message}")
    T, a, b = _hier_terms(res.x, y, n, idx, len(states))
    q = np.exp(T - special.logsumexp(T, axis=1, keepdims=True))[idx]        # district x node posterior weights
    A, B = a + y[:, None], b + (n - y)[:, None]
    out = df.copy()
    out["prior_mean"] = (q * special.expit(res.x[0] + np.sqrt(2.0) * np.exp(res.x[1]) * GH_X)[None, :]).sum(axis=1)
    out["eb"] = (q * A / (A + B)).sum(axis=1)

    def cdf(i, p):
        return float(np.sum(q[i] * stats.beta.cdf(p, A[i], B[i])))
    lo, hi = [], []
    for i in range(len(df)):
        lo.append(optimize.brentq(lambda p: cdf(i, p) - 0.025, 1e-12, 1 - 1e-12))
        hi.append(optimize.brentq(lambda p: cdf(i, p) - 0.975, 1e-12, 1 - 1e-12))
    out["cri_low"], out["cri_high"] = lo, hi
    below = np.array([cdf(i, national) for i in range(len(df))])
    out["p_above_national" if upper else "p_below_national"] = 1 - below if upper else below
    hyper = {"mu0": float(special.expit(res.x[0])), "tau": float(np.exp(res.x[1])), "phi": float(np.exp(res.x[2]))}
    return out, hyper


def shrink(df, national, upper):
    """Plan-specified prior (State mean by ML, common precision); kept as a sensitivity analysis (D4)."""
    mu, phi = fit_prior(df)
    a = df["state"].map(mu) * phi
    b = (1 - df["state"].map(mu)) * phi
    A, B = a + df["y_eff"], b + df["n_eff"] - df["y_eff"]
    out = df.copy()
    out["prior_mean"] = df["state"].map(mu)
    out["eb"] = A / (A + B)
    out["cri_low"], out["cri_high"] = stats.beta.ppf(0.025, A, B), stats.beta.ppf(0.975, A, B)
    out["p_above_national" if upper else "p_below_national"] = (stats.beta.sf(national, A, B) if upper
                                                                else stats.beta.cdf(national, A, B))
    return out, phi


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    d = an.prepare(5)
    nb = d[d["bloody"] == 0]
    names = pd.read_csv(os.path.join(REPO, "docs", "district_names_nfhs5.csv"))
    nat = {oc: an.wmean(nb[oc], nb["weight"], nb["psu"])[0] / 100 for oc in ("abx", "ors_zinc")}
    da, do = district_direct(nb, "abx"), district_direct(nb, "ors_zinc")
    abx, hyp_a = shrink_hier(da, nat["abx"], upper=True)
    oz, hyp_o = shrink_hier(do, nat["ors_zinc"], upper=False)
    phi_a, phi_o = hyp_a["phi"], hyp_o["phi"]
    m = abx.merge(oz[["state", "district", "direct", "eb", "cri_low", "cri_high", "p_below_national"]],
                  on=["state", "district"], suffixes=("_abx", "_orszinc"))
    # sensitivity (D4): the plan-specified prior with State means fitted by ML
    sa, _ = shrink(da, nat["abx"], upper=True)
    so, _ = shrink(do, nat["ors_zinc"], upper=False)
    sens = sa[["state", "district", "eb", "p_above_national"]].rename(columns={"eb": "eb_abx_planprior", "p_above_national": "p_above_planprior"}).merge(
        so[["state", "district", "eb", "p_below_national"]].rename(columns={"eb": "eb_orszinc_planprior", "p_below_national": "p_below_planprior"}),
        on=["state", "district"])
    m = m.merge(sens, on=["state", "district"])
    m["flag_both_planprior"] = (m["p_above_planprior"] >= 0.9) & (m["p_below_planprior"] >= 0.9)
    m["district"] = m["district"].astype(int)
    m = m.merge(names, on="district", how="left")
    import json
    codes = json.load(open(os.path.join(REPO, "docs", "state_codes_nfhs4_nfhs5.json")))["5"]
    m.insert(0, "state_name", m["state"].astype(str).map(codes))
    m["flag_high_abx"] = m["p_above_national"] >= 0.9
    m["flag_low_orszinc"] = m["p_below_national"] >= 0.9
    m["flag_both"] = m["flag_high_abx"] & m["flag_low_orszinc"]
    for c in [c for c in m.columns if c.startswith(("direct", "eb", "cri", "prior")) and not c.startswith("prior_precision")]:
        m[c] = (100 * m[c]).round(1)
    m.sort_values("eb_abx", ascending=False).to_csv(os.path.join(OUT, "a3_districts.csv"), index=False)
    # checks: shrinkage moves estimates toward the State mean and narrows the spread
    sd_direct, sd_eb = m["direct_abx"].std(), m["eb_abx"].std()
    summ = {"districts": len(m), "national_abx_pct": round(100 * nat["abx"], 1), "national_orszinc_pct": round(100 * nat["ors_zinc"], 1),
            "prior_precision_abx": round(phi_a, 1), "prior_precision_orszinc": round(phi_o, 1),
            "state_sd_logit_abx": round(hyp_a["tau"], 3), "state_sd_logit_orszinc": round(hyp_o["tau"], 3),
            "flag_high_abx_planprior": int((m["p_above_planprior"] >= 0.9).sum()),
            "flag_low_orszinc_planprior": int((m["p_below_planprior"] >= 0.9).sum()),
            "flag_both_planprior": int(m["flag_both_planprior"].sum()),
            "sd_direct_abx": round(sd_direct, 1), "sd_eb_abx": round(sd_eb, 1),
            "eb_abx_p10": m["eb_abx"].quantile(.1), "eb_abx_p90": m["eb_abx"].quantile(.9),
            "flag_high_abx": int(m["flag_high_abx"].sum()), "flag_low_orszinc": int(m["flag_low_orszinc"].sum()),
            "flag_both": int(m["flag_both"].sum())}
    pd.DataFrame([summ]).to_csv(os.path.join(OUT, "a3_summary.csv"), index=False)
    st = m.groupby("state_name").agg(districts=("district", "size"), flag_high_abx=("flag_high_abx", "sum"),
                                flag_low_orszinc=("flag_low_orszinc", "sum"), flag_both=("flag_both", "sum")).reset_index()
    st.to_csv(os.path.join(OUT, "a3_states.csv"), index=False)
    print(pd.Series(summ).to_string())
    print("\nFlagged 'high antibiotic, low ORS-zinc' districts:")
    print(m[m["flag_both"]][["district_name", "state_name", "n", "eb_abx", "cri_low_abx", "cri_high_abx", "eb_orszinc", "p_above_national", "p_below_national"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
