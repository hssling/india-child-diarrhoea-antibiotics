"""Build the analysis extract from the NFHS children's recode (KR), NFHS-5 (2019-21) and NFHS-4 (2015-16).

Keeps children under five with diarrhoea in the two weeks before interview, with the items the analysis plan needs:
blood in stool; every source of advice or treatment (H12A-X); the first place treatment was sought (H44A, mapped to
provider groups through docs/first_source_crosswalk.csv, because codes 31-37 differ between rounds); every treatment
item (H13 ORS, H14 home solution, H15 antibiotic pill or syrup, H15A antimotility, H15B antibiotic injection, H15C IV,
H15E zinc, H15F-I other and unknown); feeding during illness (H38, H39); anthropometry; survey design; covariates.

Before the analysis plan is frozen, this script prints only sample counts and checks against the survey's frequency
files on non-outcome items. It does not compute or print any treatment prevalence.

Usage:
  python -I src/01_extract.py --round 5 --zipdir "D:/Anemia research/NFHS 5 microdata" --workdir C:/nfhs_work
  python -I src/01_extract.py --round 4 --zipdir "D:/Anemia research/NFHS 4 microdata" --workdir C:/nfhs_work
Writes data_local/nfhs{round}_diarrhoea.parquet (never committed).
"""
import argparse
import os
import re
import sys
import zipfile

import pandas as pd
import pyreadstat

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "data_local")
ROUND = {5: ("IAKR7EDT.zip", "IAKR7EFL.DTA", "IAKR7EFL.FRQ", "sdist"),
         4: ("IAKR74DT.zip", "IAKR74FL.DTA", "IAKR74FL.FRQ", "sdistri")}
TREAT = ["h13", "h13b", "h14", "h15", "h15a", "h15b", "h15c", "h15d", "h15e", "h15f", "h15g", "h15h", "h15i", "h20", "h21", "h21a"]
SOURCES = [f"h12{c}" for c in "abcdefghijklmnopqrstuvwxyz"]
KR_COLS = (["v001", "v002", "v003", "bidx", "b5", "b4", "b19", "b3", "v008", "bord", "v005", "v021", "v022", "v024", "v025",
            "v012", "v106", "v130", "s116", "v190", "v191", "midx", "v006", "v007", "h11", "h11b", "h38", "h39", "h44a", "h44b",
            "h22", "h31", "h31b",
            "hw70", "hw71", "hw72", "hw1"] + SOURCES + TREAT)


def frq_count(zippath, frq, item, code):
    t = zipfile.ZipFile(zippath).read(frq).decode("latin-1")
    m = re.search(r"Item %s:.*?(?=\n\s*Item |\Z)" % re.escape(item.upper()), t, re.S)
    if not m:
        raise SystemExit(f"{item} not in {frq}")
    for line in m.group(0).splitlines():
        mm = re.match(r"\s*(-?\d+)\s+.*?\s(\d+)\s+\d+\s", line)
        if mm and int(mm.group(1)) == code:
            return int(mm.group(2))
    raise SystemExit(f"code {code} of {item} not in {frq}")


def unpack(zipdir, zname, member, workdir):
    os.makedirs(workdir, exist_ok=True)
    dest = os.path.join(workdir, member)
    if not os.path.exists(dest):
        with zipfile.ZipFile(os.path.join(zipdir, zname)) as z, open(dest, "wb") as fh, z.open(member) as src:
            while True:
                buf = src.read(1 << 24)
                if not buf:
                    break
                fh.write(buf)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, choices=[4, 5], required=True)
    ap.add_argument("--zipdir", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    zname, dta, frq, distcol = ROUND[a.round]
    path = unpack(a.zipdir, zname, dta, a.workdir)
    _, meta = pyreadstat.read_dta(path, metadataonly=True)
    have = {c.lower(): c for c in meta.column_names}
    use = [have[c] for c in KR_COLS + [distcol] if c in have]
    missing = [c for c in KR_COLS + [distcol] if c not in have]
    kr, _ = pyreadstat.read_dta(path, usecols=use, apply_value_formats=False)
    kr.columns = [c.lower() for c in kr.columns]
    print(f"NFHS-{a.round}: KR {kr.shape}; absent items (expected for some rounds): {missing}")

    # checks against the survey's own frequency file, on non-outcome items only
    zp = os.path.join(a.zipdir, zname)
    bad = 0
    for item, code in (("h11", 2), ("h11b", 1), ("b4", 1), ("b5", 1)):
        got, want = int((kr[item] == code).sum()), frq_count(zp, frq, item, code)
        bad += got != want
        print(f"  {item:5s} = {code}: extract {got:>8,}  frequency file {want:>8,}  {'ok' if got == want else 'MISMATCH'}")
    if bad:
        raise SystemExit("raw counts disagree with the frequency file; stopping")

    cw = pd.read_csv(os.path.join(REPO, "docs", "first_source_crosswalk.csv"))
    cw = cw[cw["round"] == a.round].set_index("h44a_code")["first_source_group"]
    unknown = set(kr["h44a"].dropna().astype(int)) - set(cw.index)
    if unknown:
        raise SystemExit(f"H44A codes without a crosswalk entry: {sorted(unknown)}")

    # H11: 1 = yes, last 24 hours; 2 = yes, last two weeks. Code 1 has no cases in either round (frequency files),
    # but both codes are accepted so the definition is correct by construction.
    d = kr[(kr["b5"] == 1) & (kr["h11"].isin([1, 2]))].copy()  # living children with diarrhoea in the last 2 weeks
    out = pd.DataFrame({"round": a.round, "psu": d["v021"], "strata": d["v022"], "state": d["v024"], "district": d[distcol],
                        "weight": d["v005"] / 1e6, "rural": (d["v025"] == 2).astype(int),
                        "age_m": d["b19"] if "b19" in d else d["v008"] - d["b3"]})
    out["first_source"] = d["h44a"].map(cw)
    out["any_source"] = (d[[c for c in SOURCES[:24] if c in d]] == 1).any(axis=1).astype(int)
    for c in ["h11b", "h22", "h31", "h31b", "h38", "h39", "h44a", "h44b", "hw70", "hw71", "hw72", "hw1", "b4", "bord", "v012", "v106", "v130", "s116",
              "v190", "v191", "midx"] + SOURCES + TREAT:
        if c in d:
            out[c] = d[c]
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"nfhs{a.round}_diarrhoea.parquet")
    out.to_parquet(p, index=False)
    print(f"  wrote {os.path.relpath(p, REPO)}: {len(out):,} living children with diarrhoea in the last 2 weeks "
          f"({int((d['h11b'] == 0).sum()):,} without blood in stool)")
    if not a.keep:
        os.remove(path)
        print("  removed unpacked .DTA")
    return 0


if __name__ == "__main__":
    sys.exit(main())
