# Antibiotics, ORS and zinc for childhood diarrhoea in India: source of care, targeting and districts

Code, analysis plan and aggregate results for a study by Siddalingaiah H S (Shridevi Institute of Medical Sciences and
Research Hospital, Tumkur, India), using the National Family Health Surveys 2015-16 (NFHS-4) and 2019-21 (NFHS-5).

**Status:** v1.0.0, the release that accompanies submission of the manuscript. The analysis plan (`docs/ANALYSIS_PLAN.md`,
v1.0) was frozen on 28 November 2026 in commit 636f235 and archived as v0.1.0 before any outcome-analysis code was
committed (first such commit 2b80dd4). Every departure from the plan, and every analysis added after results were seen,
is listed with its timing in `docs/DEVIATIONS.md` (D1-D7).

**Archived:** v1.0.0 [10.5281/zenodo.24631949](https://doi.org/10.5281/zenodo.24631949); analysis plan v0.1.0
[10.5281/zenodo.24629725](https://doi.org/10.5281/zenodo.24629725); concept DOI (all versions)
[10.5281/zenodo.24629724](https://doi.org/10.5281/zenodo.24629724).

## Data

NFHS-4 and NFHS-5 children's recode files (KR) from the DHS Program (registration required). Unit-level survey files are
never redistributed; only code and aggregate outputs are kept here. District boundaries (Local Government Directory,
Survey of India and Bhuvan compilation, github.com/udit-001/india-maps-data) are not redistributed either.

## Reproducing the results

```
python -I src/01_extract.py --round 5 --zipdir <folder with IAKR7EDT.zip> --workdir <scratch folder>
python -I src/01_extract.py --round 4 --zipdir <folder with IAKR74DT.zip> --workdir <scratch folder>
python -I src/00_precision_check.py       # sample sizes only (run before the plan was frozen)
python -I src/02_analysis.py               # aims 1, 2 and 4, planned sensitivity and exploratory analyses
python -I src/03_districts.py              # aim 3: empirical Bayes district estimates
python -I src/04_district_crosswalk.py     # survey districts to official polygons (needs data_raw/boundaries)
python -I src/05_maps.py                   # Figure 2
python -I src/06_figures.py                # Figure 1, supplementary figures (DAG, district dot plots)
python -I src/07_strengthen.py             # post hoc analyses (deviation D6)
python -I tests/check_outputs.py           # consistency checks on the aggregate outputs
```

## Outputs (`outputs/`)

| File | Content |
|---|---|
| `desc_flow.csv`, `desc_by_source.csv` | Sample flow; characteristics by first source of care |
| `a1_crude_by_source.csv`, `a1_adjusted_by_source.csv`, `a1_pooled_pharmacy.csv` | Treatment by first source (aim 1) |
| `a2_targeting.csv`, `a2_share_without_indication.csv` | Targeting of antibiotics (aim 2) |
| `a3_districts.csv`, `a3_summary.csv`, `a3_states.csv` | District estimates and flags (aim 3) |
| `a4_change.csv` | National and State change between surveys (aim 4) |
| `sens_antibiotic.csv`, `explor_*.csv` | Planned sensitivity and exploratory analyses |
| `x1_*` to `x7_*` | Post hoc analyses (D6): other indications, misclassification bound, E-values, doubly robust estimates, false discovery rates, robustness of contrasts and targeting, district inference |
| `figures/` | Figures with their legends |

## Licence

Code: MIT (`LICENSE`). Derived aggregate outputs: CC BY 4.0 (`LICENSE-DATA`).

## Citation

See `CITATION.cff`.
