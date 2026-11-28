# Antibiotics instead of ORS and zinc for watery diarrhoea in Indian children: provider, nutritional status and districts

Code and derived outputs for a study by Siddalingaiah H S.

**Status:** analysis plan v1.0 frozen on 28 November 2026 (`docs/ANALYSIS_PLAN.md`) before any treatment outcome was
tabulated or modelled, and released as v0.1.0 with a Zenodo DOI. The extraction (`src/01_extract.py`) and a precision
check computed from sample sizes only (`docs/PRECISION_CHECK.md`) preceded it. Code and outputs follow in later releases.

**Archived:** analysis plan v0.1.0, doi:[10.5281/zenodo.24629725](https://doi.org/10.5281/zenodo.24629725) (concept DOI: [10.5281/zenodo.24629724](https://doi.org/10.5281/zenodo.24629724)).

## Data

NFHS-4 and NFHS-5 unit-level files from the DHS Program (registration required). Unit-level survey files are not redistributed; obtain them from the original provider.
Only code and aggregate outputs are kept here.

## Layout

| Folder | Content |
|---|---|
| `docs/` | Analysis plan and data notes |
| `src/` | Analysis code |
| `outputs/` | Aggregate results tables (no unit-level data) |
| `tests/` | Checks of the data build and of the results |

## Licence

Code: MIT (`LICENSE`). Derived aggregate outputs: CC BY 4.0 (`LICENSE-DATA`).

## Citation

See `CITATION.cff`.
