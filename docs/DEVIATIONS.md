# Deviations from and clarifications of the analysis plan (v1.0, frozen 28 November 2026)

Each entry gives what changed, when, and why. Entries are made before the affected results are examined unless stated.

## D1. District maps use official boundaries through a documented crosswalk (28 November 2026, before district results were examined)

Plan sections 4 and 5 say district results would be mapped. DHS district boundaries do not follow India's official
boundaries, so they are not used. Maps use the udit-001/india-maps-data district compilation (sourced from the Local
Government Directory, Survey of India and Bhuvan; the same frame used in the author's earlier district atlas), which
follows the official boundary. NFHS-5 districts (frame of 1 March 2017) are linked to the current districts by
`src/04_district_crosswalk.py`: Census 2011 code, then name within State (with documented aliases), then parents of
districts created after the frame from a sourced table (`docs/new_district_parents.csv`). 694 of 707 NFHS-5 districts
were linked to a polygon; Mumbai/Mumbai Suburban and Delhi's 11 districts are single polygons in the boundary file and are not shaded;
five new districts with unconfirmed or multiple parents, and areas not surveyed by NFHS, are shown without an estimate.
Ranked dot plots with credible intervals accompany the maps. No estimate changes.

*Addendum (28 November 2026, after the first map render).* The official Leh polygon (about 155,000 km2) includes
Aksai Chin and Gilgit-Baltistan, which NFHS did not survey; shading it with the estimate from 16 Leh children would
imply data for that whole area. Leh is therefore drawn without an estimate and its value given in the district table,
leaving 693 of 707 districts mapped. This changes the display only; no estimate or flag changes.

## D2. Empirical Bayes prior: State-specific mean, national precision (clarification, 28 November 2026, before district results)

The plan specifies a beta-binomial model with a State-specific prior fitted by marginal maximum likelihood. Several
States and Union Territories have one to three districts, for which a State-specific prior precision cannot be
estimated. The prior therefore has a State-specific mean and a single precision shared across States, all fitted
jointly by marginal maximum likelihood on Kish effective sample sizes.

## D3. Sparse State fixed effects (note, 28 November 2026)

In the regression models for antibiotic without ORS and antimotility drugs, a few State indicator terms have
non-positive estimated variances because those States have no events. These are nuisance terms; the variances of the
exposure terms are positive and all reported estimates are unaffected in definition.
