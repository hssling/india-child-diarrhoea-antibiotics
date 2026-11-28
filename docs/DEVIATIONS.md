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

## D4. District prior: State means shrunk toward the national mean (28 November 2026, after district results were seen)

The plan (section 4) specifies a beta-binomial prior with a State-specific mean fitted by marginal maximum likelihood.
In States and Union Territories with one to four districts this mean is estimated from the same few districts it is
meant to stabilise. Where none of their children received the treatment, it falls to the boundary and the posterior
collapses (Lakshadweep and Dadra & Nagar Haveli and Daman & Diu: antibiotic estimate 0.0%, interval 0.0-0.0). Small
Union Territories were also flagged on a prior built from 8-16 children (Yanam, Karaikal, Lakshadweep).

The primary district model is therefore three-level. District proportions follow Beta(mu_s phi, (1 - mu_s) phi), and
State logit means follow Normal(mu0, tau^2). mu0, tau and phi are fitted by marginal maximum likelihood, with the
State means integrated out by 40-node Gauss-Hermite quadrature. District posteriors are mixtures over the State
mean, so uncertainty about a small State's mean widens its districts' intervals. The plan's model is the limiting
case as tau grows large. Because tau is estimated, no threshold on State size is needed. This change was made after
the district results had been seen.

The plan-specified model is reported as a sensitivity analysis: the columns `*_planprior` in `outputs/a3_districts.csv`
and the flag counts in `outputs/a3_summary.csv`.

## D5. Variance estimation clusters on primary sampling units without stratum terms (recorded 28 November 2026, while drafting)

The plan (section 4) names sampling weights, strata and primary sampling units with Taylor linearisation. The code
(`src/survey_glm.py`, `wmean` in `src/02_analysis.py`) uses the weights and a cluster-robust (linearised) variance with
primary sampling units as clusters, but does not include the strata. With clusters sampled within strata, leaving out
the stratification usually gives equal or slightly larger standard errors, so the confidence intervals are, if anything,
conservative. Point estimates are unaffected. This was noticed while the manuscript was being drafted, after the
results had been seen; the analysis was not changed.

## D6. Post hoc analyses added at internal review (28 November 2026, after all results were seen)

None of these was in the plan; each is labelled post hoc wherever reported (`src/07_strengthen.py`, outputs `x1`-`x7`).
Fever (H22) and cough with short, rapid breaths (H31, H31B; the DHS definition of symptoms of acute respiratory
infection) were added to the extract (`src/01_extract.py`; existing columns unchanged on re-extraction).

1. Other possible indications: share of children given antibiotics without bloody diarrhoea, severe wasting, fever or
   cough with fast breathing; adjusted antibiotic use by fever and by cough with fast breathing; first-source contrasts
   among children with neither.
2. Misclassification: an unknown pill, syrup or injection (H15G, H15I) counted as an antibiotic (upper bound).
3. Unmeasured confounding: E-values for the pharmacy-public risk ratios.
4. Doubly robust estimation (augmented inverse probability weighting) of the pharmacy-public contrasts.
5. Benjamini-Hochberg q values across the 25 first-source contrasts in each survey.
6. First-source contrasts adjusted also for fever and cough with fast breathing; among children with a single source
   of care (or none); among children aged 6-59 months. Targeting among care-seekers (with and without adjustment for
   fever and cough with fast breathing) and among children aged 6-59 months. ORS among children given an antibiotic,
   by first source.
7. District inference: Kish effective sizes divided by the national design effect for clustering; expected number of
   false flags; median shrinkage weight.

## D7. Departures from the plan identified at internal review (28 November 2026)

1. Pooled pharmacy contrast: the plan says "round as a covariate"; the model used State effects specific to each round,
   which absorb round and also allow State effects to differ between rounds.
2. "Adding any pharmacy contact" (plan section 4) had been run as a replacement exposure with children who sought no
   care in the reference group. It is now run as written (an added covariate in the first-source model), and the
   exposure version is restricted to children for whom care was sought.
3. Models are complete-case for covariates (about 5% of children, mostly missing caste or tribe); this was not stated
   in the plan.
4. Wasting (z < -2) and stunting (height-for-age z < -2), defined in the plan, are reported descriptively only.
5. Exploratory feeding outcome: H39 code 1 ("never gave food", young infants) is now excluded rather than coded as not
   fed.
6. State change counts in the text are restricted to units with at least 50 children in each survey, because Wald
   intervals are unreliable in smaller cells; all units remain in the supplementary table.

Timing of the plan: frozen in commit 636f235 (28 November 2026, 19:54 IST) and archived on Zenodo
(doi:10.5281/zenodo.24629725, recorded in commit d6f68eb, 19:56 IST) before the first commit of outcome-analysis code
(2b80dd4, 20:21 IST). The precision check that preceded the freeze used sample sizes only.
