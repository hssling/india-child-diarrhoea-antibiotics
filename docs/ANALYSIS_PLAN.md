# Analysis plan: wrong drug, wrong child? Antibiotics, ORS and zinc for childhood diarrhoea in India

Version 1.0, frozen 28 November 2026. Author: Siddalingaiah H S (Shridevi Institute of Medical Sciences and Research
Hospital, Tumkur, India). Any departure from this plan will be reported as a deviation with its reason.

Antibiotic, ORS and zinc use among children under five with diarrhoea, by first
source of care, nutritional status and district, National Family Health Survey 2019-21 (NFHS-5) with replication in
2015-16 (NFHS-4).

**What had been done before freezing.** The children's recode was extracted for both rounds and checked against the
surveys' frequency files; a precision check computed sample sizes only (`docs/PRECISION_CHECK.md`). No antibiotic,
ORS, zinc or other treatment variable had been tabulated or modelled.

## 1. Background and aims

WHO guidance recommends ORS and zinc for acute watery diarrhoea and reserve antibiotics for bloody diarrhoea
(dysentery), suspected cholera with severe dehydration, and children with severe acute malnutrition. Antibiotics given
for watery diarrhoea do not help, add to antimicrobial resistance, and often replace ORS. Published NFHS analyses
describe ORS coverage by district and ORS and zinc use by household characteristics; none examines antibiotic use for
watery diarrhoea by where care was first sought, whether antibiotics reach the children who need them, or how this
varies across districts.

Aims:
1. Estimate, among children with non-bloody diarrhoea, the use of antibiotics, of antibiotics without ORS, of ORS with
   zinc, and of antimotility drugs, overall and by first source of care.
2. Test whether antibiotic use is targeted to children for whom it is indicated: bloody against non-bloody diarrhoea,
   and severe wasting against no severe wasting.
3. Estimate district-level antibiotic use for non-bloody diarrhoea and ORS-with-zinc coverage, and identify districts
   where both problems coincide.
4. Replicate aims 1 and 2 in NFHS-4 and describe change between rounds at national and State level.

## 2. Data

NFHS-5 (2019-21) and NFHS-4 (2015-16) children's recodes (KR), obtained from the DHS Program under its terms of use;
unit-level data are never redistributed. Population: living children aged 0-59 months whose mother reported diarrhoea
in the two weeks before interview (H11 = 1 or 2). Primary analysis population: those without blood in stool (H11B = 0).

## 3. Definitions

**Outcomes** (each 0/1; "don't know" = missing):
- Antibiotic: antibiotic pill or syrup (H15) or antibiotic injection (H15B).
- Antibiotic without ORS: antibiotic and no ORS (H13 not 1 or 2).
- ORS: H13 = 1 or 2 (spontaneous or probed).
- ORS with zinc: ORS and zinc (H15E).
- Antimotility drug: H15A.

**Exposures:**
- First source of care (H44A, mapped by label: `docs/first_source_crosswalk.csv`): public facility (reference);
  private hospital or doctor (including NGO/trust facilities); pharmacy; community health worker (ASHA, anganwadi);
  informal or other (private paramedic, other private, shop, traditional healer, friend or relative, AYUSH, other);
  no advice or treatment sought (no H12A-X source).
- Any pharmacy contact (H12K) - secondary exposure.
- Nutritional status (WHO 2006 standards, from the recode z-scores): severe wasting (weight-for-height z < -3);
  wasting (< -2); stunting (height-for-age z < -2). Flagged z-scores are excluded.

**Covariates:** child age (months, categories 0-5, 6-11, 12-23, 24-35, 36-59), sex, birth order, mother's education,
household wealth quintile, caste/tribe, religion, urban or rural residence, State.

## 4. Analysis

All estimates use the survey design (sampling weights, strata, primary sampling units; Taylor linearisation).

**Aim 1.** Weighted percentages with 95% confidence intervals, overall and by first source of care. Survey-weighted
logistic regression of each outcome on first source of care, adjusted for the covariates; results reported as
adjusted percentages (marginal standardisation) and adjusted percentage-point differences from public facilities,
with 95% CIs.

**Aim 2 (targeting).** Among all children with diarrhoea, adjusted percentage-point difference in antibiotic use
between bloody and non-bloody diarrhoea; among children with non-bloody diarrhoea and a valid weight-for-height,
between severe wasting and no severe wasting. Antibiotics are judged targeted if use is clearly higher (95% CI above
zero) where indicated. Also reported: the share of all antibiotic courses for diarrhoea given to children with
non-bloody diarrhoea and no severe wasting (antibiotics without an indication).

**Aim 3 (districts).** District direct estimates (weighted) of antibiotic use for non-bloody diarrhoea and of ORS with
zinc, with Kish effective sample sizes, are shrunk by empirical Bayes (beta-binomial with a State-specific prior,
fitted by marginal maximum likelihood) to stabilise districts with few children. Districts are flagged as "high
antibiotic, low ORS-zinc" if their shrunken antibiotic use is above, and ORS-zinc coverage below, the national value
with posterior probability of at least 0.9 for each. Results mapped; the number of districts flagged is reported.

**Aim 4.** Aims 1 and 2 repeated in NFHS-4. National and State changes between rounds with 95% CIs (independent
samples). District change is not estimated, because district boundaries changed between rounds.

**Pooled analysis.** The pharmacy contrast (aim 1) is also estimated in NFHS-4 and NFHS-5 pooled, with round as a
covariate, because pharmacy is a small group in each round.

**Multiplicity.** Five outcomes and one primary exposure; primary inferences use 95% CIs. District flagging uses the
posterior probability rule above.

**Sensitivity analyses:** all children with diarrhoea (including bloody); antibiotic defined by pills or syrups only;
children for whom care was sought only; adding any pharmacy contact; complete-case against inclusion of "don't know"
as no.

**Exploratory (labelled as such):** first source by wealth; feeding during illness (H38, H39) by first source;
unknown pills or injections (H15G, H15I) as a measure of reporting uncertainty.

## 5. Outputs

Table of outcomes by first source; forest plot of adjusted differences; targeting table; district maps (antibiotic
use, ORS-zinc, coincidence); NFHS-4 replication; State change.

## 6. Target journals

Indian Pediatrics (fee status to be verified on the journal's site before submission); alternative: Archives of Disease
in Childhood (hybrid; no fee on the subscription route).
