# Go/no-go precision check, 28 November 2026 (before the analysis plan was frozen)

Script: `src/00_precision_check.py`; outputs in `outputs/precision_*.csv`. Only sample sizes were computed; no treatment
variable was read, and minimum detectable differences use assumed proportions and design effects.

## Extract

Living children under five with diarrhoea in the two weeks before interview (H11 = 1 or 2; code 1 has no cases in
either round): NFHS-5 15,334 (13,871 without blood in stool); NFHS-4 22,500 (20,024). Raw counts of H11, H11B, B4 and
B5 match the surveys' frequency files exactly.

## Non-bloody diarrhoea, NFHS-5 (NFHS-4)

| | n |
|---|---|
| Children | 13,871 (20,024); Kish effective n 8,212 (10,726); 8,949 (11,404) clusters |
| With weight-for-height | 12,711 (18,513) |
| Severe wasting (WHZ < -3) | 1,036 (1,551) |
| First source: private hospital or doctor | 5,360 (8,335) |
| First source: public facility | 3,591 (3,689) |
| No advice or treatment sought | 3,544 (4,960) |
| First source: pharmacy | 581 (922) |
| First source: informal or other | 527 (1,518) |
| First source: community health worker (ASHA, anganwadi) | 235 (420) |
| First source: AYUSH | 33 (180) |
| Districts | 705 (639); median 15 (23) children per district; 200 (104) districts with fewer than 10 |

## Minimum detectable difference (80% power, two-sided 5%), NFHS-5

| Contrast | deff 1.5 | deff 2.5 |
|---|---|---|
| Pharmacy vs public facility (assumed p 0.2-0.5) | 6.1-7.7 pp | 7.9-9.9 pp |
| Severe wasting vs not (assumed p 0.2-0.5) | 4.4-5.6 pp | 5.7-7.2 pp |

## Decision: GO, with three design consequences

1. Pharmacy as first contact is small (4%): add "any pharmacy contact" as a secondary exposure and pool NFHS-4 and
   NFHS-5 for the pharmacy contrast; AYUSH is merged with informal/other.
2. Severe wasting is adequately sized for the targeting test.
3. District sample sizes are too small for direct estimates: district results use empirical Bayes shrinkage.

Provider codes differ between rounds (H12 letters and H44A codes 31-37): providers are mapped by label through
`docs/first_source_crosswalk.csv`.
