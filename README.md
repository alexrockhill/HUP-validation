# ieeg-virtual-resection-public

Published iEEG "virtual-resection" biomarkers predict epilepsy-surgery outcome
well on their authors' own cohorts, but that outcome prediction does **not**
transfer to independent public data. The measures still localize the
epileptogenic zone; what fails to generalize is outcome separation, because it
depends on which patients the cohort contains, not on the measure alone.
Different case types suit different algorithms.

Methods, scripts, and full results: **[PAPER.md](PAPER.md)**.

## Outcome AUC (seizure-free vs not)

| Measure | Published | HUP (ds004100) | Li (ds003029) |
|---|---|---|---|
| Synchronizability (Kini 2019) | 0.89 | 0.57 | 0.66 |
| Neural fragility (Li 2021, random forest) | 0.89 | 0.48 | **0.74** |

The published ~0.89 does not transfer to independent public data. Fragility's own
random forest still reaches **0.74 on its home Li cohort** but drops to **0.48 on
the independent HUP cohort**; synchronizability is 0.57 / 0.66, reproducing only
on the authors' recovered values. Localization, by contrast, holds up across
cohorts: localizing the epileptogenic zone and predicting outcome are different
problems.

## Match the algorithm to the case

Scoring surgical candidacy from pre-treatment features alone (implant laterality,
size, ictal beta involvement) sorts patients into two arms:

| Arm | surgical success |
|---|---|
| focal (small, unilateral, focal beta) | 79% |
| multifocal (large, bilateral, widespread) | 53% |

![Candidacy score by outcome, with the focal/multifocal threshold](candidacy_distribution.png)

Good-outcome (seizure-free) patients skew toward the focal end and poor-outcome
patients toward the multifocal end, but the distributions overlap (AUC 0.65): the
score sorts cases into arms, it does not cleanly separate them. The focal arm is
synchronizability's population; the multifocal arm is fragility's. The goal is not
one universal predictor but routing each patient to the algorithm validated on
cases like theirs.

No patient data are in this repository, only derived per-patient summary values.
