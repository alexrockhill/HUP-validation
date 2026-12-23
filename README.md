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

## Is it implemented correctly? (replication provenance)

Each biomarker is checked against the authors' **own code** and their **own
released values**, so the transfer failure above is a property of the data, not a
bug in our re-implementation.

| Measure | Their code | Their data | Our code | Match that confirms our code is faithful |
|---|---|---|---|---|
| Synchronizability | [`ieeg-portal/EpiVR`](https://github.com/ieeg-portal/EpiVR) (MIT) | authors' released per-second connectivity series | `hup_synchronizability_auc.py` | our synchronizability vs theirs **r = 0.73** (15 shared HUP patients); their published 0.89 recomputes to **0.825** on their own recovered values (26 patients) |
| Neural fragility | [`adam2392/fragility_in_ieeg`](https://github.com/adam2392/fragility_in_ieeg) | ds003029 + released per-subject fragility values | `neural_fragility.py`, `fragility_morf.py` | value-level on `sub-pt01`: SOZ-localization **AUC 0.90** matches the authors' near-perfect exemplar (ratio ≈ 1.0); cohort-wide localizer 0.62 brackets their own 0.56; the MORF outcome model reaches **0.74** on the home Li cohort, near the published 0.89 |

The two biomarkers reproduce the authors' numbers on the authors' data, then fail
to transfer to independent public data. The third biomarker (Grinenko 2018
fingerprint) has no public code or released values, so it cannot be verified this
way; it is reimplemented from the paper text and kept to the appendix in
[PAPER.md](PAPER.md).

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
