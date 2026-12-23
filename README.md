# ieeg-virtual-resection-public

Published iEEG "virtual-resection" biomarkers predict epilepsy-surgery outcome
well on their authors' own cohorts, but that outcome prediction does **not**
transfer to independent public data. The measures still localize the
epileptogenic zone; what fails to generalize is outcome separation, because it
depends on which patients the cohort contains. Different case types suit
different algorithms.

Full write-up: [PAPER.md](PAPER.md).

## Outcome AUC (seizure-free vs not)

| Measure | Authors' own data | HUP (ds004100) | Li (ds003029) |
|---|---|---|---|
| Synchronizability (Kini 2019) | 0.89 (0.825 on recovered series) | 0.57 | 0.66 |
| Neural fragility (Li 2021) | 0.89 (Random Forest) | 0.37 | 0.54 |

The published ~0.89 is a home-cohort result; on public cohorts both are near
chance. For synchronizability the gap is traceable: the public clips mark seizure
onset differently (the drop is onset-sensitive) and only 2 of 11 poor-outcome
patients are public.

## Localization holds up, outcome does not

Fragility localizes the clinical SOZ modestly but consistently (AUC ~0.62-0.69
across cohorts; the authors' own simple SOZ contrast is 0.56, not 0.89).
Localization generalizes; outcome prediction does not. They are different
problems.

## Candidacy routing

`run_candidacy_ds004100.py` scores P(good surgical candidate) from three
pre-treatment features (implant laterality, size, ictal beta involvement). A
focality score separates outcome at AUC 0.65 (lesional-status reference 0.64) and
sorts patients into two arms:

| Arm | n | surgical success |
|---|---|---|
| focal (small, unilateral, focal beta) | 19 | 79% |
| multifocal (large, bilateral, widespread) | 19 | 53% |

The focal arm is synchronizability's population; the multifocal arm is
fragility's. Match the algorithm to the arm.

## Reproduce

```
pip install numpy scipy pandas mne scikit-learn scikit-image openpyxl
DS004100_ROOT=/path/to/ds004100 python run_fragility_ds004100.py
DS003029_ROOT=/path/to/ds003029 python run_fragility_ds003029.py
python hup_synchronizability_auc.py --data-root /path/to/ds004100
DS004100_ROOT=/path/to/ds004100 python run_candidacy_ds004100.py
```

A third biomarker, the Grinenko 2018 fingerprint (`fingerprint.py`,
`score_fingerprint.py`), is reimplemented in PAPER.md Scratch: it localizes best
and transfers across cohorts, yet still predicts outcome at chance.

No patient data are in this repository; only derived per-patient summary values
(`*.csv`).
