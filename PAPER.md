# Patient selection is critical in virtual-resection planning

**Draft — reproducibility study. All numbers below are produced by the scripts in
this repository from publicly available data (OpenNeuro
[ds004100](https://openneuro.org/datasets/ds004100) "HUP" and
[ds003029](https://openneuro.org/datasets/ds003029) "Li"). No non-public data are
used.**

## Summary

Two intracranial-EEG (iEEG) biomarkers that can be reimplemented faithfully from
the signal — without any expert annotation step — have been published as strong,
generalizable predictors of epilepsy-surgery outcome:

| Model | Reference | Published headline |
|---|---|---|
| Broadband **synchronizability** drop | Kini, Bernabei et al., *Brain* 2019 | AUC 0.89 |
| **Neural fragility** | Li et al., *Nat. Neurosci.* 2021 | surgical-outcome AUC 0.89 (median) |

Each is reported as a measure that separates good from poor surgical outcomes.
We re-derive each one with a transparent, dependency-free implementation and ask
two questions: (1) does the effect reproduce on the authors' *own* cohort, and
(2) does it transfer to an *independent* public cohort — including the dataset of
the other model? The pattern is consistent: the home-cohort effect is real, but
it attenuates toward chance on independent public data, and neither measure
transfers cleanly across cohorts. The measures still *localize* the epileptogenic
zone across cohorts; what fails to transfer is *outcome separation*, and it fails
because it depends on which patients the cohort contains — patient selection — not
on the measure alone.

(An annotation-based model — the visual gamma × preictal spike feature of
Abdallah et al., *Ann. Neurol.* 2025 — requires expert spike marking and so
cannot be reimplemented faithfully here; it is deliberately left out of this
study.)

## The cross-cohort matrix

Outcome AUCs (good outcome = seizure-free / Engel I; higher AUC = better
separation). **Bold** marks each model on its authors' own cohort — Kini's
recovered Mayo+HUP series for synchronizability, and ds003029 itself for Li's
fragility.

| Measure \ cohort | Kini series (mostly private) | HUP (ds004100) | Li (ds003029) |
|---|---|---|---|
| Synchronizability drop | **0.83** (recovered series, n=26) | 0.56–0.58 (n=55) | 0.66 (n=31) |
| Neural fragility | not computed‡ | 0.45 outcome / 0.62 loc (n=55)† | **0.89 reported / 0.54 outcome / 0.60 loc**§ |

‡ Fragility was not applied to Kini's private series (no access, and it is a
different modelling task).
† From-scratch HUP fragility: outcome AUC 0.45 (SOZ-minus-rest score); SOZ/resected
localization AUC 0.62. Localization on HUP is essentially the same as on ds003029
(0.60) — fragility localizes the epileptogenic zone about equally on both cohorts
— but the outcome score is at chance on HUP.
§ ds003029 *is* the public release of Li's authors'-own cohort. Li report a
median outcome AUC of **0.89** there (tenfold-CV Random Forest over fragility
heatmaps, 91 patients across five centers). Our from-scratch fragility reproduces
the paper's reported SOZ signature (SOZ-vs-rest AUC 0.60, n=30) but, with a simple
SOZ-minus-rest outcome score, gives only 0.54 for outcome — the published 0.89
lives in the trained classifier and the selected cohort, not in the biomarker
alone.

The diagonal (home cohort) is where each model was tuned and reported; the
off-diagonal is where it must work to be a biomarker. The informative split is
*localization vs outcome*: fragility localizes equally on both cohorts (0.60–0.62)
but predicts outcome only at chance (0.45–0.54) once the trained-classifier layer
is removed, and synchronizability's outcome separation does not survive leaving
the authors' own cohort (0.56–0.66 vs 0.83).

## 1. Synchronizability (Kini / Bernabei 2019)

The measure is the broadband network-synchronizability of the paper — one
synchrony score per window — and the feature is its drop from before to after
seizure onset (see the repository README for the full method and the detailed
replication audit).

- **Reproduces on the authors' own data.** Recomputing the paper's statistic
  from the authors' released per-second synchronizability series
  (`ieeg-portal/EpiVR`) gives AUC **0.825** over the 26 recoverable patients
  (Mayo 1.00, HUP 0.84). The published effect is real in their numbers.
- **Does not re-derive from public data.** On the full public HUP cohort the
  same statistic gives **0.58** (Engel I–II vs III–IV) / **0.556** (Engel I vs
  rest); on the 40 public patients *not* in the paper it is ≈0.45–0.49. The
  poor-outcome and Mayo patients that carry the signal are not openly available,
  and the public recordings differ in onset marker, pre-ictal window length, and
  retained contacts (README §Replication status).
- **Cross-dataset.** Applied unchanged to the Li fragility cohort (ds003029) it
  gives **0.66** — above chance, below the home-cohort value.

Scripts: `hup_synchronizability_auc.py`, `run_sync_ds003029.py`,
`recovered_cohort_authors.csv`.

## 2. Neural fragility (Li 2021)

`neural_fragility.py` re-implements neural fragility from scratch in Python.
Li et al.'s headline is a **median AUC of 0.89** (0.88 ± 0.064, tenfold
cross-validation) for predicting **surgical outcome**, from a Random Forest
trained on each patient's fragility heatmap over 91 patients at five centers
(ds003029 is the public release of that cohort).

- **Localizes the SOZ on ds003029.** Per-patient SOZ-vs-rest fragility gives an
  AUC of **0.574 mean / 0.600 median** across 30 patients — above chance,
  reproducing the paper's reported signature that fragility concentrates in the
  SOZ.
- **The biomarker alone does not reach 0.89.** A simple outcome score (mean
  fragility inside the clinical SOZ − outside) gives **0.54** on ds003029. The
  published 0.89 comes from the trained Random Forest over the whole heatmap, fit
  to this cohort — not from the biomarker alone; the gap is the modelling layer.
- **Does not predict outcome on HUP.** From-scratch on ds004100 (n=55): the
  outcome AUC is **0.45** — at chance. Notably the SOZ/resected **localization**
  AUC is **0.62**, essentially identical to ds003029 (0.60): fragility finds the
  epileptogenic zone about as well on both cohorts, but that localization does not
  translate into outcome prediction without the paper's trained classifier
  (`fragility_ds004100.csv`).

Replication: their code is archived at doi:10.34747/eagk-r33477 (figure
notebook, incl. a patient-01 fragility example) and in the authors' GitHub; their
data is OpenNeuro ds003029; our `run_fragility_ds003029.py` runs on that same
data and reproduces the SOZ-elevation signature. We did not retrain their Random
Forest, so the 0.89 endpoint is neither reproduced nor disputed here.

Scripts: `neural_fragility.py`, `run_fragility_ds003029.py`,
`run_fragility_ds004100.py`.

## Interpretation

Across both biomarkers the same shape appears: **a strong result on the cohort
where the method was developed, and a weak-to-moderate result everywhere else.**
The causes are not a single coding error but a set of structural and
methodological dependencies:

1. **Non-public signal.** For synchronizability, most poor-outcome and all Mayo
   patients — which carry the effect — are not openly available.
2. **Annotation and preprocessing choices** (onset marker, montage, contact
   selection, expert vs automatic marking) each move individual patients by more
   than the effect size.
3. **Modelling layer.** Fragility's headline 0.89 depends on a Random Forest
   trained over the biomarker heatmap, not the biomarker alone; the raw contrast
   is near chance.
4. **Cohort composition.** The public cohorts are larger, more SEEG, and include
   more ablations than the original mostly-ECoG resection series.

None of this shows the biomarkers are meaningless — each carries real
localizing information on its home cohort. It shows that the **published outcome
performance is not a transportable property of the measure; it is a property of
the selected cohort.** For virtual-resection planning, patient selection is
therefore the critical variable: claims of generalizable outcome prediction are
not currently supported by independent public data, and reporting these models
as validated surgical predictors is premature.

## Reproducing

```
pip install numpy scipy pandas mne scikit-learn openpyxl
# point each script at a local copy of the public dataset:
DS004100_ROOT=/path/to/ds004100 python run_fragility_ds004100.py
DS003029_ROOT=/path/to/ds003029 python run_fragility_ds003029.py
DS003029_ROOT=/path/to/ds003029 python run_sync_ds003029.py
python hup_synchronizability_auc.py --data-root /path/to/ds004100
```

No patient data are included in this repository; only derived per-patient
summary values (`*.csv`).
