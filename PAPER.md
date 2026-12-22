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

Outcome AUCs on public data (good outcome = seizure-free / Engel I), for the
ECoG resection patients that overlap the original cohorts, the full HUP release,
and the Li cohort. The published home-cohort numbers (synchronizability 0.825 on
the authors' series; fragility 0.89 from a Random Forest) are reported in §1–2.

| Measure \ cohort | ECoG resection (Kini∩public, n=20) | HUP all (ds004100, n=55) | Li (ds003029, n=30) |
|---|---|---|---|
| Synchronizability | 0.64 | 0.57 | 0.66 |
| Neural fragility | **0.73** | 0.37 | 0.54 |

Each measure appears on its own cohort extended to public data (ECoG/HUP for
synchronizability, Li for fragility) and on the other's. The pattern is the
thesis: **on the ECoG resection cohort both methods were built for, outcome
prediction is above chance (0.64, 0.73); broadening to the full, mostly-SEEG,
more-ablation public cohort collapses it toward chance (0.57, 0.37).** Patient
selection — not the measure — carries the performance.

Localization is a separate story and holds up: fragility localizes the SOZ
modestly but consistently (ds004100 0.69, ds003029 0.62), in line with the
authors' *own* simple SOZ-vs-SOZC localization (0.56, computed from their
released per-subject fragility — not 0.89). The measure is implemented faithfully
(validated below); what fails to transfer off the ECoG resection cohort is
*outcome* prediction.

## 1. Synchronizability (Kini / Bernabei 2019)

The measure is the broadband network-synchronizability of the paper — one
synchrony score per window — and the feature is its drop from before to after
seizure onset (see the repository README for the full method and the detailed
replication audit).

- **Reproduces on the authors' own data, at both stages.** Our pipeline computes
  synchronizability from the raw signal matching the authors' released per-second
  series (`ieeg-portal/EpiVR`; Pearson r = 0.73 across the 15 patients shared
  with ds004100), and recomputing the paper's statistic from that series gives
  AUC **0.825** over the 26 recoverable patients. The published effect is real in
  their numbers.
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

Because ds003029 is the authors' own data and `adam2392/fragility_in_ieeg` ships
their per-subject fragility values, the re-implementation is checked at the value
level:

- **Validated on pt1 (the paper's exemplar).** The authors localize pt1's SOZ
  near-perfectly (ratio ≈ 1.0 over 4 seizures); ours gives **AUC 0.90**. Getting
  there exposed and fixed two real bugs — a per-channel z-score that erased the
  signal, and the wrong perturbation orientation (row vs column); before the fix
  pt1 was 0.39, at chance.
- **Validated cohort-wide.** The authors' own fragility, as a simple SOZ-vs-SOZC
  localizer, is only **0.56** across their 89 subjects (not 0.89); ours gives
  **0.62** on ds003029, bracketing it. Both show the biomarker is a modest
  localizer — the 0.89 is the Random Forest over the heatmap.
- **Outcome.** A simple SOZ-minus-rest outcome score gives **0.54** on ds003029
  and **0.37** on the full HUP cohort — at chance — but **0.73** on the ECoG
  resection subset of HUP (the matrix above): outcome prediction depends on which
  patients are in the cohort, not on the biomarker alone.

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
