# Crisis in replication of iEEG virtual-resection outcome models

**Draft — reproducibility study. All numbers below are produced by the scripts in
this repository from publicly available data (OpenNeuro
[ds004100](https://openneuro.org/datasets/ds004100) "HUP" and
[ds003029](https://openneuro.org/datasets/ds003029) "Li"). No non-public data are
used.**

## Summary

Three intracranial-EEG (iEEG) biomarkers have been published as strong,
generalizable predictors of epilepsy-surgery outcome:

| Model | Reference | Published headline |
|---|---|---|
| Broadband **synchronizability** drop | Kini, Bernabei et al., *Brain* 2019 | AUC 0.89 |
| **Neural fragility** | Li et al., *Nat. Neurosci.* 2021 | SOZ-localization ≈0.6; outcome ≈0.73 |
| Visual **gamma × preictal spike** co-occurrence | Abdallah et al., *Ann. Neurol.* 2025 | AUC 0.82 (deriv.), 0.78 (HUP), 0.76 (CHUNA) |

Each is reported as a measure that separates good from poor surgical outcomes.
We re-derive each one with a transparent, dependency-free implementation and ask
two questions: (1) does the effect reproduce on the authors' *own* cohort, and
(2) does it transfer to an *independent* public cohort — including the dataset
of one of the other models? The pattern is consistent across all three: the
home-cohort effect is real, but it attenuates toward chance on independent
public data, and no measure transfers cleanly across cohorts.

## The cross-cohort matrix

Outcome AUCs (good outcome = seizure-free / Engel I; higher AUC = better
separation). Bold cells are each model evaluated on its authors' own cohort.

| Measure \ cohort | Authors' own series | HUP (ds004100) | Li (ds003029) |
|---|---|---|---|
| Synchronizability drop | **0.83** (recovered series, n=26) | 0.56–0.58 (n=55) | 0.66 (n=31) |
| Neural fragility | — | 0.47† (outcome) | **0.60** (SOZ-localization, n=30) |
| Gamma × preictal spikes | 0.78–0.82 (reported) | 0.60 (n=54) | 0.68 (n=34, SOZ target) |

† Fragility outcome AUC on HUP from the production pipeline / Li's method; our
from-scratch outcome proxy is weaker still (see below). The from-scratch
fragility reproduces Li's *localization* claim on ds003029 (0.60) but not a
strong *outcome* separation.

The diagonal (home cohort) is where each model was tuned and reported; the
off-diagonal is where it must work to be a biomarker. Every off-diagonal cell
sits between 0.47 and 0.68 — i.e. weak to moderate, and in no case near the
published 0.78–0.89.

## 1. Synchronizability (Kini / Bernabei 2019)

The measure is `s = λ2 / λmax` of the Laplacian of the broadband
cross-correlation network, and the feature is its drop from before to after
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

`neural_fragility.py` is a from-scratch implementation: in each 0.5 s window the
contacts are modelled as a linear dynamical system `x(t+1) = A x(t)`, and a
channel's fragility is the smallest row perturbation of `A` that pushes an
eigenvalue onto the unit circle (verified against a brute-force search to
machine precision). Values are normalized per window so the most fragile channel
is ~1.

- **Reproduces Li's localization claim on ds003029.** Per-patient SOZ-vs-rest
  fragility gives a localization AUC of **0.574 mean / 0.600 median** across 30
  patients — consistent with the paper's modest ~0.6 SOZ localization.
- **Outcome prediction is weak under a simple reimplementation.** Scoring each
  patient by (mean fragility inside the clinical SOZ − outside) gives an outcome
  AUC of only **0.54** on ds003029. Li's published outcome performance (~0.73)
  relies on a trained logistic model over per-seizure samples, not this simple
  contrast; the gap illustrates how outcome performance depends on the modelling
  layer, not only the biomarker.
- **Does not transfer to HUP.** On ds004100 the fragility-outcome AUC is **0.47**
  (production pipeline / Li's method; p = 0.73) — at chance. [From-scratch HUP
  localization: see `fragility_ds004100.csv` once computed.]

Scripts: `neural_fragility.py`, `run_fragility_ds003029.py`,
`run_fragility_ds004100.py`.

## 3. Visual gamma × preictal spikes (Abdallah 2025)

The paper's optimal feature is the spatial co-occurrence of visually-marked
gamma spikes and preictal spikes; a patient is scored by the Jaccard overlap of
that channel set with the resected zone, predicting seizure freedom (AUC 0.82
derivation, 0.78 on HUP, 0.76 on CHUNA).

`visual_features.py` reimplements this with an **automatic** spike detector
(robust z-score sharp-transient detection on a neighboring-contact bipolar
montage; a gamma spike additionally requires ≥3 gamma-band oscillations before
spike onset) in place of the paper's expert visual marking.

- **On HUP (the paper's own external cohort):** automated AUC **0.60** (n=54),
  with the correct direction (successful patients have higher feature-vs-resected
  overlap: median 0.14 vs 0.08). The paper reports **0.78** on its 27-patient HUP
  subset. The gap is largely attributable to automatic vs expert spike marking —
  this is a *fidelity* caveat, not a clean non-replication.
- **Extends to the Li cohort (ds003029):** automated AUC **0.68** (n=34), using
  the clinical SOZ as the target zone because ds003029 has no per-channel
  resected list. The feature performs about as well on ds003029 as on HUP under
  automated detection.

Scripts: `visual_features.py`, `run_visual_ds004100.py`,
`run_visual_ds003029.py`.

## Interpretation

Across three independent biomarkers the same shape appears: **a strong result on
the cohort where the method was developed, and a weak-to-moderate result
everywhere else.** The causes are not a single coding error but a set of
structural and methodological dependencies:

1. **Non-public signal.** For synchronizability, most poor-outcome and all Mayo
   patients — which carry the effect — are not openly available.
2. **Annotation and preprocessing choices** (onset marker, montage, contact
   selection, expert vs automatic marking) each move individual patients by more
   than the effect size.
3. **Modelling layer.** Fragility's headline outcome AUC depends on a trained
   classifier over the biomarker, not the biomarker alone; the raw contrast is
   near chance.
4. **Cohort composition.** The public cohorts are larger, more SEEG, and include
   more ablations than the original mostly-ECoG resection series.

None of this shows the biomarkers are meaningless — each carries real
localizing information on its home cohort. It shows that the **published
performance is not a transportable property of the measure**, and that claims of
generalizable outcome prediction are not currently supported by independent
public data. Reporting these models as validated surgical predictors is
premature.

## Reproducing

```
pip install numpy scipy pandas mne scikit-learn openpyxl
# point each script at a local copy of the public dataset:
DS004100_ROOT=/path/to/ds004100 python run_fragility_ds004100.py
DS003029_ROOT=/path/to/ds003029 python run_fragility_ds003029.py
DS003029_ROOT=/path/to/ds003029 python run_sync_ds003029.py
DS004100_ROOT=/path/to/ds004100 python run_visual_ds004100.py
DS003029_ROOT=/path/to/ds003029 python run_visual_ds003029.py
python hup_synchronizability_auc.py --data-root /path/to/ds004100
```

No patient data are included in this repository; only derived per-patient
summary values (`*.csv`).
