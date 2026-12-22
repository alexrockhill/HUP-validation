# ieeg-virtual-resection-public

Reproducibility study of iEEG "virtual-resection" outcome models on public data
only. The write-up is **[`PAPER.md`](PAPER.md)** — *"Patient selection is
critical in virtual-resection planning."* Its thesis: two published biomarkers
carry real **localizing** information on their authors' own cohorts, but their
reported **outcome-prediction** performance does not transfer to independent
public cohorts. The separation of good from poor outcomes turns out to depend on
which patients are in the cohort — patient selection — not on the measure alone.

The two biomarkers studied can both be reimplemented faithfully from the signal,
without any expert annotation step:

- broadband **synchronizability** (Kini, Bernabei et al., *Brain* 2019)
- neural **fragility** (Li et al., *Nat. Neurosci.* 2021)

Each is evaluated on its authors' own cohort and on independent public cohorts
(OpenNeuro [ds004100](https://openneuro.org/datasets/ds004100) "HUP" and
[ds003029](https://openneuro.org/datasets/ds003029) "Li").

Scripts (each takes a dataset root via `argv[1]` or a `DS004100_ROOT` /
`DS003029_ROOT` env var; no non-public data or internal tooling is required):

- `hup_synchronizability_auc.py`, `run_sync_ds003029.py` — synchronizability
- `neural_fragility.py`, `run_fragility_ds003029.py`, `run_fragility_ds004100.py` — fragility

```
pip install numpy scipy pandas mne scikit-learn openpyxl
```

The three sections below cover, in order: (1) replicating synchronizability,
(2) replicating fragility, and (3) each model's failure to replicate on the
other's dataset. Sections 1 and 2 each end with the replication provenance —
the authors' own code, the authors' own data, our script, and how closely the
two agree on that same data — because the whole argument collapses if the
re-implementation is simply wrong.

---

## 1. Synchronizability replication

The measure is the broadband synchronizability of Kini, Bernabei et al. — a
single network-synchrony score per 1-s window — and the feature is its drop from
before to after the marked seizure onset. For each seizure recording the script
takes the drop from the 60 s before onset to the 60 s after it, keeps the largest
drop over a patient's first three seizure recordings, and scores that value
against outcome. No resection or seizure onset zone is used.

### Reproduces on the authors' own data

The published headline is an AUC of 0.89 (95% CI 0.76–1.00) for the pre-ictal to
ictal change in whole-network broadband synchronizability, one value per
patient, with an in-sample threshold and no cross-validation. The cohort was 28
patients — 20 from HUP and 8 from the Mayo Clinic, all ECoG, 27 resections and
one ablation; good outcome = Engel I / ILAE 1–2 (17 good, 11 poor).

**The published effect is real in the authors' own numbers.** The authors'
analysis notebook (`ieeg-portal/EpiVR`, notebook `e01A. Connectivity Matrix as
feature.ipynb`, with its `data/e01A_broadband_CC.csv` series — both present in
the repository history before commit `21df54d` "cleaning house") prints the
per-second synchronizability series for the cohort. Recomputing the paper's statistic from those series, for the 31 of 33
patients that are fully printed (only one good-outcome patient is absent and one
is printed truncated), reproduces the result: over the 26 fully recovered
patients (16 good / 10 poor) the paper's statistic gives **AUC 0.825**, and at
the paper's threshold (Δs = −0.0279) 13 of 16 good and 8 of 10 poor patients are
classified correctly. The recovered per-patient values are in
[`recovered_cohort_authors.csv`](recovered_cohort_authors.csv) (`ds` is the
pre-to-ictal change; good outcome is `good`). The effect is driven mainly by the
Mayo patients; within HUP alone the separation is weaker.

### Does not re-derive from the public cohort

55 of the 58 public ds004100 patients have a usable seizure recording. The same
statistic on this cohort does **not** separate outcomes:

| Outcome split | Successful | AUC |
|---|---|---|
| Engel I–II vs III–IV | 42 of 55 | 0.581 |
| Engel I vs II–IV | 36 of 55 | 0.556 |

On the 40 public patients *not* in the paper the paper's own statistic is at
chance (≈0.57), and lower still on the mostly-SEEG implants that dominate the
public cohort.

The reasons are structural, not a coding difference — and they are a case study
in patient selection:

1. **The poor-outcome patients are mostly not public.** Only 16 of the paper's
   28 patients are in ds004100, and only 2 of its 11 poor-outcome patients. The
   eight Mayo patients — which carry most of the signal — are not in any open
   repository. They remain on the iEEG.org portal in a non-public tier.
2. **A different onset marker.** The public recordings are aligned to the
   unequivocal onset; the paper aligned to the earliest electrographic change,
   up to ~77 s earlier. This alone moves individual patients across the
   threshold.
3. **A shorter pre-ictal window.** Each public clip holds only 120 s before
   onset, so the paper's equal-length pre-ictal window cannot be built for the
   longer seizures.
4. **Different and fewer seizures per patient,** and a small number of contacts
   the paper kept that the public dataset marks bad — one such contact shifts a
   patient's synchronizability by ~0.09, more than the effect being measured.
5. **Updated outcomes.** Some patients' Engel scores changed with longer
   follow-up between the paper and the public release.

The measure as published separates outcomes in the original mostly-ECoG,
resection cohort — and that cohort's signal is reproducible from the authors'
released series — but it does not generalize to the broader, mostly-SEEG public
cohort, and the full 0.89 cannot be recomputed from open data because the
patients that produce it are not openly available.

### Method notes

Our pipeline follows the authors' published preprocessing code
(`ieeg-portal/EpiVR`, `akhambhati/Echobase`) step for step. One deliberate
deviation: Kini et al. compared each seizure's pre-ictal and ictal periods, while
this script uses fixed 60-s windows around the onset.

### Replication

- **Their code:** `ieeg-portal/EpiVR` — notebook `e01A. Connectivity Matrix as
  feature.ipynb`, with helper library `akhambhati/Echobase`.
- **Their data:** the synchronizability series the same repo released as
  `data/e01A_broadband_CC.csv` (present before commit `21df54d`), plus the raw
  recordings on iEEG.org and OpenNeuro.
- **Our code:** `hup_synchronizability_auc.py` (and `run_sync_ds003029.py`).
- **Match:** run on the authors' own released series, our scoring reproduces
  their published AUC — **0.825** over the 26 recoverable patients (**0.84** on
  HUP alone) against their **0.89**, as shown above. Where the public cohort
  diverges, it is the patients that differ, not the code.

---

## 2. Fragility replication

`neural_fragility.py` re-implements the neural fragility of Li et al. from
scratch in Python. Li et al.'s headline is a **median AUC of 0.89**
(0.88 ± 0.064 over tenfold cross-validation) for predicting **surgical
outcome** — produced by a Random Forest trained on each patient's full fragility
heatmap, over 91 patients at five centers. ds003029 is the public release of
that cohort.

```
DS003029_ROOT=/path/to/ds003029 python run_fragility_ds003029.py
```

Run on ds003029, our fragility concentrates in the clinically annotated seizure
onset zone (SOZ-vs-rest AUC **0.574 mean / 0.600 median**, n=30) — the signature
the paper reports. But a simple outcome score (mean fragility inside the SOZ −
outside) gives only **0.54**, nowhere near 0.89: the 0.89 comes from the trained
Random Forest over the whole heatmap, fit to this particular set of patients, not
from the biomarker alone.

### Replication

- **Their code:** archived at doi:10.34747/eagk-r33477 (a figure-reproduction
  notebook including an example of fragility run on patient 01) and in the
  authors' public GitHub repositories.
- **Their data:** OpenNeuro ds003029 — the authors' own released cohort.
- **Our code:** `neural_fragility.py` + `run_fragility_ds003029.py`, run on that
  same ds003029.
- **Match:** on the authors' own data our script reproduces their reported
  signature (fragility elevated in the SOZ). We did **not** retrain their Random
  Forest, so we neither reproduce nor dispute the 0.89 endpoint. A value-level
  comparison of per-channel fragility against the authors' released patient-01
  example is the one cross-check their public release does not expose as a
  downloadable file.

---

## 3. Failure to replicate on each other's datasets

Applied unchanged to the *other* model's public cohort, neither measure's
outcome separation transfers. The informative split is **localization vs
outcome**: fragility still localizes the epileptogenic zone about equally well
across cohorts, but outcome prediction collapses to chance.

| Measure \ cohort | Kini series (mostly private) | HUP (ds004100) | Li (ds003029) |
|---|---|---|---|
| Synchronizability drop | **0.83** (recovered series, n=26) | 0.56–0.58 (n=55) | 0.66 (n=31) |
| Neural fragility | — | 0.45 outcome / 0.62 loc (n=55) | **0.89 reported / 0.54 outcome / 0.60 loc** |

**Bold** marks each model on its authors' own cohort. The diagonal is where each
model was tuned and reported; the off-diagonal is where it must work to be a
transportable biomarker.

- **Synchronizability on the fragility cohort (ds003029).** Applied unchanged it
  gives **0.66** — above chance, below its home-cohort value (0.83).
- **Fragility on the synchronizability cohort (ds004100 / HUP).** From-scratch on
  55 patients: the outcome AUC is **0.45** — at chance. Notably the SOZ/resected
  **localization** AUC is **0.62**, essentially identical to ds003029 (0.60):
  fragility finds the epileptogenic zone about as well on both cohorts. That the
  localization lands in the same range on the new cohort also argues against a
  data-loading bug — the same code produces sensible per-channel fragility here;
  what does not transfer is the *outcome* separation, which needs the original
  paper's trained Random Forest (`fragility_ds004100.csv`).

```
DS004100_ROOT=/path/to/ds004100 python run_fragility_ds004100.py
DS003029_ROOT=/path/to/ds003029 python run_sync_ds003029.py
```

### Why patient selection is the critical variable

Across both biomarkers the same shape appears: **a strong outcome result on the
cohort where the method was developed, and a weak-to-moderate result everywhere
else** — even though localization holds up. The causes are not a single coding
error but a set of dependencies on which patients the cohort contains:

1. **Non-public signal.** For synchronizability, most poor-outcome and all Mayo
   patients — which carry the effect — are not openly available, so the public
   cohort is a biased subsample.
2. **Cohort composition.** The public cohorts are larger, more SEEG, and include
   more ablations than the original mostly-ECoG resection series.
3. **Modelling layer.** Fragility's headline 0.89 depends on a Random Forest
   trained on its home cohort; the biomarker's raw contrast is near chance.
4. **Annotation and preprocessing choices** (onset marker, montage, contact
   selection) each move individual patients by more than the effect size.

None of this shows the biomarkers are meaningless — each carries real localizing
information on its home cohort. It shows that the **published outcome
performance is not a transportable property of the measure**: it is a property of
the selected cohort. For virtual-resection planning, patient selection is
therefore the critical variable, and claims of generalizable outcome prediction
are not currently supported by independent public data.

No patient data are included in this repository; only derived per-patient
summary values (`*.csv`).
