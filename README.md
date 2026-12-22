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
other's dataset.

---

## 1. Synchronizability replication

The measure is the broadband synchronizability of Kini, Bernabei et al.:
`s = λ2 / λmax` of the Laplacian of the cross-correlation network between
contacts, in 1-s windows. The feature is the drop in `s` from before to after
the marked seizure onset. For each seizure recording the script takes the drop
from the 60 s before onset to the 60 s after it, keeps the largest drop over a
patient's first three seizure recordings, and scores that value against outcome.
No resection or seizure onset zone is used.

```
python hup_synchronizability_auc.py --data-root /path/to/ds004100
```

The script needs the dataset's `participants.tsv` and, for each patient, the
`task-ictal` recordings (`run-01` to `run-03`) with their `channels.tsv` and
`events.tsv`. Contacts marked `good` are used, the onset is the `sz onset`
event, and outcome is the `engel` column.

### Reproduces on the authors' own data

The published headline is an AUC of 0.89 (95% CI 0.76–1.00) for the pre-ictal to
ictal change in whole-network broadband synchronizability, one value per
patient, with an in-sample threshold and no cross-validation. The cohort was 28
patients — 20 from HUP and 8 from the Mayo Clinic, all ECoG, 27 resections and
one ablation; good outcome = Engel I / ILAE 1–2 (17 good, 11 poor).

**The published effect is real in the authors' own numbers.** The authors'
analysis notebook (`ieeg-portal/EpiVR`, notebook `e01A`, recoverable from the
repository history) prints the per-second synchronizability series for the
cohort. Recomputing the paper's statistic from those series, for the 31 of 33
patients that are fully printed (only one good-outcome patient is absent and one
is printed truncated), reproduces the result:

| Group | n (good / poor) | AUC |
|---|---|---|
| Mayo only | 8 (1 / 7) | 1.000 |
| HUP only | 18 (15 / 3) | 0.844 |
| Combined (26 fully recovered paper patients) | 26 (16 / 10) | 0.825 |

At the paper's threshold (Δs = −0.0279), 13 of 16 good and 8 of 10 poor patients
are classified correctly. The recovered per-patient values are in
[`recovered_cohort_authors.csv`](recovered_cohort_authors.csv) (`ds` is the
pre-to-ictal change; good outcome is `good`). The effect is driven mainly by the
Mayo patients, whose single good-outcome case separates perfectly from seven
poor-outcome cases; within HUP the separation is weaker (0.844).

### Does not re-derive from the public cohort

55 of the 58 public ds004100 patients have a usable seizure recording. The same
statistic on this cohort does **not** separate outcomes:

| Outcome split | Successful | AUC, window every 3 s (default) | AUC, every second (`--step 1`) |
|---|---|---|---|
| Engel I–II vs III–IV | 42 of 55 | 0.581 | 0.581 |
| Engel I vs II–IV | 36 of 55 | 0.556 | 0.510 |

By implant, for Engel I–II vs III–IV (default windows): ECoG 0.639 (20 patients),
SEEG 0.538 (35 patients). On the 40 public patients *not* in the paper the
paper's own statistic is at chance (≈0.57 overall, ≈0.49 for SEEG).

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

Preprocessing per window follows the authors' published code
(`ieeg-portal/EpiVR`, `akhambhati/Echobase`): common average reference, AR(1)
prewhitening, 60 Hz notch, 5–115 Hz band, largest absolute normalized
cross-correlation within the lag window. Recordings above 512 Hz are downsampled
to about 512 Hz. Kini et al. compared the pre-ictal and ictal periods of each
seizure; this script uses fixed 60-s windows around the onset.

---

## 2. Fragility replication

`neural_fragility.py` is a from-scratch implementation of Li et al.: in each
0.5 s window the contacts are modelled as a linear dynamical system
`x(t+1) = A x(t)`, and a channel's fragility is the smallest row perturbation of
`A` that pushes an eigenvalue onto the unit circle (verified against a
brute-force search to machine precision). Values are normalized per window so the
most fragile channel is ~1.

```
DS003029_ROOT=/path/to/ds003029 python run_fragility_ds003029.py
```

### Reproduces Li's localization claim on ds003029

ds003029 **is** Li's authors'-own cohort. Per-patient SOZ-vs-rest fragility gives
a localization AUC of **0.574 mean / 0.600 median** across 30 patients —
consistent with the paper's modest ~0.6 SOZ localization. The biomarker carries
real localizing information on its home cohort.

### Outcome prediction is weak under a simple reimplementation

Scoring each patient by (mean fragility inside the clinical SOZ − outside) gives
an outcome AUC of only **0.54** on ds003029. Li's published outcome performance
(~0.73) relies on a trained logistic model over per-seizure samples, not this
simple contrast. The gap is the point: outcome performance lives in the
**modelling layer** over the biomarker, not in the biomarker alone, and that
layer was fit to this particular selection of patients.

---

## 3. Failure to replicate on each other's datasets

Applied unchanged to the *other* model's public cohort, neither measure's
outcome separation transfers. The informative split is **localization vs
outcome**: fragility still localizes the epileptogenic zone about equally well
across cohorts, but outcome prediction collapses to chance.

| Measure \ cohort | Kini series (mostly private) | HUP (ds004100) | Li (ds003029) |
|---|---|---|---|
| Synchronizability drop | **0.83** (recovered series, n=26) | 0.56–0.58 (n=55) | 0.66 (n=31) |
| Neural fragility | — | 0.45 outcome / 0.62 loc (n=55) | **0.73 reported / 0.54 outcome / 0.60 loc** |

**Bold** marks each model on its authors' own cohort. The diagonal is where each
model was tuned and reported; the off-diagonal is where it must work to be a
transportable biomarker.

- **Synchronizability on the fragility cohort (ds003029).** Applied unchanged it
  gives **0.66** — above chance, below its home-cohort value (0.83).
- **Fragility on the synchronizability cohort (ds004100 / HUP).** From-scratch on
  55 patients: the outcome AUC is **0.45** — at chance. Notably the SOZ/resected
  **localization** AUC is **0.62**, essentially identical to ds003029 (0.60):
  fragility finds the epileptogenic zone about as well on both cohorts, but that
  localization does not translate into outcome prediction without the trained
  classifier of the original paper (`fragility_ds004100.csv`).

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
3. **Modelling layer.** Fragility's headline outcome AUC depends on a trained
   classifier fit to its home cohort; the raw contrast is near chance elsewhere.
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
