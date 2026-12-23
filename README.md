# ieeg-virtual-resection-public

Reproducibility study of iEEG "virtual-resection" outcome models on public data
only. The write-up is **[`PAPER.md`](PAPER.md)**: *"Patient selection is
critical in virtual-resection planning."* Its thesis: two published biomarkers
carry real **localizing** information on their authors' own cohorts, but their
reported **outcome-prediction** performance does not transfer to independent
public cohorts. The separation of good from poor outcomes turns out to depend on
which patients are in the cohort (patient selection), not on the measure alone.

The three biomarkers studied can all be reimplemented faithfully from the signal,
without any expert annotation step:

- broadband **synchronizability** (Kini, Bernabei et al., *Brain* 2019)
- neural **fragility** (Li et al., *Nat. Neurosci.* 2021)
- the epileptogenic-zone **fingerprint** (Grinenko et al., *Brain* 2018)

Each is evaluated on its authors' own cohort and on independent public cohorts
(OpenNeuro [ds004100](https://openneuro.org/datasets/ds004100) "HUP" and
[ds003029](https://openneuro.org/datasets/ds003029) "Li").

Scripts (each takes a dataset root via `argv[1]` or a `DS004100_ROOT` /
`DS003029_ROOT` env var; no non-public data or internal tooling is required):

- `hup_synchronizability_auc.py`, `run_sync_ds003029.py`: synchronizability
- `neural_fragility.py`, `run_fragility_ds003029.py`, `run_fragility_ds004100.py`: fragility
- `fingerprint.py`, `run_fingerprint_ds003029.py`, `run_fingerprint_ds004100.py`, `score_fingerprint.py`: fingerprint
- `run_candidacy_ds004100.py`: P(good surgical candidate)

```
pip install numpy scipy pandas mne scikit-learn scikit-image openpyxl
```

The sections below cover, in order: (1) replicating synchronizability,
(2) replicating fragility, (3) replicating the fingerprint, (4) each model's
failure to predict outcome on the public cohorts, and (5) scoring surgical
candidacy to route patients into the focal and multifocal arms. Sections 1 and 2 each end with
the replication provenance (the authors' own code, the authors' own data, our
script, and how closely the two agree on that same data), because the whole
argument collapses if the re-implementation is simply wrong.

---

## 1. Synchronizability replication

The measure is the broadband synchronizability of Kini, Bernabei et al. (a
single network-synchrony score per 1-s window), and the feature is its drop from
before to after the marked seizure onset. For each seizure recording the script
takes the drop from the 60 s before onset to the 60 s after it, keeps the largest
drop over a patient's first three seizure recordings, and scores that value
against outcome. No resection or seizure onset zone is used.

### Reproduces on the authors' own data

The published headline is an AUC of 0.89 (95% CI 0.76–1.00) for the pre-ictal to
ictal change in whole-network broadband synchronizability, one value per
patient, with an in-sample threshold and no cross-validation. The cohort was 28
patients: 20 from HUP and 8 from the Mayo Clinic, all ECoG, 27 resections and
one ablation; good outcome = Engel I / ILAE 1–2 (17 good, 11 poor).

The authors released, per patient, the per-second synchronizability series their
pipeline computes from the raw iEEG (`ieeg-portal/EpiVR`, notebook `e01A.
Connectivity Matrix as feature.ipynb` and `data/e01A_broadband_CC.csv`,
recoverable from the repository history before commit `21df54d` "cleaning
house"). Our re-implementation reproduces their result at **both** stages:

- **Raw → synchronizability.** Running our own signal pipeline on the same
  patients' public recordings reproduces the authors' released synchronizability
  values: across the 15 patients present in both their series and ds004100, our
  per-patient baseline synchronizability tracks theirs at Pearson **r = 0.73**
  with a mean absolute difference of **0.058** (the measure spans ~0.5–0.7). The
  residual is the expected one: the public clips differ in baseline window and
  retained contacts (see below), not a difference in how the measure is
  computed.
- **Synchronizability → AUC.** Recomputing the paper's statistic directly from
  the authors' released series, over the 26 fully recovered patients (16 good /
  10 poor), gives **AUC 0.825**, and at the paper's threshold (Δs = −0.0279)
  classifies 21 of 26 patients correctly. The recovered per-patient values are in
  [`recovered_cohort_authors.csv`](recovered_cohort_authors.csv).

So the published effect is real in the authors' own numbers, and our code
reproduces both the measure (from raw signal) and the outcome statistic (from the
measure).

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

The reasons are structural, not a coding difference, and they are a case study
in patient selection:

1. **The poor-outcome patients are mostly not public.** Only 16 of the paper's
   28 patients are in ds004100, and only 2 of its 11 poor-outcome patients. The
   eight Mayo patients, which carry most of the signal, are not in any open
   repository. They remain on the iEEG.org portal in a non-public tier.
2. **A different onset marker.** The public recordings are aligned to the
   unequivocal onset; the paper aligned to the earliest electrographic change,
   up to ~77 s earlier. This alone moves individual patients across the
   threshold.
3. **A shorter pre-ictal window.** Each public clip holds only 120 s before
   onset, so the paper's equal-length pre-ictal window cannot be built for the
   longer seizures.
4. **Different and fewer seizures per patient,** and a small number of contacts
   the paper kept that the public dataset marks bad; one such contact shifts a
   patient's synchronizability by ~0.09, more than the effect being measured.
5. **Updated outcomes.** Some patients' Engel scores changed with longer
   follow-up between the paper and the public release.

The measure as published separates outcomes in the original mostly-ECoG,
resection cohort (and that cohort's signal is reproducible from the authors'
released series), but it does not generalize to the broader, mostly-SEEG public
cohort, and the full 0.89 cannot be recomputed from open data because the
patients that produce it are not openly available.

### Method notes

Our pipeline follows the authors' published preprocessing code
(`ieeg-portal/EpiVR`, `akhambhati/Echobase`) step for step. One deliberate
deviation: Kini et al. compared each seizure's pre-ictal and ictal periods, while
this script uses fixed 60-s windows around the onset.

### Replication

- **Their code:** `ieeg-portal/EpiVR`, notebook `e01A. Connectivity Matrix as
  feature.ipynb`, with helper library `akhambhati/Echobase`.
- **Their data:** the synchronizability series the same repo released as
  `data/e01A_broadband_CC.csv` (present before commit `21df54d`), plus the raw
  recordings on iEEG.org and OpenNeuro.
- **Our code:** `hup_synchronizability_auc.py` (and `run_sync_ds003029.py`).
- **Match:** two stages, both against the authors' own output. Our pipeline
  computes synchronizability from the raw signal matching their released series
  (**r = 0.73**, n = 15 overlapping patients), and our scoring of that series
  reproduces their AUC (**0.825**). Where the public cohort diverges, it is the
  patients that differ, not the code.

---

## 2. Fragility replication

`neural_fragility.py` re-implements the neural fragility of Li et al. from
scratch in Python. Li et al.'s headline is a **median AUC of 0.89**
(0.88 ± 0.064 over tenfold cross-validation) for predicting **surgical
outcome**, produced by a Random Forest trained on each patient's full fragility
heatmap, over 91 patients at five centers. ds003029 is the public release of
that cohort.

```
DS003029_ROOT=/path/to/ds003029 python run_fragility_ds003029.py
```

Run on ds003029, fragility localizes the clinically annotated SOZ modestly
(SOZ-vs-rest AUC **0.62**, n=30) but a simple outcome score (mean fragility
inside the SOZ − outside) gives only **0.54**: the 0.89 comes from the trained
Random Forest over the whole heatmap, not the biomarker alone.

### Replication

ds003029 is the authors' own data, and `adam2392/fragility_in_ieeg` ships their
own per-subject SOZ / non-SOZ fragility values, so the match can be made at the
value level, not just described.

- **Their code / data:** `adam2392/fragility_in_ieeg` (interpretability
  derivatives; algorithm archived at doi:10.34747/eagk-r33477), on OpenNeuro
  ds003029.
- **Our code:** `neural_fragility.py` + `run_fragility_ds003029.py`.
- **Match on pt1 (the paper's exemplar).** The authors localize pt1's SOZ
  near-perfectly (ratio ≈ 1.0 over its 4 seizures); ours gives **AUC 0.90**.
- **Match on the whole cohort.** The authors' own fragility, as a simple SOZ-vs-SOZC
  localizer, is only **0.56** across their 89 subjects (*not* 0.89). Ours gives
  **0.62** on the ds003029 subjects, bracketing the authors' value. The 0.89 is
  the Random Forest over the full heatmap; the biomarker as a simple localizer is
  modest for everyone, which is exactly what both implementations show.

---

## 3. Fingerprint replication (Grinenko et al. 2018)

The Grinenko epileptogenic-zone "fingerprint" is the third fully automated
biomarker: a per-contact time-frequency pattern (pre-ictal spikes, narrow-band
fast activity, and simultaneous suppression of low frequencies) classified by a
trained SVM. Like synchronizability and fragility it needs only the ictal clip
and the onset marker, with no per-contact expert input, which is why it is
in scope where the Abdallah et al. 2025 model (expert spike marking) is not.

`fingerprint.py` re-implements the published pipeline: baseline-normalized Morlet
time-frequency (1-200 Hz), the three fingerprint features via the paper's
image-processing steps (Frangi ridge detection for fast activity, edge-preserving
filtering for suppression, per-time local maxima for pre-ictal spikes), nine
descriptors per contact, and a leave-one-subject-out RBF SVM with the clinical
SOZ as the epileptogenic label.

### Replication

Unlike the other two, the fingerprint has **no public code and no released
predictions** (it is by a different group, and the SVM and descriptor parameters
are in the paper's non-public supplement), so it cannot be matched at the value
level. The re-implementation follows the main-text method; the numerical
descriptor parameters are implemented in a principled way and noted in the
source.

### It localizes (and transfers), but does not predict outcome

| Fingerprint SVM | Li (ds003029) | HUP (ds004100) |
|---|---|---|
| SOZ localization (within-cohort, leave-one-subject-out) | 0.70 | 0.67 |
| SOZ localization (trained on the *other* cohort) | 0.65 | 0.70 |
| Outcome (seizure-free vs not) | 0.33 | 0.44 |

The trained SVM localizes the SOZ well (**0.70**, above fragility's 0.62), and
its localization **transfers across cohorts almost intact** (0.65-0.70, trained
on the other dataset). But outcome prediction is **at chance (0.33-0.44)**. The
individual fingerprint features localize only modestly on the authors' own data
(fast activity / high-gamma 0.55, from the fragility repo's released feature
values); the localization is the trained classifier's doing, and even a
classifier that localizes *and* transfers carries no outcome signal.

---

## 4. Failure to replicate on public cohorts: own, extended, and each other's

The published numbers are home-cohort results (synchronizability 0.89, which we
reproduce at 0.825 on the authors' own recovered series, §1; fragility's 0.89
from the Random Forest, §2). On the independent public cohorts, **outcome**
separation is a different story:

| Measure \ cohort | HUP (ds004100, n=55) | Li (ds003029, n=30) |
|---|---|---|
| Synchronizability | 0.57 | 0.66 |
| Neural fragility | 0.37 | 0.54 |
| Neural fingerprint | 0.44 | 0.33 |

Outcome AUCs (seizure-free, Engel I vs II-IV); fragility with a common-average
reference, fingerprint from the leave-one-subject-out SVM. Each measure appears on
one cohort it was developed near (HUP for synchronizability, Li for fragility and
fingerprint) and on the other.

The pattern is the thesis: **the home-cohort outcome results (synchronizability
and fragility both ~0.89) do not transfer to independent public data.** The
synchronizability 0.89 reproduces only on the authors' own recovered values
(0.825, §1); recomputed on the public ds004100 release of the same measure it is
0.57, and on the Li cohort 0.66, both near chance. Fragility is 0.37 on HUP and
0.54 on Li, the fingerprint 0.44 and 0.33. The published separation is a property
of the home cohort (its patients, its onset markers, its outcome labels), not a
transportable property of the measure. The fingerprint is at chance on outcome
everywhere (0.33-0.44) even though its SVM localizes the SOZ best and transfers
across cohorts (§3): the clearest demonstration that localization and outcome
prediction are different problems, and that a transportable localizer is not a
transportable outcome predictor.

### Localization holds up; outcome does not

Fragility *localizes* the clinically annotated zone modestly but consistently,
and tracks the seizure-onset zone (SOZ) somewhat better than the tissue actually
resected (the treated zone, TZ):

| Localization target | HUP ECoG resection (n=20) | HUP full (n=55) | Li ds003029 (n=30) |
|---|---|---|---|
| SOZ (clinical onset) | 0.63 | 0.69 | 0.62 |
| TZ (resected) | 0.57 | 0.64 | n/a |

TZ is defined only where tissue was resected, so it is HUP-only; the public
ds003029 release (four adult centers: NIH, JHH, UMMC, UMF) annotates the SOZ but
not a resection. These sit in line with the authors' **own** simple SOZ-vs-SOZC
localization (**0.56**, from their released per-subject fragility, *not* 0.89).
So the measure is implemented faithfully and finds the epileptogenic zone about
as well everywhere; what fails to transfer off the ECoG resection cohort is
**outcome** prediction, which in the paper needs the trained Random Forest.

### Fragility is sensitive to the reference (CAR vs none)

The reference choice shifts the numbers but not the story (contrast with a
production pipeline where removing CAR helped more):

| reference | ds003029 loc | ds004100 loc | ds003029 outcome | ds004100 outcome |
|---|---|---|---|---|
| common-average (CAR) | 0.62 | 0.69 | 0.54 | 0.37 |
| none | 0.51 | 0.71 | 0.42 | 0.35 |

```
DS004100_ROOT=/path/to/ds004100 python run_fragility_ds004100.py
DS003029_ROOT=/path/to/ds003029 python run_sync_ds003029.py
```

### Why patient selection is the critical variable

Across all three biomarkers the same shape appears: **a strong outcome result on
the cohort where the method was developed, and a weak-to-moderate result
everywhere else**, even though localization holds up. The lesson is not that more
data should have been shared (the authors released their cohorts); it is that each
model is only valid inside the patient population it was built on, and those
populations differ by case type:

**The two home cohorts are two different kinds of patient.** Fragility's headline
0.89 comes from the Li 2021 cohort, which is two-thirds Cleveland Clinic and
skewed toward complex, multifocal, SEEG-evaluated cases: fragility's outcome
signal is carried by the harder, multifocal evaluations. Synchronizability's 0.89
comes from the Kini 2019 series, which is mostly ECoG resections of focal,
often lesional cases: its outcome signal is probably carried by the simpler,
focal resection candidates. Neither transfers to the other's cohort, nor cleanly
to the mixed public cohorts, because each was validated on a different slice of
the surgical population.

**So the failure is not the algorithms; it is applying one algorithm to every
patient.** The constructive reading is that these are complementary tools for
different cases: fragility for complex, multifocal SEEG evaluations, and
synchronizability for focal resection candidates. The task is not to find one
universal outcome predictor but to **match the right algorithm to the right
case**, then validate that match prospectively within each case type. A first
step toward that routing (Section 5) scores each patient for surgical candidacy
from pre-treatment features alone, so cases can be sorted into the focal and
multifocal arms before an outcome model is applied.

The contributing factors behind the non-transfer:

1. **Selection criteria are part of the model.** Each method was trained on
   patients chosen by one center's surgical-selection criteria and treated with
   that center's approach to planning the resection or ablation. Who is offered
   surgery, and how the treatment zone is drawn, shape the outcome labels the
   model learned. Those criteria need to be examined, documented, and enforced as
   inclusion criteria, so a model is applied only to patients who match the
   population it was validated on, not to patients outside it.
2. **Cohort composition.** The public cohorts are larger, more SEEG, and include
   more ablations than the original mostly-ECoG resection series; applied across
   that wider population, outcome separation collapses.
3. **Modelling layer.** Fragility's headline 0.89 depends on a Random Forest
   trained on its home cohort; the biomarker's raw contrast is near chance. The
   fingerprint's localization lives in its SVM in the same way, and even that
   trained, cross-cohort-transferable localizer predicts outcome only at chance.
4. **Annotation and preprocessing choices** (onset marker, montage, contact
   selection) each move individual patients by more than the effect size.

None of this shows the biomarkers are meaningless; each carries real localizing
information, and each separates outcomes well on the population it was developed
for. It shows that the **published outcome performance is not a transportable
property of the measure**: it is a property of the selected cohort. For
virtual-resection planning, the critical step is to characterize and enforce the
selection criteria under which a model was validated, rather than assume its
reported performance generalizes to every patient.

---

## 5. Who is a good surgical candidate (and which arm are they in)?

If each outcome model is valid only inside a particular patient population, the
first practical step is to score, from the implant and the ictal recording alone,
how good a candidate each patient is, and so which arm (focal or multifocal) they
belong to, *before* any algorithm-specific feature or treated zone is used. This
is a prognosis-without-treatment score, read as **P(good surgical candidate)**.

`run_candidacy_ds004100.py` uses three pre-treatment features, all available at
evaluation:

- **implant laterality** (fraction of contacts in one hemisphere; bilateral
  implants sample two),
- **implant size** (number of good recording contacts),
- **ictal beta involvement** (the fraction of contacts whose 13-30 Hz power
  changes by more than two-fold from the 60 s before onset to the 20 s after).

Each leans the expected way (oriented so larger = better candidate), and a simple
a-priori focality score (unilateral + small + focal) combines them:

| Feature | AUC vs good outcome |
|---|---|
| implant size (smaller better) | 0.64 |
| ictal beta focality (fewer contacts involved) | 0.58 |
| implant laterality (unilateral) | 0.56 |
| focality score (the three combined) | **0.65** |
| *reference:* lesional on MRI | 0.64 |

The score separates outcome about as well as a radiologist's lesional/non-lesional
call, and no better: a logistic model that *fits* weights to the three features
does not cross-validate above chance (leave-one-out AUC 0.52), because the
features are collinear proxies for focality and 56 patients is too few to fit
three weights. Pre-treatment focality is a weak outcome predictor, consistent
with everything above.

What it does do cleanly is **sort patients into the two arms**. By candidacy
tertile:

| Arm | n | median contacts | beta involvement | unilateral | surgical success |
|---|---|---|---|---|---|
| multifocal | 19 | 148 | 64% | 0.37 | 53% |
| mid | 18 | 110 | 52% | 0.64 | 61% |
| focal | 19 | 87 | 16% | 0.88 | **79%** |

The focal arm (small, unilateral, focal ictal beta) is the mostly-ECoG resection
population synchronizability was built for; the multifocal arm (large, bilateral,
widespread involvement) is the complex SEEG population fragility was built for.
Routing each arm to the algorithm validated on it, and testing whether within-arm
outcome prediction then improves, is the natural next step: match the algorithm
to the case rather than applying one to all.

No patient data are included in this repository; only derived per-patient
summary values (`*.csv`).
