# Patient selection is critical in virtual-resection planning

**Draft: reproducibility study. All numbers below are produced by the scripts in
this repository from publicly available data (OpenNeuro
[ds004100](https://openneuro.org/datasets/ds004100) "HUP" and
[ds003029](https://openneuro.org/datasets/ds003029) "Li"). No non-public data are
used.**

## Summary

Two intracranial-EEG (iEEG) biomarkers that can be reimplemented faithfully from
the signal (without any expert annotation step) have been published as strong
predictors of epilepsy-surgery outcome:

| Model | Reference | Published headline |
|---|---|---|
| Broadband **synchronizability** drop | Kini, Bernabei et al., *Brain* 2019 | outcome AUC 0.89 |
| **Neural fragility** | Li et al., *Nat. Neurosci.* 2021 | outcome AUC 0.89 (median, Random Forest) |

We re-derive each one with a transparent implementation and ask: (1) does the
effect reproduce on the authors' *own* cohort, and (2) does it transfer to an
*independent* public cohort, including the other's dataset? The measures still
*localize* the epileptogenic zone across cohorts; what fails to transfer is
*outcome separation*, and it fails because it depends on which patients the cohort
contains (patient selection), not on the measure alone. A third automated
biomarker, the Grinenko et al. (*Brain* 2018) fingerprint, is reimplemented in
Scratch (no public code or predictions, so not value-matched).

## The cross-cohort matrix

Outcome AUCs on public data (good outcome = seizure-free, Engel I vs II-IV), for
the full HUP release and the Li cohort. The published home-cohort numbers
(synchronizability 0.89, reproduced at 0.825 on the authors' own recovered
series, §1; fragility 0.89 from a Random Forest, §2) are reported in §1-2.

| Measure \ cohort | HUP (ds004100) | Li (ds003029) |
|---|---|---|
| Synchronizability (pre-to-ictal drop) | 0.57 | 0.66 |
| Neural fragility (MORF random forest) | 0.48 | **0.74** |

Each measure appears on one cohort it was developed near (HUP for
synchronizability, **Li for fragility**) and on the other. The pattern is the
thesis: **the published home-cohort results reproduce on the home cohort but do
not transfer to an independent one.** Fragility's random forest reaches **0.74 on
its home Li cohort** (near the published 0.89) yet is at chance on HUP (**0.48**
within-cohort, 0.49 trained on Li), so the model is faithful but its outcome
signal is cohort-bound. Synchronizability reproduces only on the authors' own
recovered values (0.825, §1); recomputed on the public ds004100 release it is
0.57, and on Li 0.66. (Putting synchronizability through the same random forest
as fragility adds nothing, since it is a single whole-network scalar per time
point; see Scratch.) Outcome separation is a property of the home cohort (its
patients, onset markers, and outcome labels), not a transportable property of the
measure.

Localization is a separate story and holds up. Fragility localizes the clinical
zone modestly and tracks the seizure-onset zone (SOZ) somewhat better than the
resected tissue (the treated zone, TZ):

| Localization target | HUP ECoG resection (n=20) | HUP full (n=55) | Li ds003029 (n=30) |
|---|---|---|---|
| SOZ (clinical onset) | 0.63 | 0.69 | 0.62 |
| TZ (resected) | 0.57 | 0.64 | n/a |

TZ is HUP-only (ds003029 annotates the SOZ but not a resection). These sit in
line with the authors' *own* simple SOZ-vs-SOZC localization (0.56, from their
released per-subject fragility, not 0.89). The measure is implemented faithfully
(validated below); what fails to transfer off the ECoG resection cohort is
*outcome* prediction.

## 1. Synchronizability (Kini / Bernabei 2019)

The measure is the broadband network-synchronizability of the paper (one
synchrony score per window), and the feature is its drop from before to after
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
  gives **0.66**, above chance but below the home-cohort value.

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
  near-perfectly (ratio ≈ 1.0 over 4 seizures); ours gives **AUC 0.90**.
- **Validated cohort-wide.** The authors' own fragility, as a simple SOZ-vs-SOZC
  localizer, is only **0.56** across their 89 subjects (not 0.89); ours gives
  **0.62** on ds003029, bracketing it. Both show the biomarker is a modest
  localizer; the 0.89 is the Random Forest over the heatmap.
- **Outcome, the authors' model.** The published 0.89 is not the raw biomarker
  (a simple SOZ-minus-rest contrast is near chance: 0.54 on Li, 0.37 on HUP); it
  is a random forest over the fragility heatmap. We reproduce that modelling layer
  with the authors' own feature map (arXiv:1909.11799, MORF): each patient is a
  20 x T image of fragility quantiles (ten quantiles inside the clinical SOZ, ten
  outside, per time point around onset, so patients with 30-150 contacts are
  comparable), classified by a 500-tree random forest. On its **home Li cohort**
  this reaches **AUC 0.74** (stratified tenfold CV, near the published 0.89),
  confirming the model is faithful. But on the independent **HUP** cohort it is at
  chance: **0.48** within-cohort CV, **0.49** trained on Li and tested on HUP
  (and 0.55 the other way). The faithful model reproduces the home result and
  still does not transfer: outcome prediction depends on which patients are in the
  cohort, not on the biomarker or the model.

Scripts: `neural_fragility.py`, `run_fragility_ds003029.py`,
`run_fragility_ds004100.py`, `fragility_morf.py`,
`run_fragility_morf_ds004100.py`, `run_fragility_morf_ds003029.py`.

## Interpretation

Across both biomarkers the same shape appears: **localization that can hold
up (even transfer), but outcome separation that is strong only on the cohort
where the method was developed, and weak-to-moderate everywhere else.**
The lesson is not that more data should have been shared (the authors released
their cohorts); it is that each model is only valid inside the patient population
it was built on, and those populations are two different kinds of patient.

Fragility's 0.89 comes from the Li 2021 cohort, two-thirds Cleveland Clinic and
skewed toward complex, multifocal, SEEG-evaluated cases, so its outcome signal is
carried by the harder multifocal evaluations. Synchronizability's 0.89 comes from
the Kini 2019 series, mostly ECoG resections of focal, often lesional cases, so
its outcome signal is probably carried by the simpler focal resection candidates.
Read this way the failure is not the algorithms but applying one algorithm to
every patient: they are complementary tools for different cases, and the task is
to **match the right algorithm to the right case** (fragility for complex
multifocal SEEG evaluations, synchronizability for focal resection candidates),
then validate that match prospectively within each case type. §3 takes a first
step, scoring surgical candidacy from pre-treatment features alone so patients can
be routed into the two arms before an outcome model is applied.

The contributing factors behind the non-transfer:

1. **Selection criteria are part of the model.** Each method was trained on
   patients chosen by one center's surgical-selection criteria and treated with
   that center's approach to planning the resection or ablation. Who is offered
   surgery, and how the treatment zone is drawn, shape the outcome labels, so
   those criteria must be examined, documented, and enforced as inclusion
   criteria, restricting a model to patients who match the population it was
   validated on.
2. **Cohort composition.** The public cohorts are larger, more SEEG, and include
   more ablations than the original mostly-ECoG resection series.
3. **Modelling layer.** Fragility's headline 0.89 is a random forest over the
   heatmap, not the biomarker alone (the raw contrast is near chance). That
   faithful model (§2) reaches 0.74 on its home Li cohort but is at chance on HUP
   (0.48), so even the right model does not transfer.
4. **Annotation and preprocessing choices** (onset marker, montage, contact
   selection, expert vs automatic marking) each move individual patients by more
   than the effect size.

None of this shows the biomarkers are meaningless; each carries real
localizing information on its home cohort. It shows that the **published outcome
performance is not a transportable property of the measure; it is a property of
the selected cohort.** For virtual-resection planning, the critical step is to
characterize and enforce the selection criteria under which a model was
validated, rather than report it as a validated surgical predictor for every
patient.

## 3. Who is a good surgical candidate (and which arm are they in)?

If each outcome model is valid only inside a particular patient population, the
first practical step is to score, from the implant and the ictal recording alone,
how good a candidate each patient is, and therefore which arm (focal or
multifocal) they belong to, before any algorithm-specific feature or treated zone
is used, a prognosis-without-treatment score read as **P(good surgical
candidate)**. `run_candidacy_ds004100.py` uses three pre-treatment features:
implant laterality (bilateral implants sample two hemispheres), implant size
(number of good contacts), and ictal beta involvement (the fraction of contacts
whose 13-30 Hz power changes more than two-fold from 60 s before onset to 20 s
after).

| Feature (oriented so larger = better candidate) | AUC vs good outcome |
|---|---|
| implant size (smaller) | 0.64 |
| ictal beta focality (fewer contacts involved) | 0.58 |
| implant laterality (unilateral) | 0.56 |
| focality score (the three combined, a-priori) | **0.65** |
| *reference:* lesional on MRI | 0.64 |

The score separates outcome about as well as the lesional/non-lesional call and
no better; a logistic model that fits weights does not cross-validate above
chance (leave-one-out AUC 0.52), the features being collinear focality proxies
with only 56 patients. Pre-treatment focality is a weak outcome predictor, as
expected from §1-4. What it does cleanly is sort patients into the two arms:

| Arm (candidacy tertile) | n | median contacts | beta involvement | unilateral | surgical success |
|---|---|---|---|---|---|
| multifocal | 19 | 148 | 64% | 0.37 | 53% |
| mid | 18 | 110 | 52% | 0.64 | 61% |
| focal | 19 | 87 | 16% | 0.88 | **79%** |

The focal arm (small, unilateral, focal ictal beta) is the mostly-ECoG resection
population synchronizability was built for; the multifocal arm (large, bilateral,
widespread) is the complex SEEG population fragility was built for. Routing each
arm to the algorithm validated on it, and testing whether within-arm outcome
prediction improves, is the natural next step: match the algorithm to the case
rather than applying one to all.

## Reproducing

```
pip install numpy scipy pandas mne scikit-learn scikit-image openpyxl
# point each script at a local copy of the public dataset:
DS004100_ROOT=/path/to/ds004100 python run_fragility_ds004100.py
DS003029_ROOT=/path/to/ds003029 python run_fragility_ds003029.py
DS003029_ROOT=/path/to/ds003029 python run_sync_ds003029.py
python hup_synchronizability_auc.py --data-root /path/to/ds004100
python run_fragility_morf_ds004100.py /path/to/ds004100   # fragility random forest
python run_fragility_morf_ds003029.py /path/to/ds003029
python run_sync_morf_ds004100.py /path/to/ds004100        # synchronizability RF
python run_sync_morf_ds003029.py /path/to/ds003029
python score_morf.py                                      # within + cross-cohort, both
python run_fingerprint_ds003029.py /path/to/ds003029   # fingerprint descriptors
python run_fingerprint_ds004100.py /path/to/ds004100
python score_fingerprint.py                            # within/cross-cohort SVM
DS004100_ROOT=/path/to/ds004100 python run_candidacy_ds004100.py  # P(good candidate)
```

No patient data are included in this repository; only derived per-patient
summary values (`*.csv`).

## Scratch

Exploratory analyses kept out of the main argument.

### Epileptogenic-zone fingerprint (Grinenko 2018)

Kept out of the main argument because, unlike the two biomarkers above, the
fingerprint has no public code or released predictions (different group; the SVM
and descriptor parameters are in the non-public supplement), so it is
reimplemented from the main text rather than matched at the value level.

The Grinenko "fingerprint" is a per-contact time-frequency pattern (pre-ictal
spikes, narrow-band fast activity, and simultaneous low-frequency suppression)
classified by a trained SVM, fully automated (only the onset marker is needed).
`fingerprint.py` reimplements the pipeline: baseline-normalized Morlet TF
(1-200 Hz), the three features via the paper's image-processing steps (Frangi
ridges for fast activity, guided filtering for suppression, per-time local maxima
for spikes), nine descriptors per contact, and a leave-one-subject-out RBF SVM
with the clinical SOZ as the positive label.

| Fingerprint SVM | Li (ds003029) | HUP (ds004100) |
|---|---|---|
| SOZ localization (within-cohort, leave-one-subject-out) | 0.70 | 0.67 |
| SOZ localization (trained on the *other* cohort) | 0.65 | 0.70 |
| Outcome (seizure-free vs not) | 0.33 | 0.44 |

The trained SVM localizes the SOZ best of the three (0.70) and its localization
transfers across cohorts almost intact (0.65-0.70 trained on the other dataset),
yet its outcome AUC is at chance everywhere (0.33-0.44). The raw features localize
only modestly on the authors' own data (fast activity / high-gamma 0.55): the
localization is the classifier's, and even a transportable localizer predicts no
outcome, the same lesson as the matrix above. Scripts: `fingerprint.py`,
`run_fingerprint_ds003029.py`, `run_fingerprint_ds004100.py`,
`score_fingerprint.py`.

### Synchronizability trajectory random forest

An apples-to-apples check against fragility's MORF random forest (§2). Fragility's
0.89 lives in a forest over a per-contact heatmap, so one might ask whether
synchronizability would gain from the same treatment. It does not: its natural
analogue is the whole-network synchronizability *trajectory* around onset (one
value per time window, since there is nothing per-contact to take quantiles of),
and the same 500-tree forest over that length-T vector gives **0.41 on HUP** and
**0.45 on Li** (stratified CV), at or below its single pre-to-ictal drop
statistic (0.57 / 0.66, main matrix), with cross-cohort transfer 0.30-0.45. The
forest has no multivariate structure to exploit; synchronizability's signal is
the single drop. Scripts: `sync_morf.py`, `run_sync_morf_ds004100.py`,
`run_sync_morf_ds003029.py`, `score_morf.py`.
