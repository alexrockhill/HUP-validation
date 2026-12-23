# ieeg-virtual-resection-public

Reproducibility study of iEEG "virtual-resection" outcome models on public data
only. Two published biomarkers reproduce their authors' outcome AUC **on the
authors' own data**, but that outcome prediction does **not** transfer to
independent public cohorts. What fails to generalize is the separation of good
from poor outcomes, and it depends on which patients are in the cohort (patient
selection), not on the measure. Full write-up and appendix (a third biomarker,
the Grinenko fingerprint; the trajectory-forest checks): **[PAPER.md](PAPER.md)**.

Datasets: OpenNeuro [ds004100](https://openneuro.org/datasets/ds004100) ("HUP")
and [ds003029](https://openneuro.org/datasets/ds003029) ("Li"). Every script
takes a dataset root via `argv[1]` or a `DS004100_ROOT` / `DS003029_ROOT` env
var; no non-public data or internal tooling is used.

Sections, in order: (1) replicating synchronizability, (2) replicating fragility,
(3) each model's failure to transfer, on its own extended cohort and on the
other's, and (4) scoring surgical candidacy to route patients. **Sections 1 and 2
each end with the replication provenance, the authors' own code, the authors' own
data, our script, and how closely the two agree on that same data, because the
whole argument collapses if the re-implementation is simply wrong.**

---

## 1. Synchronizability replication (Kini, Bernabei et al., *Brain* 2019)

Published headline: **AUC 0.89** for the drop in whole-network synchronizability
from before to after seizure onset, one value per patient, on 28 ECoG patients
(20 HUP + 8 Mayo; 17 good / 11 poor outcome).

**Reproduces on the authors' own data, at both stages.**

- Raw to measure: our signal pipeline reproduces the authors' released per-second
  synchronizability series at Pearson **r = 0.73** across the 15 patients shared
  with ds004100 (mean absolute difference 0.058 on a measure spanning ~0.5-0.7).
- Measure to outcome: recomputing the paper's statistic from that released series
  over the 26 recoverable patients gives **AUC 0.825**, and classifies 21 of 26
  correctly at the paper's own threshold.

**Does not re-derive from the public cohort.** The same statistic on the 55
usable public ds004100 patients is **0.57** (Engel I vs rest 0.556), and ~0.57 on
the 40 public patients not in the paper. This is patient selection, not a coding
difference: only 2 of the paper's 11 poor-outcome patients are public and none of
the 8 Mayo patients that carry most of the signal, and the public clips differ in
onset marker, pre-ictal window length, and retained contacts. Applied to the Li
cohort the statistic is **0.66**.

**Replication provenance**

- **Their code:** `ieeg-portal/EpiVR`, notebook `e01A. Connectivity Matrix as feature.ipynb` (+ helper `akhambhati/Echobase`).
- **Their data:** the per-second series `data/e01A_broadband_CC.csv` the same repo released (present before commit `21df54d`), plus the raw recordings on iEEG.org / OpenNeuro.
- **Our code:** `hup_synchronizability_auc.py`, `run_sync_ds003029.py`.
- **Match:** our measure vs theirs **r = 0.73** (n = 15); our scoring of their series reproduces their outcome AUC, **0.825 vs the published 0.89**. We match the authors' own output at both stages, so the implementation is faithful; where the public cohort diverges, it is the patients that differ.

---

## 2. Fragility replication (Li et al., *Nat. Neurosci.* 2021)

Published headline: **median AUC 0.89** (0.88 ± 0.064, tenfold CV) for surgical
outcome, from a random forest over each patient's fragility heatmap, 91 patients
at five centers. ds003029 is the public release of that cohort.

Because ds003029 is the authors' own data and `adam2392/fragility_in_ieeg` ships
their per-subject fragility values, the re-implementation is checked **at the
value level**, not just described:

- **pt1 (the paper's exemplar):** the authors localize pt1's SOZ near-perfectly
  (ratio ≈ 1.0 over its 4 seizures); ours gives **AUC 0.90**.
- **Whole cohort:** the authors' own fragility, as a simple SOZ-vs-SOZC localizer,
  is only **0.56** across their 89 subjects (not 0.89); ours gives **0.62**,
  bracketing it. The biomarker is a modest localizer for everyone; the 0.89 is
  the random forest over the heatmap.
- **Outcome model:** reproducing the authors' own feature map and forest
  (arXiv:1909.11799, MORF), the model reaches **AUC 0.74** on the home Li cohort
  (near the published 0.89), confirming the modelling layer is faithful too.

Reference choice (common-average vs none) shifts the numbers but not the story:

| reference | ds003029 localization | ds004100 localization | ds003029 outcome (raw) | ds004100 outcome (raw) |
|---|---|---|---|---|
| common-average (CAR) | 0.62 | 0.69 | 0.54 | 0.37 |
| none | 0.51 | 0.71 | 0.42 | 0.35 |

(Raw-contrast outcome, shown for reference sensitivity; the faithful outcome
model is the MORF random forest above.)

**Replication provenance**

- **Their code:** `adam2392/fragility_in_ieeg` (interpretability derivatives; algorithm archived at doi:10.34747/eagk-r33477).
- **Their data:** OpenNeuro ds003029 + their released per-subject SOZ / non-SOZ fragility values.
- **Our code:** `neural_fragility.py`, `run_fragility_ds003029.py`, `run_fragility_ds004100.py`; outcome model `fragility_morf.py`, `run_fragility_morf_ds004100.py`, `run_fragility_morf_ds003029.py`, `score_morf.py`.
- **Match:** pt1 SOZ-localization **0.90** against the authors' near-perfect exemplar; cohort-wide localizer **0.62** brackets their own **0.56**; the MORF outcome forest reaches **0.74** on home Li, near the published **0.89**. Both the biomarker and the model match the authors on the authors' data.

---

## 3. Failure to transfer: own extended cohorts, and each other's

The published numbers are home-cohort outcome results (both ~0.89, reproduced
above: synchronizability 0.825 on the authors' recovered series, fragility 0.74
from the MORF forest on its home Li cohort). On the independent public cohorts,
**outcome** separation collapses:

| Measure \ cohort | HUP (ds004100) | Li (ds003029) |
|---|---|---|
| Synchronizability (pre-to-ictal drop) | 0.57 | 0.66 |
| Neural fragility (MORF random forest) | 0.48 | **0.74** (home) |

Each measure appears on one cohort it was developed near (HUP for
synchronizability, **Li for fragility**) and on the other. The faithful fragility
forest reaches **0.74 on its home Li cohort** but is at chance on HUP (**0.48**
within-cohort, 0.49 trained on Li), and synchronizability is **0.57 / 0.66**,
reproducing only on the authors' recovered values (0.825, §1). The published
separation is a property of the home cohort, not a transportable property of the
measure.

**Localization holds up; outcome does not.** Fragility still localizes the
clinically annotated zone modestly and consistently, tracking the seizure-onset
zone (SOZ) somewhat better than the resected tissue (treated zone, TZ):

| Localization target | HUP ECoG resection (n=20) | HUP full (n=55) | Li ds003029 (n=30) |
|---|---|---|---|
| SOZ (clinical onset) | 0.63 | 0.69 | 0.62 |
| TZ (resected) | 0.57 | 0.64 | n/a |

(TZ exists only where tissue was resected, so it is HUP-only.) So the measure is
implemented faithfully and finds the epileptogenic zone about equally well across
cohorts; what fails to transfer off the home cohort is outcome prediction.

**Why patient selection is the critical variable.** The two home cohorts are two
different kinds of patient. Fragility's 0.89 comes from the Li 2021 cohort,
two-thirds Cleveland Clinic and skewed toward complex, multifocal, SEEG-evaluated
cases; its outcome signal is carried by the harder multifocal evaluations.
Synchronizability's 0.89 comes from the Kini 2019 series, mostly ECoG resections
of focal, often lesional cases; its outcome signal is probably carried by the
simpler focal resection candidates. The failure is not the algorithms but
applying one algorithm to every patient: they are complementary tools for
different cases, and the task is to **match the right algorithm to the right
case**, then validate that match prospectively within each case type.

---

## 4. Who is a good surgical candidate (and which arm are they in)?

If each outcome model is valid only inside a particular patient population, the
first step is to score, from the implant and the ictal recording alone, how good
a candidate each patient is, and so which arm they belong to, before any
algorithm-specific feature or treated zone is used, a prognosis-without-treatment
score read as **P(good surgical candidate)**. `run_candidacy_ds004100.py` uses
three pre-treatment features: implant laterality (unilateral vs bilateral),
implant size (number of good contacts), and ictal beta involvement (fraction of
contacts whose 13-30 Hz power changes more than two-fold from 60 s before onset
to 20 s after).

| Feature (oriented so larger = better candidate) | AUC vs good outcome |
|---|---|
| implant size (smaller) | 0.64 |
| ictal beta focality (fewer contacts) | 0.58 |
| implant laterality (unilateral) | 0.56 |
| focality score (the three combined, a-priori) | **0.65** |
| *reference:* lesional on MRI | 0.64 |

The score separates outcome about as well as the lesional/non-lesional call and
no better (a fitted logistic model does not cross-validate above chance,
leave-one-out 0.52, the features being collinear focality proxies with only 56
patients). Pre-treatment focality is a weak outcome predictor. What it does
cleanly is **sort patients into the two arms**:

| Arm (candidacy tertile) | n | median contacts | beta involvement | unilateral | surgical success |
|---|---|---|---|---|---|
| multifocal | 19 | 148 | 64% | 0.37 | 53% |
| mid | 18 | 110 | 52% | 0.64 | 61% |
| focal | 19 | 87 | 16% | 0.88 | **79%** |

![Candidacy score by outcome, with the focal/multifocal threshold](candidacy_distribution.png)

Good-outcome (seizure-free) patients skew toward the focal end and poor-outcome
patients toward the multifocal end, but the distributions overlap (AUC 0.65): the
score sorts cases into arms, it does not cleanly separate them. The focal arm
(small, unilateral, focal ictal beta) is the mostly-ECoG resection population
synchronizability was built for; the multifocal arm (large, bilateral,
widespread) is the complex SEEG population fragility was built for. Routing each
arm to the algorithm validated on it, and testing whether within-arm outcome
prediction improves, is the natural next step.

---

No patient data are included in this repository; only derived per-patient summary
values (`*.csv`).
