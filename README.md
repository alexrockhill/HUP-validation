# ieeg-virtual-resection-public

Reproducibility study of iEEG "virtual-resection" outcome models on public data
only. **[`PAPER.md`](PAPER.md)** is the write-up ("Crisis in replication of iEEG
virtual-resection outcome models"); it evaluates three published biomarkers —
broadband synchronizability (Kini, Bernabei et al., *Brain* 2019), neural
fragility (Li et al., *Nat. Neurosci.* 2021), and the visual gamma × preictal
spike feature (Abdallah et al., *Ann. Neurol.* 2025) — on their authors' own
cohorts and on independent public cohorts (OpenNeuro
[ds004100](https://openneuro.org/datasets/ds004100) and
[ds003029](https://openneuro.org/datasets/ds003029)).

Scripts (each takes a dataset root via `argv[1]` or a `DS004100_ROOT` /
`DS003029_ROOT` env var; no non-public data or internal tooling is required):

- `hup_synchronizability_auc.py`, `run_sync_ds003029.py` — synchronizability
- `neural_fragility.py`, `run_fragility_ds003029.py`, `run_fragility_ds004100.py` — fragility
- `visual_features.py`, `run_visual_ds004100.py`, `run_visual_ds003029.py` — gamma × preictal spikes

The rest of this README documents the synchronizability analysis in detail.

---

One script scores seizure-onset desynchronization against surgical outcome
on the published HUP cohort (OpenNeuro
[ds004100](https://openneuro.org/datasets/ds004100), 58 patients), plus a record
of how far the headline result of Kini, Bernabei et al. (*Brain* 2019) can and
cannot be reproduced from publicly available data.

The measure is the broadband synchronizability of that paper: `s = λ2 / λmax` of
the Laplacian of the cross-correlation network between contacts, in 1-s windows.
For each seizure recording the script takes the drop in `s` from the 60 s before
the marked onset to the 60 s after it, keeps the largest drop over a patient's
first three seizure recordings, and scores that value against outcome. No
resection or seizure onset zone is used.

## Run

```
pip install numpy scipy pandas mne scikit-learn
python hup_synchronizability_auc.py --data-root /path/to/ds004100
```

The script needs the dataset's `participants.tsv` and, for each patient, the
`task-ictal` recordings (`run-01` to `run-03`) with their `channels.tsv` and
`events.tsv`. Contacts marked `good` are used, the onset is the `sz onset`
event, and outcome is the `engel` column.

No data are included in this repository.

## Result on the public cohort

55 of the 58 patients have a usable seizure recording.

| Outcome split | Successful | AUC, window every 3 s (default) | AUC, every second (`--step 1`) |
|---|---|---|---|
| Engel I–II vs III–IV | 42 of 55 | 0.581 | 0.581 |
| Engel I vs II–IV | 36 of 55 | 0.556 | 0.510 |

By implant, for Engel I–II vs III–IV with the default windows: ECoG 0.639
(20 patients, 2 unsuccessful), SEEG 0.538 (35 patients, 11 unsuccessful).

On this cohort the size of the drop in synchronizability at seizure onset does
not separate surgical outcomes.

## Replication status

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
are classified correctly. The combined AUC sits just below each site's because
of a between-site offset in the measure. The recovered per-patient values are in
[`recovered_cohort_authors.csv`](recovered_cohort_authors.csv) (`ds` is the
pre-to-ictal change; good outcome is `good`). The effect is driven mainly by the
Mayo patients, whose single good-outcome case separates perfectly from seven
poor-outcome cases; within HUP the separation is weaker (0.844).

**It cannot be re-derived from the public data,** for reasons that are
structural, not a coding difference:

1. **The poor-outcome patients are mostly not public.** Only 16 of the paper's
   28 patients are in ds004100, and only 2 of its 11 poor-outcome patients. The
   eight Mayo patients — which carry most of the signal — are not in any open
   repository (not OpenNeuro, not DANDI). They remain on the iEEG.org portal in
   a non-public tier; the portal's self-service registration is currently
   non-functional, so new access cannot be obtained there, and the raw Mayo
   recordings would have to come from the contributing lab on request.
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

The newer public patients (ds004100 is mostly SEEG, many ablations) do not show
the effect: on the 40 public patients that are not in the paper, the paper's own
statistic is at chance (≈0.57 overall, ≈0.49 for SEEG). So the measure as
published separates outcomes in the original mostly-ECoG, resection cohort — and
that cohort's signal is reproducible from the authors' released series — but it
does not generalize to the broader, mostly-SEEG public cohort, and the full 0.89
cannot be recomputed from open data because the patients that produce it are not
openly available.

## Method notes

Preprocessing per window follows the authors' published code
(`ieeg-portal/EpiVR`, `akhambhati/Echobase`): common average reference, AR(1)
prewhitening, 60 Hz notch, 5–115 Hz band, largest absolute normalized
cross-correlation within the lag window. Recordings above 512 Hz are
downsampled to about 512 Hz. Kini et al. compared the pre-ictal and ictal
periods of each seizure; this script uses fixed 60-s windows around the onset.
