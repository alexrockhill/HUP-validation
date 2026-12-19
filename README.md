# HUP-validation

One script that scores seizure-onset desynchronization against surgical outcome
on the published HUP cohort (OpenNeuro
[ds004100](https://openneuro.org/datasets/ds004100), 58 patients).

The measure is the broadband synchronizability of Kini, Bernabei et al.
(*Brain* 2019): `s = λ2 / λmax` of the Laplacian of the cross-correlation
network between contacts, in 1-s windows. For each seizure recording the script
takes the drop in `s` from the 60 s before the marked onset to the 60 s after
it, keeps the largest drop over a patient's first three seizure recordings, and
scores that value against outcome. No resection or seizure onset zone is used.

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

## Result

55 of the 58 patients have a usable seizure recording.

| Outcome split | Successful | AUC, window every 3 s (default) | AUC, every second (`--step 1`) |
|---|---|---|---|
| Engel I–II vs III–IV | 42 of 55 | 0.581 | 0.581 |
| Engel I vs II–IV | 36 of 55 | 0.556 | 0.510 |

By implant, for Engel I–II vs III–IV with the default windows: ECoG 0.639
(20 patients, 2 unsuccessful), SEEG 0.538 (35 patients, 11 unsuccessful).

On this cohort the size of the drop in synchronizability at seizure onset does
not separate surgical outcomes.

## Method notes

Preprocessing per window follows the authors' published code
(`ieeg-portal/EpiVR`, `akhambhati/Echobase`): common average reference, AR(1)
prewhitening, 60 Hz notch, 5–115 Hz band, largest absolute normalized
cross-correlation within the lag window. Recordings above 512 Hz are
downsampled to about 512 Hz. Kini et al. compared the pre-ictal and ictal
periods of each seizure; this script uses fixed 60-s windows around the onset.
