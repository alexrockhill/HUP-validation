# HUP-validation

One script that reproduces the outcome AUC of seizure-onset desynchronization
on the HUP patients.

The measure is the broadband synchronizability of Kini, Bernabei et al.
(*Brain* 2019): `s = λ2 / λmax` of the Laplacian of the cross-correlation
network between contacts, in 1-s windows. For each seizure clip the script
takes the drop in `s` from the 60 s before the marked onset to the 60 s after
it, keeps the largest drop over a patient's first three seizure clips, and
scores that value against outcome (Engel I–II = success). No treated zone or
seizure onset zone is used.

## Run

```
pip install numpy scipy pandas mne scikit-learn
python hup_synchronizability_auc.py --participants participants.tsv --data-root /path/to/bids
```

- `participants.tsv`: columns `participant_id`, `site`, `engel`; rows without
  an Engel class are skipped.
- Recordings are read from `<data-root>/<participant_id>/**/*_ieeg.edf` with the
  BIDS `channels.tsv` (contacts with `status` = `good`) and `events.tsv`
  (seizure onset) beside each file.

No data are included in this repository.

## Method notes

Preprocessing per window follows the authors' published code
(`ieeg-portal/EpiVR`, `akhambhati/Echobase`): common average reference, AR(1)
prewhitening, 60 Hz notch, 5–115 Hz band, largest absolute normalized
cross-correlation within the lag window. Recordings above 512 Hz are
downsampled to about 512 Hz.

## Expected result

On 11 HUP patients with a recorded outcome (9 Engel I–II,
2 Engel III):

| Windows | AUC |
|---|---|
| every 3 s (default) | 0.944 |
| every second (`--step 1`) | 1.000 |

With only two unsuccessful outcomes, one patient changing rank moves the AUC
by about 0.06, so treat the number as a check that the pipeline runs as
intended rather than as a performance estimate.
