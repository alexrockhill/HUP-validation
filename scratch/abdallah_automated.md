# SCRATCH: automated Abdallah-feature exploration (not part of the paper)

**This is scratch, not a result.** It is deliberately not linked from `PAPER.md`
or the main `README.md`.

Abdallah et al. (*Ann. Neurol.* 2025) predict surgical outcome from the spatial
co-occurrence of **gamma spikes** and **preictal spikes**, scored by the Jaccard
overlap of that channel set with the resected zone (reported AUC 0.82 on the MNI
derivation cohort, **0.78 on HUP**, 0.76 on CHUNA).

In that paper the gamma spikes and preictal spikes were marked **by an
epileptologist, by eye** ("no automatic detector was used"). The code here
(`visual_features.py`) substitutes an automatic spike detector. **An automatic
detector is not the same instrument as expert visual marking**, so these numbers
do not test the paper's method and must not be read as a replication of it. I am
not an epileptologist; this is only a rough automated analogue.

Automated results (for the record only):

| Cohort | target zone | n | AUC | paper |
|---|---|---|---|---|
| HUP (ds004100) | resected | 54 | 0.60 | 0.78 |
| Li (ds003029) | clinical SOZ | 34 | 0.68 | n/a |

The direction matches (successful patients have higher feature-vs-target
overlap), but the magnitude is well below the paper's expert-marked 0.78. The gap
is dominated by automatic-vs-expert detection; nothing here should be cited as
evidence for or against the Abdallah feature.

Scripts (run from this `scratch/` directory):

```
DS004100_ROOT=/path/to/ds004100 python run_visual_ds004100.py
DS003029_ROOT=/path/to/ds003029 python run_visual_ds003029.py
```
