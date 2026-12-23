"""Distribution of the surgical-candidacy (focality) score by outcome, with the
focal / multifocal threshold, for HUP (ds004100). Reads candidacy_ds004100.csv
(produced by run_candidacy_ds004100.py) and writes candidacy_distribution.png.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

d = pd.read_csv("candidacy_ds004100.csv")
s = d.loc[d.good == 1, "candidacy"]           # seizure-free (Engel I)
f = d.loc[d.good == 0, "candidacy"]           # not seizure-free
thr = float(d.candidacy.median())             # focal / multifocal split (arm boundary)
auc = roc_auc_score(d.good, d.candidacy)

GOOD, BAD = "#1b9e77", "#d95f02"              # colorblind-safe (Dark2)
bins = np.histogram_bin_edges(d.candidacy, bins=11)

fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
ax.axvspan(bins[0], thr, color="0.95", zorder=0)
hk = dict(bins=bins, histtype="stepfilled", density=True, alpha=0.4, lw=2.0)
ax.hist(s, color=GOOD, edgecolor=GOOD, label=f"Engel I (n={len(s)})", **hk)
ax.hist(f, color=BAD, edgecolor=BAD, label=f"Engel II+ (n={len(f)})", **hk)
ax.axvline(thr, color="0.2", ls="--", lw=1.6)

ax.set_ylim(0, ax.get_ylim()[1] * 1.14)
ymax = ax.get_ylim()[1]
ax.text(thr - 0.15, ymax * 0.90, "← multifocal arm", ha="right", va="center", color="0.3", fontsize=10)
ax.text(thr + 0.15, ymax * 0.90, "focal arm →", ha="left", va="center", color="0.3", fontsize=10)
ax.text(thr + 0.05, ymax * 0.44, f"focal / multifocal\nthreshold (median {thr:.2f})",
        rotation=90, ha="left", va="center", color="0.3", fontsize=8)

ax.set_xlabel("Surgical-candidacy / focality score  (unilateral + small implant + focal ictal beta)")
ax.set_ylabel("Density")
ax.set_title(f"HUP (ds004100): candidacy score vs surgical outcome   (AUC = {auc:.2f}, n={len(d)})")
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("candidacy_distribution.png", bbox_inches="tight")
print(f"wrote candidacy_distribution.png  (thr={thr:.2f}, AUC={auc:.3f}, "
      f"good={len(s)}, bad={len(f)})")
