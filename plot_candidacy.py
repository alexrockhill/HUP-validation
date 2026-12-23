"""Distribution of the surgical-candidacy (focality) score by outcome, with the
focal / multifocal threshold, for HUP (ds004100). Reads candidacy_ds004100.csv
(produced by run_candidacy_ds004100.py) and writes candidacy_distribution.png.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score

d = pd.read_csv("candidacy_ds004100.csv")
thr = float(d.candidacy.median())              # focal / multifocal split (arm boundary)
auc = roc_auc_score(d.good, d.candidacy)
n_g, n_b = int((d.good == 1).sum()), int((d.good == 0).sum())

GOOD, BAD = "#0173B2", "#DE8F05"               # colorblind-safe blue / orange
lab_g, lab_b = f"Engel I (n={n_g})", f"Engel II+ (n={n_b})"
d["Outcome"] = np.where(d.good == 1, lab_g, lab_b)
pal = {lab_g: GOOD, lab_b: BAD}

sns.set_theme(style="whitegrid", context="notebook")
fig, ax = plt.subplots(figsize=(7.4, 4.5), dpi=150)
ax.axvspan(d.candidacy.min() - 0.3, thr, color="0.94", zorder=0)
sns.histplot(                                  # per-distribution bins: common_bins=False + "auto"
    data=d, x="candidacy", hue="Outcome", hue_order=[lab_g, lab_b], palette=pal,
    stat="density", common_norm=False, common_bins=False, bins="auto",
    element="step", fill=True, alpha=0.30, kde=True, line_kws=dict(lw=2.2), ax=ax,
)
ax.axvline(thr, color="0.2", ls="--", lw=1.6, zorder=5)

ax.set_ylim(0, ax.get_ylim()[1] * 1.16)
ymax = ax.get_ylim()[1]
ax.text(thr - 0.15, ymax * 0.93, "← multifocal arm", ha="right", va="center", color="0.35", fontsize=10)
ax.text(thr + 0.15, ymax * 0.93, "focal arm →", ha="left", va="center", color="0.35", fontsize=10)
ax.text(thr + 0.06, ymax * 0.40, f"focal / multifocal\nthreshold (median {thr:.2f})",
        rotation=90, ha="left", va="center", color="0.35", fontsize=8)

ax.set_xlabel("Surgical-candidacy / focality score  (unilateral, small implant, focal ictal beta)")
ax.margins(x=0.02)
ax.set_ylabel("Density")
ax.set_title(f"HUP (ds004100): candidacy score vs surgical outcome   (AUC = {auc:.2f}, n={len(d)})")
ax.get_legend().set_title(None)
sns.despine(ax=ax)
fig.tight_layout()
fig.savefig("candidacy_distribution.png", bbox_inches="tight")
print(f"wrote candidacy_distribution.png  (thr={thr:.2f}, AUC={auc:.3f}, Engel I={n_g}, Engel II+={n_b})")
