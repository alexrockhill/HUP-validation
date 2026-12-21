"""Abdallah-feature (gamma x preictal spike co-occurrence, overlap with resected
zone) on the public HUP cohort (ds004100). Target: paper reports AUC 0.78 here.
Automated spike detection stands in for the paper's expert visual marking.
"""
import os, sys, glob, re, gc, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import mne
from sklearn.metrics import roc_auc_score
from visual_features import zones, overlap_ratio, bipolar

ROOT = sys.argv[1] if len(sys.argv) > 1 else \
    os.environ.get("DS004100_ROOT", "ds004100")
MAXRUNS = 2


def resected(ch):
    sd = ch.status_description.astype(str).str.lower()
    return set(ch.name[sd.str.contains("resect", na=False)].str.lower())


def patient_feature(edfs):
    feat, res = set(), set()
    gz, pz = set(), set()
    for edf in edfs[:MAXRUNS]:
        base = edf.replace("_ieeg.edf", "")
        ev = pd.read_csv(base + "_events.tsv", sep="\t")
        ch = pd.read_csv(base + "_channels.tsv", sep="\t")
        on = ev.loc[ev.trial_type.str.contains("onset", case=False, na=False), "onset"]
        if not len(on):
            continue
        on = float(on.iloc[0])
        raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
        fs = raw.info["sfreq"]
        names = [n.lower() for n in raw.ch_names]
        good = np.array([str(ch.loc[ch.name.str.lower() == nm, "status"].iloc[0]) != "bad"
                         if (ch.name.str.lower() == nm).any() else True for nm in names])
        keep = np.where(good)[0]
        b = min(int((on + 5) * fs), raw.n_times)
        X = raw.get_data(picks=keep, start=0, stop=b) * 1e6
        del raw
        kn = [names[i] for i in keep]
        Xb, bn, pairs = bipolar(X, kn)   # neighboring-contact bipolar montage
        g, p = zones(Xb, fs, bn, on)
        gz |= g; pz |= p
        rset = resected(ch)
        res |= {a for (a, bb) in pairs if a in rset and bb in rset}
        del X, Xb; gc.collect()
    feat = gz & pz                       # spatial co-occurrence
    return feat, res, len(gz), len(pz)


def main():
    part = pd.read_csv(f"{ROOT}/participants.tsv", sep="\t")
    ec = "engel" if "engel" in part.columns else [c for c in part.columns if "engel" in c.lower()][0]
    part["pid"] = part.participant_id.str.replace("sub-", "")
    part = part.set_index("pid")
    subs = sorted({re.search(r"(sub-HUP\d+)", p).group(1)
                   for p in glob.glob(f"{ROOT}/sub-HUP*/ses-*/ieeg/*task-ictal*_ieeg.edf")})
    rows = []
    for sub in subs:
        pid = sub.replace("sub-", "")
        if pid not in part.index:
            continue
        m = re.search(r"\d+", str(part.loc[pid, ec]))
        if not m:
            continue
        edfs = sorted(glob.glob(f"{ROOT}/{sub}/ses-*/ieeg/{sub}_*task-ictal*_ieeg.edf"))
        feat, res, ng, npz = patient_feature(edfs)
        if not res:
            continue
        rows.append(dict(pid=pid, engel=int(m.group()), success=int(int(m.group()) == 1),
                         n_gamma=ng, n_preict=npz, n_feat=len(feat), n_resect=len(res),
                         overlap=round(overlap_ratio(feat, res), 4)))
    R = pd.DataFrame(rows)
    R.to_csv("visual_ds004100.csv", index=False)
    print(R.to_string(index=False))
    y = R.success
    if y.nunique() > 1:
        print(f"\nAbdallah feature (overlap ratio) outcome AUC on HUP: "
              f"{roc_auc_score(y, R.overlap):.3f}  n={len(R)} S={int(y.sum())} F={int((y==0).sum())}"
              f"   [paper reports 0.78]")


if __name__ == "__main__":
    main()
