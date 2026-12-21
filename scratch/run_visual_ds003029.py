"""Abdallah visual feature (gamma x preictal spike co-occurrence) extended to the
Li neural-fragility dataset (ds003029). ds003029 provides no per-channel resected
list, so the clinical SOZ (sourcedata/clinical_data_summary.xlsx) is used as the
target zone -- the paper also benchmarks the feature against the SOZ. Public data.
"""
import os, sys, glob, re, gc, warnings, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
import mne
from sklearn.metrics import roc_auc_score
from visual_features import zones, overlap_ratio, bipolar
from run_fragility_ds003029 import clinical, norm_sid, parse_contacts, ROOT as FROOT
from run_sync_ds003029 import onset_of

ROOT = sys.argv[1] if len(sys.argv) > 1 else FROOT
MAXRUNS = 2


def patient_feature(vhdrs):
    gz, pz, pairs_all = set(), set(), []
    for vhdr in vhdrs[:MAXRUNS]:
        ev = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_events.tsv"), sep="\t")
        ch = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_channels.tsv"), sep="\t")
        on = onset_of(ev)
        if on is None or on < 12:
            continue
        raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose=False)
        fs = raw.info["sfreq"]
        names = [n.lower() for n in raw.ch_names]
        good = np.array([str(ch.loc[ch.name.str.lower() == nm, "status"].iloc[0]) != "bad"
                         if (ch.name.str.lower() == nm).any() else True for nm in names])
        keep = np.where(good)[0]
        b = min(int((on + 5) * fs), raw.n_times)
        X = raw.get_data(picks=keep, start=0, stop=b) * 1e6
        del raw
        kn = [names[i] for i in keep]
        Xb, bn, pairs = bipolar(X, kn)
        g, p = zones(Xb, fs, bn, on)
        gz |= g; pz |= p
        pairs_all.extend(pairs)
        del X, Xb; gc.collect()
    return gz & pz, len(gz), len(pz), pairs_all


def main():
    cl = clinical(ROOT)
    subs = sorted({re.search(r"sub-([a-z0-9]+)_", p).group(1) for p in
                   glob.glob(f"{ROOT}/sub-*/ses-presurgery/ieeg/*task-ictal*_ieeg.vhdr")})
    rows = []
    for sid in subs:
        k = norm_sid(sid)
        if k not in cl.index:
            continue
        soz = parse_contacts(cl.loc[k, "soz_contacts"])
        if not soz:
            continue
        vhdrs = sorted(glob.glob(
            f"{ROOT}/sub-{sid}/ses-presurgery/ieeg/sub-{sid}_*task-ictal*_ieeg.vhdr"),
            key=lambda f: int(re.search(r"run-(\d+)", f).group(1)) if re.search(r"run-(\d+)", f) else 0)
        feat, ng, npz, pairs = patient_feature(vhdrs)
        soz_bip = {a for (a, bb) in pairs if a in soz and bb in soz}
        out = str(cl.loc[k, "outcome"]).strip().upper()
        rows.append(dict(sid=sid, outcome=out, n_gamma=ng, n_preict=npz,
                         n_feat=len(feat), n_soz=len(soz_bip),
                         overlap=round(overlap_ratio(feat, soz_bip), 4)))
    R = pd.DataFrame(rows)
    R.to_csv("visual_ds003029.csv", index=False)
    print(R.to_string(index=False))
    y = (R.outcome == "S").astype(int)
    if y.nunique() > 1:
        print(f"\nAbdallah feature (overlap with SOZ) outcome AUC on ds003029: "
              f"{roc_auc_score(y, R.overlap):.3f}  n={len(R)} S={int(y.sum())} F={int((y==0).sum())}")


if __name__ == "__main__":
    main()
