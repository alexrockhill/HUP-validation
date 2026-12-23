"""Fragility -> P(success) random forest on Li (ds003029), MORF feature map.

The ds003029 analogue of run_fragility_morf_ds004100.py: BrainVision SEEG, SOZ
and outcome from sourcedata/clinical_data_summary.xlsx (reusing the helpers in
run_fragility_ds003029.py), peri-onset fragility heatmap -> 20 x T quantile image
-> random forest P(success).
"""
import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import mne
from neural_fragility import fragility_matrix, prep
from fragility_morf import morf_features, morf_cv_auc, T_POINTS
from run_fragility_ds003029 import parse_contacts, norm_sid, clinical

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DS003029_ROOT", "ds003029")
PRE, POST, MAXRUNS = 10.0, 10.0, 1


def clip_image(vhdr, soz, bad):
    ev = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_events.tsv"), sep="\t")
    tt = ev.trial_type.astype(str)
    on_re = r"onset|sz event|sz start|seizure (onset|start)|eeg.*start|ictal"
    off_re = r"offset|sz end|seizure end|eeg.*end|termination|stop"
    on = ev.loc[tt.str.contains(on_re, case=False, regex=True, na=False) &
                ~tt.str.contains(off_re, case=False, regex=True, na=False), "onset"]
    if not len(on):
        return None
    on = float(on.iloc[0])
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
    ch = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_channels.tsv"), sep="\t")
    fs = raw.info["sfreq"]
    names = [n.lower() for n in raw.ch_names]
    goodmask = np.array([
        (nm not in bad) and
        (str(ch.loc[ch.name.str.lower() == nm, "status"].iloc[0]) != "bad"
         if (ch.name.str.lower() == nm).any() else True) for nm in names])
    a, b = int((on - PRE) * fs), min(int((on + POST) * fs), raw.n_times)
    keep = np.where(goodmask)[0]
    if a < 0 or b - a < fs * 5 or len(keep) < 5:
        return None
    X = raw.get_data(picks=keep, start=a, stop=b)
    Xk, fsd = prep(X, fs)
    F = fragility_matrix(Xk, fsd)
    kn = [names[i] for i in keep]
    mask = np.array([n in soz for n in kn])
    if mask.sum() == 0 or (~mask).sum() == 0:
        return None
    return morf_features(F, mask)


def main():
    cl = clinical(ROOT)
    subs = sorted({__import__("re").search(r"sub-([a-z0-9]+)_", p).group(1) for p in
                   glob.glob(f"{ROOT}/sub-*/ses-presurgery/ieeg/*task-ictal*_ieeg.vhdr")})
    X, y, sids = [], [], []
    for sid in subs:
        if norm_sid(sid) not in cl.index:
            continue
        soz = parse_contacts(cl.loc[norm_sid(sid), "soz_contacts"])
        bad = parse_contacts(cl.loc[norm_sid(sid), "bad_contacts"])
        out = str(cl.loc[norm_sid(sid), "outcome"]).strip().upper()
        if not soz or out not in ("S", "F"):
            continue
        vhdrs = sorted(glob.glob(
            f"{ROOT}/sub-{sid}/ses-presurgery/ieeg/sub-{sid}_*task-ictal*_ieeg.vhdr"))
        img = None
        for vhdr in vhdrs[:MAXRUNS]:
            try:
                img = clip_image(vhdr, soz, bad)
            except Exception:
                img = None
            if img is not None:
                break
        if img is None:
            continue
        X.append(img); y.append(int(out == "S")); sids.append(sid)
    X = np.array(X); y = np.array(y)
    np.savez("fragility_morf_ds003029.npz", X=X, y=y, sids=np.array(sids), T=T_POINTS)
    print(f"n = {len(y)} patients ({int(y.sum())} success / {int((y == 0).sum())} failure); "
          f"features = {X.shape[1]}")
    auc, _ = morf_cv_auc(X, y)
    print(f"Random forest P(success) stratified-CV AUC = {auc:.3f}")


if __name__ == "__main__":
    main()
