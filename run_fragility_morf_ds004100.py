"""Fragility -> P(success) random forest on HUP (ds004100), MORF feature map.

Builds, per patient, the peri-onset fragility heatmap (channels x time) over a
window centred on seizure onset, keeps the clinical SOZ membership, reduces it to
the 20 x T quantile image of fragility_morf.morf_features, and scores a random
forest P(success) by stratified CV. Contrast with run_fragility_ds004100.py,
which collapses the same heatmap to one per-channel value for localization.
"""
import os, sys, glob, re, gc, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import mne
from neural_fragility import fragility_matrix, prep
from fragility_morf import morf_features, morf_cv_auc, T_POINTS

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DS004100_ROOT", "ds004100")
PRE, POST, MAXRUNS = 10.0, 10.0, 1       # seconds before / after onset


def zones(ch):
    sd = ch.status_description.astype(str).str.lower()
    return set(ch.name[sd.str.contains("soz", na=False)].str.lower())


def clip_heatmap(edf):
    """Return (names, F heatmap channels x windows, soz set) for the peri-onset
    window, or None."""
    base = edf.replace("_ieeg.edf", "")
    ev = pd.read_csv(base + "_events.tsv", sep="\t")
    ch = pd.read_csv(base + "_channels.tsv", sep="\t")
    on = ev.loc[ev.trial_type.str.contains("onset", case=False, na=False), "onset"]
    if not len(on):
        return None
    on = float(on.iloc[0])
    raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
    fs = raw.info["sfreq"]
    names = [n.lower() for n in raw.ch_names]
    good = np.array([str(ch.loc[ch.name.str.lower() == nm, "status"].iloc[0]) != "bad"
                     if (ch.name.str.lower() == nm).any() else True for nm in names])
    keep = np.where(good)[0]
    a, b = int((on - PRE) * fs), min(int((on + POST) * fs), raw.n_times)
    if a < 0 or b - a < fs * 5 or len(keep) < 5:
        del raw; return None
    X = raw.get_data(picks=keep, start=a, stop=b)
    del raw
    Xk, fsd = prep(X, fs)
    F = fragility_matrix(Xk, fsd)                      # channels x windows
    kept_names = [names[i] for i in keep]
    out = (kept_names, F, zones(ch))
    del X, Xk
    gc.collect()
    return out


def patient_image(edfs):
    for edf in edfs[:MAXRUNS]:
        got = clip_heatmap(edf)
        if got is None:
            continue
        names, F, soz = got
        mask = np.array([n in soz for n in names])
        if mask.sum() == 0 or (~mask).sum() == 0:      # need both groups
            continue
        return morf_features(F, mask)
    return None


def main():
    part = pd.read_csv(f"{ROOT}/participants.tsv", sep="\t")
    eng_col = "engel" if "engel" in part.columns else \
        [c for c in part.columns if "engel" in c.lower()][0]
    part["pid"] = part.participant_id.str.replace("sub-", "")
    part = part.set_index("pid")
    subs = sorted({re.search(r"(sub-HUP\d+)", p).group(1)
                   for p in glob.glob(f"{ROOT}/sub-HUP*/ses-*/ieeg/*task-ictal*_ieeg.edf")})

    X, y, pids = [], [], []
    for sub in subs:
        pid = sub.replace("sub-", "")
        if pid not in part.index:
            continue
        eng = str(part.loc[pid, eng_col]); m = re.search(r"\d+", eng)
        if not m:
            continue
        edfs = sorted(glob.glob(f"{ROOT}/{sub}/ses-*/ieeg/{sub}_*task-ictal*_ieeg.edf"))
        img = patient_image(edfs)
        if img is None:
            continue
        X.append(img); y.append(int(int(m.group()) == 1)); pids.append(pid)
    X = np.array(X); y = np.array(y)
    np.savez("fragility_morf_ds004100.npz", X=X, y=y, pids=np.array(pids), T=T_POINTS)
    print(f"n = {len(y)} patients with a SOZ-annotated peri-onset heatmap "
          f"({int(y.sum())} success / {int((y == 0).sum())} failure); features = {X.shape[1]}")
    auc, _ = morf_cv_auc(X, y)
    print(f"Random forest P(success) stratified-CV AUC = {auc:.3f}")


if __name__ == "__main__":
    main()
