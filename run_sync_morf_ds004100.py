"""Synchronizability time-course random forest on HUP (ds004100).

Reuses the synchronizability pipeline of hup_synchronizability_auc.py but keeps
the full peri-onset trajectory (not just the drop) as the feature, scored by the
same random forest as the fragility MORF model.
"""
import os, sys, glob, re, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import mne, scipy.signal as sg
from hup_synchronizability_auc import s_series, GRID_START, POST, STEP, MIN_CONTACTS
from sync_morf import series_feature, T_SYNC
from fragility_morf import morf_cv_auc

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DS004100_ROOT", "ds004100")


def clip_series(edf):
    base = edf[:-len("_ieeg.edf")]
    ch = pd.read_csv(base + "_channels.tsv", sep="\t", encoding="utf-8-sig")
    ev = pd.read_csv(base + "_events.tsv", sep="\t", encoding="utf-8-sig")
    ev = ev[ev["trial_type"].astype(str).str.contains("onset", case=False, na=False)]
    if not len(ev):
        return None
    onset = float(ev["onset"].iloc[0])
    raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
    fs = float(raw.info["sfreq"])
    good = (ch["status"].astype(str).str.lower() == "good") & \
           ch["type"].astype(str).str.upper().isin(["SEEG", "ECOG"])
    picks = [raw.ch_names.index(n) for n in ch["name"][good] if n in raw.ch_names]
    if len(picks) < MIN_CONTACTS:
        return None
    t0, t1 = max(0.0, onset - GRID_START), min(raw.n_times / fs, onset + POST + STEP)
    X = raw.get_data(picks=picks, start=int(t0 * fs), stop=int(t1 * fs)) * 1e6
    q = max(1, int(round(fs / 512)))
    if q > 1:
        X = sg.resample_poly(X, 1, q, axis=1)
    fd = int(round(fs / q))
    X = X[[np.median(np.abs(x - np.median(x))) > 0 for x in X]]
    s = s_series(X, fd, STEP)
    ts = np.arange(len(s)) * STEP - (onset - t0)
    return series_feature(s, ts)


def main():
    part = pd.read_csv(f"{ROOT}/participants.tsv", sep="\t", encoding="utf-8-sig")
    part["pid"] = part.participant_id.str.replace("sub-", "")
    part = part[part.engel.notna()].set_index("pid")
    subs = sorted({re.search(r"(sub-HUP\d+)", p).group(1)
                   for p in glob.glob(f"{ROOT}/sub-HUP*/ses-*/ieeg/*task-ictal*_ieeg.edf")})
    X, y, pids = [], [], []
    for sub in subs:
        pid = sub.replace("sub-", "")
        if pid not in part.index:
            continue
        m = re.search(r"\d+", str(part.loc[pid, "engel"]))
        if not m:
            continue
        for edf in sorted(glob.glob(f"{ROOT}/{sub}/ses-*/ieeg/{sub}_*task-ictal*_ieeg.edf")):
            try:
                f = clip_series(edf)
            except Exception:
                f = None
            if f is not None:
                X.append(f); y.append(int(int(m.group()) == 1)); pids.append(pid)
                break
    X = np.array(X); y = np.array(y)
    np.savez("sync_morf_ds004100.npz", X=X, y=y, pids=np.array(pids), T=T_SYNC)
    print(f"n = {len(y)} patients ({int(y.sum())} success / {int((y == 0).sum())} failure); "
          f"features = {X.shape[1]}")
    print(f"Random forest P(success) stratified-CV AUC = {morf_cv_auc(X, y)[0]:.3f}")


if __name__ == "__main__":
    main()
