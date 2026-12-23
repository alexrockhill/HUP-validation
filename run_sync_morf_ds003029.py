"""Synchronizability time-course random forest on Li (ds003029).

ds003029 analogue of run_sync_morf_ds004100.py: BrainVision SEEG, outcome from
sourcedata/clinical_data_summary.xlsx. Synchronizability is whole-network, so no
SOZ is needed; the feature is the peri-onset synchronizability trajectory.
"""
import os, sys, glob, re, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import mne, scipy.signal as sg
from hup_synchronizability_auc import s_series, GRID_START, POST, STEP, MIN_CONTACTS
from sync_morf import series_feature, T_SYNC
from fragility_morf import morf_cv_auc
from run_fragility_ds003029 import clinical, norm_sid

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DS003029_ROOT", "ds003029")
ON_RE = r"onset|sz event|sz start|seizure (onset|start)|eeg.*start|ictal"
OFF_RE = r"offset|sz end|seizure end|eeg.*end|termination|stop"


def clip_series(vhdr):
    ev = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_events.tsv"), sep="\t")
    tt = ev.trial_type.astype(str)
    on = ev.loc[tt.str.contains(ON_RE, case=False, regex=True, na=False) &
                ~tt.str.contains(OFF_RE, case=False, regex=True, na=False), "onset"]
    if not len(on):
        return None
    onset = float(on.iloc[0])
    raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose=False)
    ch = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_channels.tsv"), sep="\t")
    fs = float(raw.info["sfreq"])
    good = ch.status.astype(str).str.lower() == "good"
    picks = [raw.ch_names.index(n) for n in ch.name[good] if n in raw.ch_names]
    if len(picks) < MIN_CONTACTS:
        return None
    t0, t1 = max(0.0, onset - GRID_START), min(raw.n_times / fs, onset + POST + STEP)
    a, b = int(t0 * fs), int(t1 * fs)
    if b - a < int(fs * 10):
        return None
    X = raw.get_data(picks=picks, start=a, stop=b) * 1e6
    q = max(1, int(round(fs / 512)))
    if q > 1:
        X = sg.resample_poly(X, 1, q, axis=1)
    fd = int(round(fs / q))
    X = X[[np.median(np.abs(x - np.median(x))) > 0 for x in X]]
    s = s_series(X, fd, STEP)
    ts = np.arange(len(s)) * STEP - (onset - t0)
    return series_feature(s, ts)


def main():
    cl = clinical(ROOT)
    subs = sorted({re.search(r"sub-([a-z0-9]+)_", p).group(1) for p in
                   glob.glob(f"{ROOT}/sub-*/ses-presurgery/ieeg/*task-ictal*_ieeg.vhdr")})
    X, y, sids = [], [], []
    for sid in subs:
        if norm_sid(sid) not in cl.index:
            continue
        out = str(cl.loc[norm_sid(sid), "outcome"]).strip().upper()
        if out not in ("S", "F"):
            continue
        for vhdr in sorted(glob.glob(
                f"{ROOT}/sub-{sid}/ses-presurgery/ieeg/sub-{sid}_*task-ictal*_ieeg.vhdr")):
            try:
                f = clip_series(vhdr)
            except Exception:
                f = None
            if f is not None:
                X.append(f); y.append(int(out == "S")); sids.append(sid)
                break
    X = np.array(X); y = np.array(y)
    np.savez("sync_morf_ds003029.npz", X=X, y=y, sids=np.array(sids), T=T_SYNC)
    print(f"n = {len(y)} patients ({int(y.sum())} success / {int((y == 0).sum())} failure); "
          f"features = {X.shape[1]}")
    print(f"Random forest P(success) stratified-CV AUC = {morf_cv_auc(X, y)[0]:.3f}")


if __name__ == "__main__":
    main()
