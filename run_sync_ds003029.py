"""Kini/Bernabei synchronizability drop on the Li fragility dataset (ds003029).

Applies exactly the synchronizability statistic of hup_synchronizability_auc.py
(the drop in broadband cross-correlation synchronizability from before to after
the seizure onset, largest over a patient's first seizures) to a cohort it was
never built for, and scores it against outcome. Public data only.
"""
import sys, glob, re, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import mne
from scipy import signal as sg
from sklearn.metrics import roc_auc_score
from hup_synchronizability_auc import s_series, PRE, POST, GRID_START, STEP, \
    MIN_CONTACTS, MAX_SEIZURES
from run_fragility_ds003029 import clinical, norm_sid, ROOT as FROOT

ROOT = sys.argv[1] if len(sys.argv) > 1 else FROOT


def onset_of(ev):
    tt = ev.trial_type.astype(str)
    on_re = r"onset|sz event|sz start|seizure (onset|start)|eeg.*start|ictal"
    off_re = r"offset|sz end|seizure end|eeg.*end|termination|stop"
    on = ev.loc[tt.str.contains(on_re, case=False, regex=True, na=False) &
                ~tt.str.contains(off_re, case=False, regex=True, na=False), "onset"]
    return float(on.iloc[0]) if len(on) else None


def seizure_drop(vhdr, step=STEP):
    ev = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_events.tsv"), sep="\t")
    ch = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_channels.tsv"), sep="\t")
    onset = onset_of(ev)
    if onset is None:
        return None
    raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose=False)
    fs = float(raw.info["sfreq"])
    good = ch.status.astype(str).str.lower() == "good"
    picks = [raw.ch_names.index(n) for n in ch.name[good] if n in raw.ch_names]
    if len(picks) < MIN_CONTACTS:
        return None
    t0 = max(0.0, onset - GRID_START)
    t1 = min(raw.n_times / fs, onset + POST + step)
    a, b = int(t0 * fs), min(int(t1 * fs), raw.n_times)
    if b - a < int(fs * 10):          # need at least ~10 s around onset
        return None
    X = raw.get_data(picks=picks, start=a, stop=b) * 1e6
    q = max(1, int(round(fs / 512)))
    if q > 1:
        X = sg.resample_poly(X, 1, q, axis=1)
    fd = int(round(fs / q))
    X = X[[np.median(np.abs(x - np.median(x))) > 0 for x in X]]
    s = s_series(X, fd, step)
    ts = np.arange(len(s)) * step - (onset - t0)

    def med(m):
        m = m & np.isfinite(s)
        return np.median(s[m]) if m.sum() >= 3 else np.nan

    return med((ts >= -PRE) & (ts < 0)) - med((ts >= 0) & (ts < POST))


def main():
    cl = clinical(ROOT)
    subs = sorted({re.search(r"sub-([a-z0-9]+)_", p).group(1) for p in
                   glob.glob(f"{ROOT}/sub-*/ses-presurgery/ieeg/*task-ictal*_ieeg.vhdr")})
    rows = []
    for sid in subs:
        k = norm_sid(sid)
        if k not in cl.index:
            continue
        vhdrs = sorted(glob.glob(
            f"{ROOT}/sub-{sid}/ses-presurgery/ieeg/sub-{sid}_*task-ictal*_ieeg.vhdr"),
            key=lambda f: int(re.search(r"run-(\d+)", f).group(1)) if re.search(r"run-(\d+)", f) else 0)
        drops = [d for d in (seizure_drop(v) for v in vhdrs[:MAX_SEIZURES])
                 if d is not None and np.isfinite(d)]
        if not drops:
            continue
        out = str(cl.loc[k, "outcome"]).strip().upper()
        rows.append(dict(sid=sid, outcome=out, n_sz=len(drops), drop=max(drops)))
    R = pd.DataFrame(rows)
    R.to_csv("sync_ds003029.csv", index=False)
    print(R.round(4).to_string(index=False))
    y = (R.outcome == "S").astype(int)
    if y.nunique() > 1:
        # poor outcome fails to desynchronise -> larger drop predicts success
        print(f"\nSynchronizability-drop outcome AUC on ds003029: "
              f"{roc_auc_score(y, R['drop']):.3f}  n={len(R)} S={int(y.sum())} F={int((y==0).sum())}")


if __name__ == "__main__":
    main()
