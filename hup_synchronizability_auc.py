#!/usr/bin/env python
"""Reproduce the outcome AUC of seizure-onset desynchronization on the HUP patients.

Measure: broadband synchronizability of Kini, Bernabei et al. (Brain 2019),
s = lambda_2 / lambda_max of the Laplacian of the cross-correlation network,
computed in 1-s windows every 3 s (grid starting 120 s before the marked
seizure onset, or at the start of the clip). No treated zone or seizure onset zone is used.

Per seizure:  drop = median s(-60..0 s) - median s(0..60 s)
Per patient:  the largest drop over the first three seizure clips
Outcome:      AUC of the patient value against Engel I-II vs III-IV, and
              against Engel I vs II-IV (the dataset's own ``outcome`` column)

Data: the published HUP cohort, OpenNeuro ds004100 (58 patients). Download the
``task-ictal`` recordings with their ``channels.tsv`` and ``events.tsv`` and
the dataset's ``participants.tsv``, then:

    python hup_synchronizability_auc.py --data-root /path/to/ds004100

Contacts are those with ``status`` = ``good`` in ``channels.tsv``; the seizure
onset is the ``sz onset`` row of ``events.tsv``; outcome is the ``engel``
column of ``participants.tsv``.

Requires numpy, scipy, pandas, mne and scikit-learn.
"""
import argparse
import glob
import os
import re
import warnings
from multiprocessing import Pool

import mne
import numpy as np
import pandas as pd
import scipy.signal as sg
from sklearn.metrics import roc_auc_score

MAX_SEIZURES = 3  # seizure clips used per patient, in run order
PRE, POST = 60, 60  # seconds before and after the onset that are compared
GRID_START = 120  # the window grid starts this long before the onset (or at the clip start)
STEP = 3  # one 1-s window every STEP s
MIN_CONTACTS = 8


# --- synchronizability, following ieeg-portal/EpiVR and akhambhati/Echobase ---
def _ellip(x, fs, wp, ws):
    nyq = fs / 2
    wp = [f / nyq for f in wp] if len(wp) > 1 else wp[0] / nyq
    ws = [f / nyq for f in ws] if len(ws) > 1 else ws[0] / nyq
    b, a = sg.iirdesign(wp=wp, ws=ws, gpass=0.1, gstop=60.0, ftype="ellip")
    return sg.filtfilt(b, a, x, axis=0)


def preprocess(x, fs):
    """x (samples, contacts), one window: common average reference, AR(1)
    prewhitening, 60 Hz notch, 5 Hz high-pass, 115 Hz low-pass."""
    x = x - x.mean(1, keepdims=True)
    a, b = x[:-1], x[1:]
    am = a - a.mean(0)
    w0 = (am * (b - b.mean(0))).sum(0) / ((am**2).sum(0) + 1e-30)
    w1 = b.mean(0) - w0 * a.mean(0)
    x = b - (a * w0 + w1)
    x = _ellip(x, fs, [58.0, 62.0], [59.0, 61.0])
    x = _ellip(x, fs, [5.0], [4.0])
    return _ellip(x, fs, [115.0], [120.0])


def xcorr_network(x, fs, tau=0.25):
    """Largest absolute normalized cross-correlation between each contact pair."""
    T, N = x.shape
    x = (x - x.mean(0)) / x.std(0)
    lags = np.r_[np.arange(T), np.arange(-T, 0)]
    ix = np.flatnonzero(lags <= int(tau * fs))  # as upstream: all negative lags kept
    F = np.fft.rfft(np.vstack((x, np.zeros_like(x))), axis=0)
    A = np.zeros((N, N))
    for i in range(N - 1):
        xc = np.fft.irfft(F[:, i : i + 1] * np.conj(F[:, i + 1 :]), axis=0) / T
        A[i, i + 1 :] = np.abs(xc[ix]).max(0)
    return A + A.T


def synchronizability(A):
    e = np.sort(np.linalg.eigvalsh(np.diag(A.sum(0)) - A))
    return abs(e[1] / e[-1])


def s_series(X, fs, step):
    """X (contacts, samples) -> s for a 1-s window every ``step`` s."""
    fs = int(round(fs))
    out = []
    for k in range(0, int(np.floor(X.shape[1] / fs - 1)), step):
        w = X[:, k * fs : k * fs + fs].T.astype(float)
        if w.shape[0] < fs or (w.std(0) == 0).any() or not np.isfinite(w).all():
            out.append(np.nan)
            continue
        try:
            out.append(synchronizability(xcorr_network(preprocess(w, fs), fs)))
        except Exception:
            out.append(np.nan)
    return np.array(out)


# --- one seizure clip ---
def seizure_drop(edf, step=STEP):
    base = edf[: -len("_ieeg.edf")]
    ch = pd.read_csv(base + "_channels.tsv", sep="\t", encoding="utf-8-sig")
    ev = pd.read_csv(base + "_events.tsv", sep="\t", encoding="utf-8-sig")
    ev = ev[ev["trial_type"].astype(str).str.contains("onset")]
    if not len(ev):
        return None
    onset = float(ev["onset"].iloc[0])
    raw = mne.io.read_raw_edf(edf, preload=False)
    fs = float(raw.info["sfreq"])
    good = (ch["status"].astype(str).str.lower() == "good") & ch["type"].astype(str).str.upper().isin(["SEEG", "ECOG"])
    picks = [raw.ch_names.index(n) for n in ch["name"][good] if n in raw.ch_names]
    if len(picks) < MIN_CONTACTS:
        return None
    t0, t1 = max(0.0, onset - GRID_START), min(raw.n_times / fs, onset + POST + step)
    X = raw.get_data(picks=picks, start=int(t0 * fs), stop=int(t1 * fs)) * 1e6
    q = max(1, int(round(fs / 512)))
    if q > 1:
        X = sg.resample_poly(X, 1, q, axis=1)
    fd = int(round(fs / q))
    X = X[[np.median(np.abs(x - np.median(x))) > 0 for x in X]]  # drop flat contacts
    s = s_series(X, fd, step)
    ts = np.arange(len(s)) * step - (onset - t0)

    def med(m):
        m = m & np.isfinite(s)
        return np.median(s[m]) if m.sum() >= 3 else np.nan

    return med((ts >= -PRE) & (ts < 0)) - med((ts >= 0) & (ts < POST))


def patient_value(args):
    folder, step = args
    def run(f):
        m = re.search(r"run-(\d+)", f)
        return int(m.group(1)) if m else 0

    edfs = sorted(glob.glob(os.path.join(folder, "**", "*task-ictal*_ieeg.edf"), recursive=True), key=lambda f: (run(f), f))
    drops = [d for d in (seizure_drop(f, step) for f in edfs[:MAX_SEIZURES]) if d is not None and np.isfinite(d)]
    return (max(drops) if drops else np.nan), len(drops)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="ds004100 folder")
    ap.add_argument("--step", type=int, default=STEP, help="seconds between 1-s windows")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    mne.set_log_level("ERROR")

    t = pd.read_csv(os.path.join(a.data_root, "participants.tsv"), sep="\t", encoding="utf-8-sig")
    t = t[t["engel"].notna()]
    t["engel_class"] = t["engel"].astype(str).str[0].astype(int)
    with Pool(a.jobs) as p:
        res = p.map(patient_value, [(os.path.join(a.data_root, pid), a.step) for pid in t["participant_id"]])
    t["drop"], t["n_seizures"] = zip(*res)
    print(f"{len(t)} patients, {int(t['drop'].isna().sum())} without a usable seizure recording")
    t = t[t["drop"].notna()]
    print(t[["participant_id", "implant", "therapy", "engel", "n_seizures", "drop"]].round(3).to_string(index=False))
    for name, y in (("Engel I-II vs III-IV", t.engel_class <= 2), ("Engel I vs II-IV", t.engel_class == 1)):
        print(f"\n{name}: {int(y.sum())} of {len(t)} successful, AUC = {roc_auc_score(y, t['drop']):.3f}")
        for imp, g in t.groupby("implant"):
            yy = y[g.index]
            if yy.nunique() > 1:
                print(f"  {imp}: {int(yy.sum())} of {len(g)}, AUC = {roc_auc_score(yy, g['drop']):.3f}")


if __name__ == "__main__":
    main()
