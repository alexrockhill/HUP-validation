"""Automated reimplementation of the Abdallah et al. 2025 (Ann Neurol) optimal
visual SEEG feature: spatial co-occurrence of gamma spikes and preictal spikes,
scored by its channel overlap with the resected zone, predicting seizure freedom.

The paper's zones were marked by an epileptologist by eye ("no automatic
detector was used"). This module substitutes a transparent automatic spike
detector so the same feature can be computed uniformly on public data and
extended to another cohort. It is an approximation of a visual workflow, so
absolute AUCs are not expected to match to the decimal.

Definitions (following the paper):
  gamma-spike zone  : channels with spikes preceded by >=3 gamma-band (30-100 Hz)
                      oscillations, from an interictal/baseline segment.
  preictal-spike zone: channels with spikes in the 30 s before ictal onset.
  feature           : intersection of the two zones (spatial co-occurrence).
  overlap ratio     : Jaccard(feature channels, resected channels)
                      = TP / (TP + FP + FN); used as the per-patient prediction.
  outcome           : seizure free (good) = positive class.
"""
import numpy as np
from scipy import signal as sg


def bipolar(X, names):
    """Neighboring-contact bipolar montage (as the paper used). Groups channels
    by electrode letter-prefix, orders by contact number, and differences
    consecutive contacts. Returns (Xb, bip_names, pairs) where pairs[i] is the
    (contactA, contactB) monopolar names behind bipolar channel i."""
    import re as _re
    idx = {}
    for i, nm in enumerate(names):
        m = _re.match(r"^([a-z]+?)0*(\d+)$", nm)
        if m:
            idx.setdefault(m.group(1), []).append((int(m.group(2)), i, nm))
    rows, bn, pairs = [], [], []
    for prefix, lst in idx.items():
        lst.sort()
        for (na, ia, nma), (nb, ib, nmb) in zip(lst, lst[1:]):
            if nb - na == 1:                       # strictly adjacent contacts
                rows.append(X[ia] - X[ib])
                bn.append(nma)                     # name bipolar by first contact
                pairs.append((nma, nmb))
    if not rows:
        return X, names, [(n, n) for n in names]
    return np.asarray(rows), bn, pairs


def _bp(x, fs, lo, hi):
    b, a = sg.butter(4, [lo / (fs / 2), min(hi, fs / 2 - 1) / (fs / 2)], "band")
    padlen = 3 * max(len(a), len(b))
    if x.shape[-1] <= padlen:                 # too short to filter
        return np.zeros_like(x)
    return sg.filtfilt(b, a, x, axis=-1)


def detect_spikes(x, fs):
    """Indices of spike peaks in a single 1-D channel.
    Sharp transients: robust z-score of the 1-80 Hz signal, |z|>thr, with a
    short duration (sharpness) and a 200 ms refractory period."""
    xb = _bp(x, fs, 1.0, min(80.0, fs / 2 - 1))
    med = np.median(xb)
    mad = np.median(np.abs(xb - med)) * 1.4826 + 1e-9
    z = np.abs((xb - med) / mad)
    peaks, _ = sg.find_peaks(z, height=5.0, distance=int(0.2 * fs),
                             prominence=3.0)
    return peaks


def gamma_spikes(x, fs, spikes):
    """Subset of spikes preceded by >=3 gamma oscillations (30-100 Hz)."""
    if len(spikes) == 0:
        return 0
    g = _bp(x, fs, 30.0, min(100.0, fs / 2 - 1))
    genv = np.abs(sg.hilbert(g))
    gthr = np.median(genv) * 1.5             # elevated vs this channel's own gamma
    w = int(0.12 * fs)                       # ~120 ms pre-onset window
    n = 0
    for p in spikes:
        seg = g[max(0, p - w):p]
        if len(seg) < 6:
            continue
        above = np.abs(seg) > gthr
        zc = np.sum((np.sign(seg[:-1]) * np.sign(seg[1:])) < 0)
        if above.mean() > 0.2 and zc >= 4:   # >=4 zero-crossings ~ >=2-3 cycles
            n += 1
    return n


def zones(X, fs, names, onset_s, baseline=(5, 95), preict=30.0):
    """Return (gamma_zone, preictal_zone) as sets of channel names.
    X: (n_ch, n_times) for one clip; onset_s: seizure onset in seconds."""
    n, T = X.shape
    b0, b1 = int(baseline[0] * fs), int(min(baseline[1], onset_s - 5) * fs)
    p0, p1 = int(max(0, onset_s - preict) * fs), int(onset_s * fs)
    g_cnt = np.zeros(n)
    p_cnt = np.zeros(n)
    for i in range(n):
        if b1 - b0 > fs * 5:
            sp = detect_spikes(X[i, b0:b1], fs)
            g_cnt[i] = gamma_spikes(X[i, b0:b1], fs, sp)
        if p1 - p0 > fs * 2:
            p_cnt[i] = len(detect_spikes(X[i, p0:p1], fs))
    # selective zones: channels whose count is clearly elevated within patient
    def zone(cnt):
        pos = cnt[cnt > 0]
        if len(pos) == 0:
            return set()
        thr = max(1, np.median(pos))              # elevated vs same-patient dist
        return {names[i] for i in range(n) if cnt[i] >= thr}
    return zone(g_cnt), zone(p_cnt)


def overlap_ratio(feature, resected):
    """Jaccard overlap = TP / (TP + FP + FN)."""
    A, B = set(feature), set(resected)
    if not A and not B:
        return 0.0
    inter = len(A & B)
    union = len(A | B)
    return inter / union if union else 0.0
