"""Reimplementation of the Grinenko et al. 2018 epileptogenic-zone "fingerprint"
(Brain 141:117-131) as a fully automated classifier, for the public cohorts.

The published method is fully automated (no expert marking at inference, only the
seizure-onset time, the same annotation synchronizability and fragility use). The
main-text pipeline is reproduced here; the numerical descriptor list and the SVM
hyperparameters live in the paper's Supplementary sections 4-7, which are not
public, so those steps are implemented in a principled way and flagged below.

Pipeline:
  1. Bipolar montage. Complex Morlet time-frequency, 1-200 Hz at 1 Hz, n_cycles=8
     (the paper's "Morlet time-frequency index of eight"). Each frequency line is
     divided by its baseline power (a pre-onset baseline window).
  2. Per channel, descriptors of the three fingerprint features from the TF map:
       - fast activity: Frangi multi-scale ridge detection on the post-onset map
         restricted to 20-200 Hz, threshold, morphological cleaning, then
         narrow-band descriptors (count, max/min frequency, area, intensity).
       - suppression: fractional power drop in low frequencies (1-30 Hz) during
         the post-onset / fast-activity window.
       - pre-ictal spikes: median power across frequency per time point in the
         pre-onset window, local maxima -> spike count and strength.
  3. Descriptor vector per contact -> standardized -> RBF SVM, trained with the
     clinically epileptogenic contacts (resected / SOZ) as the positive label and
     leave-one-subject-out cross-validation (run_fingerprint_*.py).

NB vs the paper: the paper refines the positive label by unsupervised clustering
of resected contacts; here the clinical SOZ/resected set is used directly. The
feature *extraction* is faithful to the main text; the exact descriptor
parameters are not published.
"""
import numpy as np
from scipy.signal import find_peaks
from skimage.filters import frangi
from skimage.morphology import remove_small_objects
from skimage.measure import label, regionprops

FREQS = np.arange(2.0, 201.0, 2.0)      # 2-200 Hz (paper uses 1 Hz; 2 Hz for speed)
N_CYCLES = 8.0                          # "Morlet time-frequency index of eight"
TF_DECIM_HZ = 50.0                      # time-grid of the TF image (speed/memory)
FAST_LO, FAST_HI = 20.0, 200.0          # fast-activity search band
SUPP_HI = 30.0                          # suppression low-frequency band (<=30 Hz)
N_DESCRIPTORS = 9


def morlet_power(x, fs, freqs=FREQS, n_cycles=N_CYCLES, decim_hz=TF_DECIM_HZ):
    """Baseline-free Morlet power, shape (n_ch, n_freq, n_time_decim) + time grid.

    Channels are processed in chunks to bound memory; the time axis is decimated
    to ``decim_hz`` (the fingerprint features are coarse in time)."""
    from mne.time_frequency import tfr_array_morlet
    decim = max(1, int(round(fs / decim_hz)))
    n_ch = x.shape[0]
    out = []
    for a in range(0, n_ch, 16):
        X = x[a:a + 16][np.newaxis]     # (1, chunk, n_time)
        P = tfr_array_morlet(X, sfreq=fs, freqs=freqs, n_cycles=n_cycles,
                             output="power", zero_mean=True, decim=decim,
                             verbose=False)[0]
        out.append(P.astype("f4"))
    P = np.concatenate(out, 0)
    t = np.arange(P.shape[-1]) * decim / fs
    return P, t


def _descriptors(img, freqs, onset_t, t):
    """Nine fingerprint descriptors for one channel's baseline-normalized TF map.

    img: (n_freq, n_time) power divided by baseline power (so 1.0 = baseline).
    """
    pre = t < onset_t
    post = t >= onset_t
    d = np.zeros(N_DESCRIPTORS, "f4")
    if post.sum() < 3 or pre.sum() < 3:
        return d

    # ---- fast activity: Frangi ridge detection on the post-onset map ----------
    fb = (freqs >= FAST_LO) & (freqs <= FAST_HI)
    post_img = np.log1p(np.clip(img[np.ix_(fb, post)], 0, None))
    if post_img.size and post_img.max() > 0:
        rid = frangi(post_img, sigmas=range(1, 5), black_ridges=False)
        thr = rid > (rid.mean() + rid.std())
        thr = remove_small_objects(thr, 8)
        if thr.any():
            lab = label(thr)
            props = regionprops(lab)
            ff = freqs[fb]
            band_fmax = [ff[min(p.coords[:, 0].max(), len(ff) - 1)] for p in props]
            band_fmin = [ff[p.coords[:, 0].min()] for p in props]
            d[0] = len(props)                       # number of fast bands
            d[1] = max(band_fmax)                   # max fast frequency
            d[2] = min(band_fmin)                   # min fast frequency
            d[3] = thr.mean()                       # fractional area
            d[4] = float(post_img[thr].mean())      # mean band intensity

    # ---- suppression: low-frequency power drop post vs pre --------------------
    sb = freqs <= SUPP_HI
    pre_low = img[np.ix_(sb, pre)].mean()
    post_low = img[np.ix_(sb, post)].mean()
    if pre_low > 0:
        d[5] = float(np.clip(1.0 - post_low / pre_low, 0, 1))   # suppression depth
    d[6] = float((img[np.ix_(sb, post)] < 0.5).mean())          # suppressed fraction

    # ---- pre-ictal spikes: median power across freq, local maxima -------------
    hf = (freqs >= 60.0) & (freqs <= 200.0)
    spike_trace = np.median(img[np.ix_(hf, pre)], axis=0)
    if spike_trace.size > 3 and np.isfinite(spike_trace).all():
        base = np.median(spike_trace)
        pk, props = find_peaks(spike_trace, height=base * 2.0, distance=2)
        d[7] = len(pk)                                          # spike count
        if len(pk):
            d[8] = float(spike_trace[pk].max() / (base + 1e-9))  # peak strength
    return d


def channel_descriptors(x, fs, onset_t, base_t=(0.0, None)):
    """Descriptor matrix (n_ch, N_DESCRIPTORS) for a peri-ictal clip.

    x: (n_ch, n_time) bipolar signal. onset_t: onset in seconds from clip start.
    base_t: (start, stop) seconds for the baseline window (default: clip start to
    the onset). Each TF frequency line is normalized by its mean baseline power.
    """
    P, t = morlet_power(x, fs)
    b0 = base_t[0]
    b1 = onset_t if base_t[1] is None else base_t[1]
    bsl = (t >= b0) & (t < b1)
    if bsl.sum() < 2:
        bsl = t < onset_t
    base = P[..., bsl].mean(-1, keepdims=True)
    base[base <= 0] = np.nan
    Pn = P / base                                   # 1.0 = baseline power
    D = np.vstack([_descriptors(Pn[c], FREQS, onset_t, t) for c in range(P.shape[0])])
    return np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
