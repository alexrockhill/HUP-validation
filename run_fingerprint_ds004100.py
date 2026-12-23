"""Grinenko-fingerprint descriptors on the HUP cohort (OpenNeuro ds004100).

Extracts the nine fingerprint descriptors per contact (see fingerprint.py) from
the peri-ictal window of the HUP EDF recordings, caching them to a CSV with the
clinical SOZ, resected-zone and outcome labels. Within-cohort and cross-cohort
SVM scoring is done by score_fingerprint.py. No non-public data are used.

Run `python run_fingerprint_ds004100.py <ds004100_root> [--jobs N]`.
"""
import os, sys, glob, re, warnings, numpy as np, pandas as pd, mne
warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fingerprint import channel_descriptors, N_DESCRIPTORS

ROOT = next((a for a in sys.argv[1:] if not a.startswith("-")),
            os.environ.get("DS004100_ROOT", "ds004100"))
JOBS = int(next((a.split("=")[-1] for a in sys.argv if a.startswith("--jobs")), 4))
PRE_FP, POST_FP, TARGET_FS, MAXRUNS = 15.0, 10.0, 512.0, 1
CSV = "fingerprint_ds004100.csv"
DNAMES = ["n_bands", "fmax", "fmin", "area", "intensity",
          "supp_depth", "supp_frac", "spikes", "spike_str"]


def zones(ch):
    sd = ch.status_description.astype(str).str.lower()
    soz = set(ch.name[sd.str.contains("soz", na=False)].str.lower())
    res = set(ch.name[sd.str.contains("resect", na=False)].str.lower())
    return soz, res


def clip_descriptors(edf):
    base = edf.replace("_ieeg.edf", "")
    ev = pd.read_csv(base + "_events.tsv", sep="\t")
    ch = pd.read_csv(base + "_channels.tsv", sep="\t")
    on = ev.loc[ev.trial_type.str.contains("onset", case=False, na=False), "onset"]
    off = ev.loc[ev.trial_type.str.contains("offset", case=False, na=False), "onset"]
    if not len(on):
        return None
    on = float(on.iloc[0])
    raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
    fs = raw.info["sfreq"]
    dur = raw.n_times / fs
    t0, t1 = max(on - PRE_FP, 0.0), min(on + POST_FP, dur)
    if on >= dur or t1 - t0 < 5.0:
        return None
    names = [n.lower() for n in raw.ch_names]
    good = np.array([str(ch.loc[ch.name.str.lower() == nm, "status"].iloc[0]) != "bad"
                     if (ch.name.str.lower() == nm).any() else True for nm in names])
    keep = np.where(good)[0]
    if len(keep) < 5:
        return None
    a, b = int(t0 * fs), int(t1 * fs)
    X = raw.get_data(picks=keep, start=a, stop=b)
    del raw
    if fs > TARGET_FS:                               # decimate to <=512 Hz
        from scipy.signal import decimate
        q = int(fs // TARGET_FS)
        X = decimate(X, q, axis=1, ftype="fir", zero_phase=True)
        fs = fs / q
    onset_t = on - t0
    D = channel_descriptors(X, fs, onset_t, base_t=(0.0, max(onset_t - 10, 2)))
    s, r = zones(ch)
    return dict(zip([names[i] for i in keep], D)), s, r


def subject_descriptors(args):
    sub, engel, success, implant = args
    edfs = sorted(glob.glob(f"{ROOT}/{sub}/ses-*/ieeg/{sub}_*task-ictal*_ieeg.edf"))
    perch, soz, res = [], set(), set()
    for edf in edfs[:MAXRUNS]:
        try:
            got = clip_descriptors(edf)
        except Exception:
            continue
        if got is None:
            continue
        d, s, r = got
        perch.append(d); soz |= s; res |= r
    if not perch:
        return None
    alln = sorted(set().union(*[set(d) for d in perch]))
    M = np.array([[d.get(n, np.full(N_DESCRIPTORS, np.nan)) for n in alln]
                  for d in perch], float)
    Dbar = np.nanmean(M, 0)
    pid = sub.replace("sub-", "")
    rows = []
    for n, dd in zip(alln, Dbar):
        rows.append(dict(sid=pid, contact=n, soz=int(n in soz), resected=int(n in res),
                         implant=implant, engel=engel, success=success,
                         **{k: v for k, v in zip(DNAMES, dd)}))
    return rows


def main():
    part = pd.read_csv(f"{ROOT}/participants.tsv", sep="\t")
    eng_col = next(c for c in part.columns if "engel" in c.lower())
    imp_col = next((c for c in part.columns if "implant" in c.lower()), None)
    part["pid"] = part.participant_id.str.replace("sub-", "")
    part = part.set_index("pid")
    subs = sorted({re.search(r"(sub-HUP\d+)", p).group(1)
                   for p in glob.glob(f"{ROOT}/sub-HUP*/ses-*/ieeg/*task-ictal*_ieeg.edf")})
    tasks = []
    for sub in subs:
        pid = sub.replace("sub-", "")
        if pid not in part.index:
            continue
        m = re.search(r"\d+", str(part.loc[pid, eng_col]))
        if not m:
            continue
        eng = int(m.group())
        implant = str(part.loc[pid, imp_col]).upper() if imp_col else ""
        tasks.append((sub, eng, int(eng == 1), implant))
    rows = []
    with ProcessPoolExecutor(max_workers=JOBS) as ex:
        for r in ex.map(subject_descriptors, tasks):
            if r:
                rows.extend(r)
                print(f"  {r[0]['sid']:8s} {len(r)} contacts", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False)
    print(f"wrote {CSV}: {df.sid.nunique()} subjects, {len(df)} contacts")


if __name__ == "__main__":
    main()
