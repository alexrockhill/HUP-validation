"""Grinenko-fingerprint SVM on the Li cohort (OpenNeuro ds003029).

Two phases:
  compute  - extract the nine fingerprint descriptors per contact from the
             peri-ictal Morlet time-frequency map (slow; cached to a CSV).
  score    - leave-one-subject-out RBF-SVM with the clinical SOZ as the positive
             (epileptogenic) label; report per-subject SOZ-localization AUC and a
             per-patient outcome AUC.

Run `python run_fingerprint_ds003029.py <ds003029_root> [--jobs N]`.
No non-public data are used.
"""
import os, sys, glob, warnings, numpy as np, pandas as pd, mne
warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
from concurrent.futures import ProcessPoolExecutor
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fingerprint import channel_descriptors, N_DESCRIPTORS
import run_fragility_ds003029 as RF

ROOT = next((a for a in sys.argv[1:] if not a.startswith("-")),
            os.environ.get("DS003029_ROOT", "ds003029"))
JOBS = int(next((a.split("=")[-1] for a in sys.argv if a.startswith("--jobs")), 4))
PRE_FP, POST_FP, TARGET_FS, MAXRUNS = 15.0, 10.0, 512.0, 1
CSV = "fingerprint_ds003029.csv"
DNAMES = ["n_bands", "fmax", "fmin", "area", "intensity",
          "supp_depth", "supp_frac", "spikes", "spike_str"]


def subject_descriptors(args):
    """One subject: pooled per-contact descriptor matrix + SOZ labels."""
    sid, soz, bad = args
    vhdrs = sorted(glob.glob(
        f"{ROOT}/sub-{sid}/ses-presurgery/ieeg/sub-{sid}_*task-ictal*_ieeg.vhdr"))
    perch = []
    for vhdr in vhdrs[:MAXRUNS]:
        try:
            got = RF.load_clip(vhdr)
        except Exception:
            continue
        if got is None:
            continue
        raw, ch, _, _, on = got
        fs = raw.info["sfreq"]
        dur = raw.times[-1]
        t0, t1 = max(on - PRE_FP, 0.0), min(on + POST_FP, dur)
        if on >= dur or t1 - t0 < 5.0:      # onset outside clip / too short
            continue
        try:
            raw.crop(t0, t1)
            if fs > TARGET_FS:
                raw.resample(TARGET_FS)
                fs = raw.info["sfreq"]
            names = [n.lower() for n in raw.ch_names]
            good = np.array([
                (nm not in bad) and
                (str(ch.loc[ch.name.str.lower() == nm, "status"].iloc[0]) != "bad"
                 if (ch.name.str.lower() == nm).any() else True) for nm in names])
            keep = np.where(good)[0]
            if len(keep) < 5:
                continue
            X = raw.get_data()[keep]
            onset_t = on - t0
            D = channel_descriptors(X, fs, onset_t, base_t=(0.0, max(onset_t - 10, 2)))
            perch.append(dict(zip([names[i] for i in keep], D)))
        except Exception:
            continue
    if not perch:
        return None
    alln = sorted(set().union(*[set(d) for d in perch]))
    M = np.array([[d.get(n, np.full(N_DESCRIPTORS, np.nan)) for n in alln]
                  for d in perch], float)          # (n_sz, n_ch, 9)
    Dbar = np.nanmean(M, 0)
    rows = []
    for n, d in zip(alln, Dbar):
        rows.append(dict(sid=sid, contact=n, soz=int(n in soz),
                         **{k: v for k, v in zip(DNAMES, d)}))
    return rows


def compute():
    cl = RF.clinical(ROOT)
    sids = sorted({RF.re.search(r"sub-(pt\d+|jh\d+|umf\d+|ummc\d+)", p).group(1)
                   for p in glob.glob(f"{ROOT}/sub-*/ses-presurgery/ieeg/*task-ictal*_ieeg.vhdr")})
    tasks = []
    for sid in sids:
        try:
            soz = RF.parse_contacts(cl.loc[RF.norm_sid(sid), "soz_contacts"])
            bad = RF.parse_contacts(cl.loc[RF.norm_sid(sid), "bad_contacts"])
        except Exception:
            continue
        if soz:
            tasks.append((sid, soz, bad))
    rows = []
    with ProcessPoolExecutor(max_workers=JOBS) as ex:
        for i, r in enumerate(ex.map(subject_descriptors, tasks)):
            if r:
                rows.extend(r)
                print(f"  {r[0]['sid']:8s} {len(r)} contacts", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False)
    print(f"wrote {CSV}: {df.sid.nunique()} subjects, {len(df)} contacts")
    return df


def score(df):
    X = df[DNAMES].values
    y = df["soz"].values
    groups = df["sid"].values
    pred = np.full(len(df), np.nan)
    for s in np.unique(groups):
        tr, te = groups != s, groups == s
        if y[tr].min() == y[tr].max():
            continue
        clf = make_pipeline(StandardScaler(),
                            SVC(kernel="rbf", class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        pred[te] = clf.decision_function(X[te])
    df = df.assign(score=pred)
    locs = []
    for s, g in df.groupby("sid"):
        gg = g.dropna(subset=["score"])
        if gg.soz.nunique() == 2:
            locs.append(roc_auc_score(gg.soz, gg.score))
    print(f"\nLOSO SVM SOZ-localization AUC: mean {np.mean(locs):.3f} "
          f"median {np.median(locs):.3f}  (n={len(locs)} subjects)")
    return df


if __name__ == "__main__":
    df = pd.read_csv(CSV) if ("--score-only" in sys.argv and os.path.exists(CSV)) \
        else compute()
    score(df)
