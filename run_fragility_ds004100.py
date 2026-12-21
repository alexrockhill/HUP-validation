"""Neural fragility on the HUP cohort (OpenNeuro ds004100).

Same metric and peri-ictal window as run_fragility_ds003029.py, but reading the
HUP EDF recordings. SOZ and resected contacts come from each recording's
channels.tsv status_description; outcome is the participants.tsv engel column.
No non-public data are used.
"""
import os, sys, glob, re, gc, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import mne
from sklearn.metrics import roc_auc_score
from neural_fragility import fragility_matrix, prep

ROOT = sys.argv[1] if len(sys.argv) > 1 else \
    os.environ.get("DS004100_ROOT", "ds004100")
PRE, POST_FRAC, MAXRUNS = 30.0, 0.05, 2


def zones(ch):
    sd = ch.status_description.astype(str).str.lower()
    soz = set(ch.name[sd.str.contains("soz", na=False)].str.lower())
    res = set(ch.name[sd.str.contains("resect", na=False)].str.lower())
    return soz, res


def clip_fragility(edf):
    """Load ONLY the peri-ictal window (never the whole EDF) and return the
    per-channel time-averaged fragility plus this clip's SOZ/resect sets."""
    base = edf.replace("_ieeg.edf", "")
    ev = pd.read_csv(base + "_events.tsv", sep="\t")
    ch = pd.read_csv(base + "_channels.tsv", sep="\t")
    on = ev.loc[ev.trial_type.str.contains("onset", case=False, na=False), "onset"]
    off = ev.loc[ev.trial_type.str.contains("offset", case=False, na=False), "onset"]
    if not len(on):
        return None
    on = float(on.iloc[0])
    off = float(off.iloc[0]) if len(off) else on + 30.0
    t0, t1 = max(on - PRE, 0.0), on + POST_FRAC * (off - on)
    raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)   # no full load
    fs = raw.info["sfreq"]
    names = [n.lower() for n in raw.ch_names]
    good = np.array([str(ch.loc[ch.name.str.lower() == nm, "status"].iloc[0]) != "bad"
                     if (ch.name.str.lower() == nm).any() else True for nm in names])
    keep = np.where(good)[0]
    a, b = int(t0 * fs), min(int(t1 * fs), raw.n_times)
    if b - a < fs * 2 or len(keep) < 5:
        del raw; return None
    X = raw.get_data(picks=keep, start=a, stop=b)      # only the window, good chans
    del raw
    Xk, fsd = prep(X, fs)
    F = fragility_matrix(Xk, fsd)
    out = dict(zip([names[i] for i in keep], np.nanmean(F, 1)))
    s, r = zones(ch)
    del X, Xk, F
    gc.collect()
    return out, s, r


def patient_fragility(edfs):
    perch, soz, res = [], set(), set()
    for edf in edfs[:MAXRUNS]:
        got = clip_fragility(edf)
        if got is None:
            continue
        out, s, r = got
        perch.append(out)
        soz |= s
        res |= r
    if not perch:
        return None
    alln = sorted(set().union(*[set(d) for d in perch]))
    fbar = np.nanmean([[d.get(n, np.nan) for n in alln] for d in perch], 0)
    return alln, fbar, soz, res


def main():
    part = pd.read_csv(f"{ROOT}/participants.tsv", sep="\t")
    eng_col = "engel" if "engel" in part.columns else \
        [c for c in part.columns if "engel" in c.lower()][0]
    part["pid"] = part.participant_id.str.replace("sub-", "")
    part = part.set_index("pid")
    subs = sorted({re.search(r"(sub-HUP\d+)", p).group(1)
                   for p in glob.glob(f"{ROOT}/sub-HUP*/ses-*/ieeg/*task-ictal*_ieeg.edf")})
    rows, soz_aucs = [], []
    for sub in subs:
        pid = sub.replace("sub-", "")
        edfs = sorted(glob.glob(f"{ROOT}/{sub}/ses-*/ieeg/{sub}_*task-ictal*_ieeg.edf"))
        res = patient_fragility(edfs)
        if res is None or pid not in part.index:
            continue
        alln, fbar, soz, resset = res
        zone = soz if soz else resset
        inz = np.array([n in zone for n in alln])
        ok = np.isfinite(fbar)
        eng = str(part.loc[pid, eng_col])
        m = re.search(r"\d+", eng)
        if not m:
            continue
        engnum = int(m.group())
        if inz[ok].sum() and (~inz[ok]).sum():
            a = roc_auc_score(inz[ok], fbar[ok])
            soz_aucs.append(a)
        else:
            a = np.nan
        score = np.nanmean(fbar[inz]) - np.nanmean(fbar[~inz]) if inz.any() and (~inz).any() else np.nan
        rows.append(dict(pid=pid, engel=engnum, success=int(engnum == 1),
                         n_ch=len(alln), n_zone=int(inz.sum()),
                         soz_auc=round(a, 3) if np.isfinite(a) else np.nan,
                         zone_minus_rest=round(score, 4) if np.isfinite(score) else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv("fragility_ds004100.csv", index=False)
    print(R.to_string(index=False))
    print(f"\nSOZ/zone-localisation AUC: mean {np.nanmean(soz_aucs):.3f} "
          f"(n={len(soz_aucs)})")
    for split, lab in [("success", "Engel I vs II-IV")]:
        d = R.dropna(subset=["zone_minus_rest"])
        y = d[split]
        if y.nunique() > 1:
            print(f"Outcome AUC ({lab}, zone-minus-rest): "
                  f"{roc_auc_score(y, d.zone_minus_rest):.3f}  "
                  f"n={len(d)} S={int(y.sum())} F={int((y==0).sum())}")


if __name__ == "__main__":
    main()
