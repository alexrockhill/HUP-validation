"""Neural fragility on the Li et al. public dataset (OpenNeuro ds003029).

For each patient: compute per-channel fragility over the peri-ictal window of
each ictal recording, average over its first seizures, and score it two ways:
  * SOZ localisation  - per-channel fragility vs the clinical SOZ contacts
                        (the primary published claim of Li et al.).
  * outcome           - per-patient (mean fragility in SOZ minus outside),
                        against Engel outcome (the virtual-resection framing).

Clinical SOZ, bad channels and outcome come from the dataset's own
sourcedata/clinical_data_summary.xlsx. No non-public data are used.
"""
import os, re, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import mne
from sklearn.metrics import roc_auc_score
from neural_fragility import fragility_matrix, prep

ROOT = sys.argv[1] if len(sys.argv) > 1 else \
    os.environ.get("DS003029_ROOT", "ds003029")
PRE, POST_FRAC, MAXRUNS = 30.0, 0.05, 3          # window + how many seizures


def expand(tok):
    m = re.match(r"^([A-Za-z]+)[\s']*?(\d+)\s*-\s*(\d+)$", tok)
    if m:
        p, a, b = m.group(1), int(m.group(2)), int(m.group(3))
        return [f"{p}{i}" for i in range(a, b + 1)]
    m = re.match(r"^([A-Za-z]+)[\s']*?(\d+)$", tok)
    return [f"{m.group(1)}{m.group(2)}"] if m else []


def parse_contacts(s):
    if not isinstance(s, str):
        return set()
    out = set()
    for tok in re.split(r"[;,:/]| and ", s):
        tok = tok.strip().replace(" ", "")
        for c in expand(tok):
            out.add(c.lower())
    return out


def norm_sid(s):
    """pt01, pt1, ummc_001, ummc001 -> ('pt', 1), ('ummc', 1) ..."""
    s = str(s).strip().lower().replace("_", "")
    m = re.match(r"^([a-z]+)(\d+)$", s)
    return f"{m.group(1)}{int(m.group(2))}" if m else s


def clinical(root):
    df = pd.read_excel(f"{root}/sourcedata/clinical_data_summary.xlsx")
    df["sid"] = df.dataset_id.map(norm_sid)
    return df.set_index("sid")


def load_clip(vhdr):
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
    ev = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_events.tsv"), sep="\t")
    tt = ev.trial_type.astype(str)
    on_re = r"onset|sz event|sz start|seizure (onset|start)|eeg.*start|ictal"
    off_re = r"offset|sz end|seizure end|eeg.*end|termination|stop"
    on = ev.loc[tt.str.contains(on_re, case=False, regex=True, na=False) &
                ~tt.str.contains(off_re, case=False, regex=True, na=False), "onset"]
    off = ev.loc[tt.str.contains(off_re, case=False, regex=True, na=False), "onset"]
    if not len(on):
        return None
    on = float(on.iloc[0])
    off = float(off[off > on].iloc[0]) if (off > on).any() else on + 30.0
    t0, t1 = max(on - PRE, 0.0), on + POST_FRAC * (off - on)
    ch = pd.read_csv(vhdr.replace("_ieeg.vhdr", "_channels.tsv"), sep="\t")
    return raw, ch, t0, t1, on


def patient_fragility(root, sid, soz, bad):
    vhdrs = sorted(glob.glob(
        f"{root}/sub-{sid}/ses-presurgery/ieeg/sub-{sid}_*task-ictal*_ieeg.vhdr"))
    perch = []          # per-channel mean fragility over clips
    names0 = None
    for vhdr in vhdrs[:MAXRUNS]:
        got = load_clip(vhdr)
        if got is None:
            continue
        raw, ch, t0, t1, on = got
        names = [n.lower() for n in raw.ch_names]
        goodmask = np.array([
            (nm not in bad) and
            (str(ch.loc[ch.name.str.lower() == nm, "status"].iloc[0]) != "bad"
             if (ch.name.str.lower() == nm).any() else True)
            for nm in names])
        X = raw.get_data()[:, int(t0 * raw.info["sfreq"]):int(t1 * raw.info["sfreq"])]
        if X.shape[1] < raw.info["sfreq"] * 2:
            continue
        keep = np.where(goodmask)[0]
        if len(keep) < 5:
            continue
        Xk, fs = prep(X[keep], raw.info["sfreq"])
        F = fragility_matrix(Xk, fs)
        f = np.nanmean(F, 1)                       # per-channel, time-averaged
        kn = [names[i] for i in keep]
        perch.append(dict(zip(kn, f)))
        names0 = names0 or kn
    if not perch:
        return None
    alln = sorted(set().union(*[set(d) for d in perch]))
    mat = np.array([[d.get(n, np.nan) for n in alln] for d in perch])
    fbar = np.nanmean(mat, 0)
    inz = np.array([n in soz for n in alln])
    return alln, fbar, inz


def main():
    cl = clinical(ROOT)
    subs = sorted({re.search(r"sub-([a-z0-9]+)_", p).group(1) for p in
                   glob.glob(f"{ROOT}/sub-*/ses-presurgery/ieeg/*task-ictal*_ieeg.vhdr")})
    rows, soz_aucs = [], []
    for sid in subs:
        if norm_sid(sid) not in cl.index:
            continue
        soz = parse_contacts(cl.loc[norm_sid(sid), "soz_contacts"])
        bad = parse_contacts(cl.loc[norm_sid(sid), "bad_contacts"])
        if not soz:
            continue
        res = patient_fragility(ROOT, sid, soz, bad)
        if res is None:
            continue
        alln, fbar, inz = res
        ok = np.isfinite(fbar)
        if inz[ok].sum() == 0 or (~inz[ok]).sum() == 0:
            continue
        soz_auc = roc_auc_score(inz[ok], fbar[ok])
        out = str(cl.loc[norm_sid(sid), "outcome"]).strip().upper()
        eng = cl.loc[norm_sid(sid), "engel_score"]
        score = np.nanmean(fbar[inz]) - np.nanmean(fbar[~inz])   # SOZ - rest
        rows.append(dict(sid=sid, outcome=out, engel=eng, n_ch=len(alln),
                         n_soz=int(inz.sum()), soz_auc=round(soz_auc, 3),
                         soz_minus_rest=round(score, 4)))
        soz_aucs.append(soz_auc)
    R = pd.DataFrame(rows)
    R.to_csv("fragility_ds003029.csv", index=False)
    print(R.to_string(index=False))
    print(f"\nSOZ-localisation AUC: mean {np.mean(soz_aucs):.3f} "
          f"median {np.median(soz_aucs):.3f}  (n={len(soz_aucs)} patients)")
    suc = (R.outcome == "S").astype(int)
    if suc.nunique() > 1:
        # success patients should have fragile tissue inside the SOZ (removed) ->
        # higher SOZ-minus-rest predicts success
        auc = roc_auc_score(suc, R.soz_minus_rest)
        print(f"Outcome AUC (SOZ-minus-rest -> success): {auc:.3f}  "
              f"n={len(R)} S={suc.sum()} F={(suc==0).sum()}")


if __name__ == "__main__":
    main()
