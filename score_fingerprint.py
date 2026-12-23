"""Score the Grinenko-fingerprint descriptors: within-cohort (leave-one-subject-
out) and cross-cohort (train on one cohort, test on the other) SOZ-localization,
plus a per-patient outcome AUC. Reads the descriptor CSVs written by
run_fingerprint_ds003029.py and run_fingerprint_ds004100.py.
"""
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

DNAMES = ["n_bands", "fmax", "fmin", "area", "intensity",
          "supp_depth", "supp_frac", "spikes", "spike_str"]


def svc():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))


def loso(df, target="soz"):
    """Leave-one-subject-out per-contact decision scores on one cohort."""
    X, y, g = df[DNAMES].values, df[target].values, df["sid"].values
    pred = np.full(len(df), np.nan)
    for s in np.unique(g):
        tr, te = g != s, g == s
        if len(np.unique(y[tr])) < 2:
            continue
        clf = svc().fit(X[tr], y[tr])
        pred[te] = clf.decision_function(X[te])
    return pred


def cross(train, test, target="soz"):
    """Train on the whole `train` cohort, score every contact of `test`."""
    clf = svc().fit(train[DNAMES].values, train["soz"].values)
    return clf.decision_function(test[DNAMES].values)


def per_subject_loc(df, score, target="soz", mask=None):
    df = df.assign(_s=score)
    if mask is not None:
        df = df[mask]
    aucs = []
    for _, gg in df.dropna(subset=["_s"]).groupby("sid"):
        if gg[target].nunique() == 2:
            aucs.append(roc_auc_score(gg[target], gg["_s"]))
    return np.mean(aucs), np.median(aucs), len(aucs)


def outcome_auc(df, score, zone="soz"):
    """Per-patient (mean fingerprint score in zone - outside) vs seizure-free."""
    df = df.assign(_s=score).dropna(subset=["_s"])
    rows = []
    for sid, g in df.groupby("sid"):
        inz = g[zone] == 1
        if inz.any() and (~inz).any():
            rows.append((sid, g.success.iloc[0],
                         g._s[inz].mean() - g._s[~inz].mean()))
    r = pd.DataFrame(rows, columns=["sid", "success", "sep"])
    if r.success.nunique() < 2:
        return None
    return roc_auc_score(r.success, r.sep), len(r), int(r.success.sum())


def main():
    li = pd.read_csv("fingerprint_ds003029.csv")
    hup = pd.read_csv("fingerprint_ds004100.csv")
    print(f"Li (ds003029): {li.sid.nunique()} subj, {len(li)} contacts")
    print(f"HUP (ds004100): {hup.sid.nunique()} subj, {len(hup)} contacts\n")

    print("== Within-cohort, leave-one-subject-out (SOZ localization) ==")
    for name, d in [("Li  ", li), ("HUP ", hup)]:
        m, md, n = per_subject_loc(d, loso(d))
        print(f"  {name}: mean {m:.3f} median {md:.3f} (n={n})")
    ecog = hup.implant.str.contains("ECOG", na=False)
    m, md, n = per_subject_loc(hup, loso(hup), mask=ecog)
    print(f"  HUP ECoG subset: mean {m:.3f} median {md:.3f} (n={n})")
    m, md, n = per_subject_loc(hup, loso(hup, "resected"), target="resected")
    print(f"  HUP (resected/TZ target): mean {m:.3f} median {md:.3f} (n={n})")

    print("\n== Cross-cohort transfer (train -> test, SOZ localization) ==")
    m, md, n = per_subject_loc(hup, cross(li, hup))
    print(f"  train Li  -> test HUP: mean {m:.3f} median {md:.3f} (n={n})")
    m, md, n = per_subject_loc(li, cross(hup, li))
    print(f"  train HUP -> test Li : mean {m:.3f} median {md:.3f} (n={n})")

    print("\n== Outcome AUC (seizure-free vs not; SOZ fingerprint separation) ==")
    o = outcome_auc(hup, loso(hup))
    if o:
        print(f"  HUP (within-cohort LOSO): {o[0]:.3f}  n={o[1]} S={o[2]}")
    o = outcome_auc(hup, cross(li, hup))
    if o:
        print(f"  HUP (train-Li transfer):  {o[0]:.3f}  n={o[1]} S={o[2]}")


if __name__ == "__main__":
    main()
