"""Random-forest P(success), within-cohort CV and cross-cohort transfer, for
both the fragility MORF image and the synchronizability trajectory.

Reads the per-patient feature files saved by the run_*_morf_* scripts and reports
each measure's AUC within each cohort (stratified CV) and across cohorts (train on
one, test on the other). Apples-to-apples: the same 500-tree forest on both.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from fragility_morf import morf_cv_auc


def _load(path):
    d = np.load(path, allow_pickle=True)
    return np.where(np.isfinite(d["X"]), d["X"], 0.0), d["y"].astype(int)


def _transfer(Xa, ya, Xb, yb):
    rf = RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                random_state=0, n_jobs=-1).fit(Xa, ya)
    return roc_auc_score(yb, rf.predict_proba(Xb)[:, 1])


def report(name, li_path, hup_path):
    Xli, yli = _load(li_path)
    Xhup, yhup = _load(hup_path)
    print(f"\n{name}")
    print(f"  within-cohort CV : Li {morf_cv_auc(Xli, yli)[0]:.3f} (n={len(yli)}), "
          f"HUP {morf_cv_auc(Xhup, yhup)[0]:.3f} (n={len(yhup)})")
    print(f"  cross-cohort     : train Li->HUP {_transfer(Xli, yli, Xhup, yhup):.3f}, "
          f"train HUP->Li {_transfer(Xhup, yhup, Xli, yli):.3f}")


def main():
    report("fragility MORF random forest (20 x T quantile image)",
           "fragility_morf_ds003029.npz", "fragility_morf_ds004100.npz")
    report("synchronizability trajectory random forest (length-T series)",
           "sync_morf_ds003029.npz", "sync_morf_ds004100.npz")


if __name__ == "__main__":
    main()
