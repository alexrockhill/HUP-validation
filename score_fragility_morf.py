"""Fragility MORF random forest: within-cohort CV and cross-cohort transfer.

Reads the per-patient quantile images saved by run_fragility_morf_ds004100.py and
run_fragility_morf_ds003029.py and reports P(success) AUC within each cohort
(stratified CV) and across cohorts (train on one, test on the other).
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from fragility_morf import morf_cv_auc


def _load(path):
    d = np.load(path, allow_pickle=True)
    X = np.where(np.isfinite(d["X"]), d["X"], 0.0)
    return X, d["y"].astype(int)


def _transfer(Xa, ya, Xb, yb):
    rf = RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                random_state=0, n_jobs=-1).fit(Xa, ya)
    return roc_auc_score(yb, rf.predict_proba(Xb)[:, 1])


def main():
    Xli, yli = _load("fragility_morf_ds003029.npz")
    Xhup, yhup = _load("fragility_morf_ds004100.npz")
    print("within-cohort P(success) AUC (stratified CV):")
    print(f"  Li  (ds003029, home of fragility) : {morf_cv_auc(Xli, yli)[0]:.3f}  n={len(yli)}")
    print(f"  HUP (ds004100)                    : {morf_cv_auc(Xhup, yhup)[0]:.3f}  n={len(yhup)}")
    print("cross-cohort transfer:")
    print(f"  train Li  -> test HUP : {_transfer(Xli, yli, Xhup, yhup):.3f}")
    print(f"  train HUP -> test Li  : {_transfer(Xhup, yhup, Xli, yli):.3f}")


if __name__ == "__main__":
    main()
