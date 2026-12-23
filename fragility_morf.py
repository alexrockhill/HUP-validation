"""Fragility -> P(success) with the Li et al. (arXiv:1909.11799, MORF) feature
map and a random forest.

Each patient is reduced to a fixed 20 x T image of neural-fragility *quantiles*:
at each of T time points around seizure onset, ten quantiles of the fragility
distribution over contacts inside the clinical SOZ and ten over the contacts
outside it. Quantiles make patients with very different electrode counts
comparable (the paper's 30-150 range). The flattened image is classified by a
random forest (500 trees, max_features='sqrt'); the forest's class posterior is
P(success), scored by stratified cross-validation.

This replaces the simple zone-minus-rest contrast used elsewhere with the
modelling layer the published 0.89 actually depends on. Shared helpers only; the
per-cohort scripts build the (heatmap, soz) inputs and call `morf_features` /
`morf_cv_auc`.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

N_QUANTILES = 10            # per group (SOZ, non-SOZ) -> 20 rows
T_POINTS = 40              # fixed time points after resampling the peri-onset window
QS = np.linspace(0.0, 1.0, N_QUANTILES)


def _resample_time(F, T=T_POINTS):
    """Linearly resample a (channels, windows) heatmap to (channels, T) in time."""
    n, w = F.shape
    if w == T:
        return F
    xp = np.linspace(0.0, 1.0, w)
    xq = np.linspace(0.0, 1.0, T)
    return np.vstack([np.interp(xq, xp, F[i]) for i in range(n)])


def morf_features(F, soz_mask, T=T_POINTS):
    """(channels, windows) fragility heatmap + boolean SOZ mask -> length-(20*T)
    vector of per-time quantiles for the SOZ and non-SOZ groups.

    F should already be restricted to the peri-onset window to be resampled. A
    group with no contacts contributes NaNs (patients missing a group are dropped
    by the caller)."""
    Ft = _resample_time(np.asarray(F, float), T)
    soz_mask = np.asarray(soz_mask, bool)
    rows = []
    for grp in (soz_mask, ~soz_mask):
        if grp.sum() == 0:
            rows.append(np.full((N_QUANTILES, T), np.nan))
            continue
        G = Ft[grp]                                  # (n_grp, T)
        rows.append(np.nanquantile(G, QS, axis=0))   # (N_QUANTILES, T)
    return np.vstack(rows).ravel()                   # (20*T,)


def morf_cv_auc(X, y, n_trees=500, folds=10, seed=0):
    """Stratified cross-validated P(success) and its AUC. Returns (auc, p)."""
    X = np.asarray(X, float)
    X = np.where(np.isfinite(X), X, 0.0)
    y = np.asarray(y, int)
    k = min(folds, np.bincount(y).min())
    cv = StratifiedKFold(n_splits=max(2, k), shuffle=True, random_state=seed)
    rf = RandomForestClassifier(n_estimators=n_trees, max_features="sqrt",
                                random_state=seed, n_jobs=-1)
    p = cross_val_predict(rf, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p), p
