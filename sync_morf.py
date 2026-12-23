"""Synchronizability -> P(success) random forest, apples-to-apples with the
fragility MORF random forest.

Fragility reduces each patient to a 20 x T image of per-contact quantiles;
synchronizability is a whole-network scalar per time window, so its natural
analogue is the synchronizability *time course* around onset (one value per
window) rather than the single pre-to-ictal drop. Each patient becomes a length-T
vector of the synchronizability trajectory over the compared window ([-PRE, POST]
seconds), classified by the same 500-tree random forest and scored by CV.
"""
import numpy as np

T_SYNC = 40
GRID = np.linspace(-60.0, 60.0, T_SYNC)     # compared window: PRE=POST=60 s


def series_feature(s, ts):
    """synchronizability series ``s`` at relative times ``ts`` (s) -> length-T
    vector resampled onto the compared window, or None if too sparse."""
    s = np.asarray(s, float); ts = np.asarray(ts, float)
    ok = np.isfinite(s) & (ts >= -65) & (ts <= 65)
    if ok.sum() < 5:
        return None
    return np.interp(GRID, ts[ok], s[ok])
