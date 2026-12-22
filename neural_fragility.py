"""Neural fragility (Li et al., Nature Neuroscience 2021) from scratch.

For each short window the channels are modelled as a linear system
`x(t+1) = A x(t)`, with `A` fit by least squares. The fragility of a channel
is the size of the smallest perturbation to that channel's row of `A` that
makes the system marginally stable (an eigenvalue on the unit circle): a
channel that needs only a tiny perturbation to destabilise the network is
"fragile". Values are normalised per time window so the most fragile channel
is ~1.

This is a transparent re-implementation of the published algorithm; it depends
on nothing but numpy.
"""
import numpy as np


def _row_min_norm(A, lams):
    """For every channel i, the minimum 2-norm row perturbation that places an
    eigenvalue of A on the unit circle, searched over the candidate points
    ``lams`` (|lam| = 1). Returns one fragility value per channel."""
    n = A.shape[0]
    mu, V = np.linalg.eig(A)
    try:
        Vinv = np.linalg.inv(V)
    except np.linalg.LinAlgError:
        return np.full(n, np.nan)
    best = np.full(n, np.inf)
    for lam in lams:
        d = 1.0 / (lam - mu)                 # (n,)
        M = (V * d) @ Vinv                   # (lam I - A)^{-1}, columns are v_i
        Re = M.real
        Im = M.imag
        a = (Re * Re).sum(0)                 # Re(v_i) . Re(v_i)
        b = (Im * Im).sum(0)                 # Im(v_i) . Im(v_i)
        c = (Re * Im).sum(0)                 # Re(v_i) . Im(v_i)
        det = a * b - c * c
        # min ||delta||^2 for real delta with delta^T v_i = 1 (a complex eq):
        #   general (lam complex): b / det
        #   lam on the real axis (Im(v) ~ 0): 1 / a
        with np.errstate(divide="ignore", invalid="ignore"):
            n2_cplx = b / det
            n2_real = 1.0 / a
        real_like = b <= 1e-12 * a           # Im(v_i) negligible
        norm2 = np.where(real_like, n2_real, n2_cplx)
        ok = np.isfinite(norm2) & (norm2 > 0) & (real_like | (det > 1e-18))
        nrm = np.where(ok, np.sqrt(np.where(ok, norm2, 1.0)), np.inf)
        best = np.minimum(best, nrm)
    return best


def fragility_matrix(X, fs, win=0.5, step=0.25, n_lam=100, ridge=1e-4):
    """Channel x window normalised fragility.

    X : (n_channels, n_times), common-average referenced beforehand (NOT
    per-channel z-scored -- z-scoring removes the amplitude information the
    measure relies on and destroys localisation).

    Each window's state-transition matrix A is fit by (ridge) least squares and,
    following Li et al., scaled to be marginally stable before perturbation. The
    fragility of channel i is the min-norm perturbation of column i of A (the
    node's outgoing influence) that places an eigenvalue on the unit circle.
    """
    n, T = X.shape
    w = max(int(round(win * fs)), n + 2)
    s = int(round(step * fs))
    starts = list(range(0, max(T - w, 1), s))
    omega = np.linspace(0, np.pi, n_lam)
    lams = np.exp(1j * omega)
    F = np.full((n, len(starts)), np.nan)
    eye = ridge * np.eye(n)
    for wi, t0 in enumerate(starts):
        seg = X[:, t0:t0 + w]
        X1 = seg[:, :-1]
        X2 = seg[:, 1:]
        G = X1 @ X1.T + eye
        try:
            A = X2 @ X1.T @ np.linalg.inv(G)
        except np.linalg.LinAlgError:
            continue
        rho = np.max(np.abs(np.linalg.eigvals(A)))   # enforce a stable system
        if rho >= 1.0:                                # before perturbing
            A = A / rho * 0.99
        F[:, wi] = _row_min_norm(A.T, lams)           # column (outgoing) perturbation
    # normalise per window (Li et al.): least fragile -> 0, most fragile -> ~1
    cmax = np.nanmax(F, 0, keepdims=True)
    Fn = (cmax - F) / (cmax + 1e-12)
    return Fn


def prep(X, fs, target_fs=500.0, car=True):
    """Optional common-average reference and downsample. No per-channel z-score
    (z-scoring per channel removes the amplitude information the measure relies on
    and destroys localisation).

    The reference choice matters: on these public cohorts CAR and no-CAR give
    similar, modest localisation (see the README CAR-vs-none table), with CAR a
    touch closer to the authors' own values; the flag reports the sensitivity.
    """
    from scipy.signal import decimate
    X = np.asarray(X, float)
    if car:
        X = X - np.nanmean(X, 0, keepdims=True)
    if fs > target_fs * 1.5:
        q = int(round(fs / target_fs))
        X = decimate(X, q, axis=1, ftype="iir", zero_phase=True)
        fs = fs / q
    return X, fs
