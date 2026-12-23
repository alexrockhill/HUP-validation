"""P(good surgical candidate) from pre-treatment iEEG features alone (ds004100).

The point of sections 1-4 is that an outcome model is only valid inside the
patient population it was validated on. This script estimates, from the implant
and the ictal recording alone (no treated zone, no algorithm-specific feature),
how good a surgical candidate each patient is, so cases can be routed into the
focal and multifocal arms before an outcome model is applied.

Three pre-treatment features, all available before any resection or ablation:
  side      laterality of the implant: fraction of recording contacts in the
            right hemisphere folded to |0.5 - frac_right| * 2, so 0 = bilateral
            (both hemispheres sampled) and 1 = fully unilateral.
  n_ch      number of good recording contacts (implant extent).
  n_beta    number of contacts whose beta (13-30 Hz) power changes by more than
            a factor of two from the 60 s before onset to the 20 s after it
            (the spatial extent of ictal beta involvement).

Target: good outcome = Engel I. Model: logistic regression, leave-one-out, with
the score read as P(good surgical candidate). A low score flags a patient whose
pre-treatment picture (bilateral, large implant, widespread ictal beta) is unlike
the focal, unilateral candidates the outcome models were validated on.
"""
import os, re, glob, warnings
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import welch
import mne
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

DS = os.environ.get("DS004100_ROOT", "/mnt/volume_nyc3_1784915586644/hdv-cases/kini/ds004100")
PRE, POST = 60.0, 20.0          # seconds before / after onset
BETA = (13.0, 30.0)
BETA_FACTOR = 2.0               # a "change" is a >2x power ratio either way
MIN_CH = 8


def _good_channels(base):
    ch = pd.read_csv(base + "_channels.tsv", sep="\t", encoding="utf-8-sig")
    good = (ch["status"].astype(str).str.lower() == "good") & \
           ch["type"].astype(str).str.upper().isin(["SEEG", "ECOG"])
    return ch.loc[good, "name"].tolist()


def _onset(base):
    ev = pd.read_csv(base + "_events.tsv", sep="\t", encoding="utf-8-sig")
    ev = ev[ev["trial_type"].astype(str).str.contains("onset", case=False, na=False)]
    return float(ev["onset"].iloc[0]) if len(ev) else None


def _side(folder, names):
    """|0.5 - frac_right| * 2 over contacts with coordinates; 1 = unilateral."""
    efs = glob.glob(os.path.join(folder, "**", "*electrodes.tsv"), recursive=True)
    if not efs:
        return np.nan
    e = pd.read_csv(efs[0], sep="\t", encoding="utf-8-sig")
    e = e[e["name"].isin(names)].copy()
    e["x"] = pd.to_numeric(e["x"], errors="coerce")
    e = e.dropna(subset=["x"])
    if len(e) < MIN_CH:
        return np.nan
    frac_right = float((e["x"] > 0).mean())
    return abs(0.5 - frac_right) * 2.0


def _patient(args):
    pid, folder = args
    warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
    edfs = sorted(glob.glob(os.path.join(folder, "**", "*task-ictal*_ieeg.edf"), recursive=True))
    for edf in edfs:
        base = edf[: -len("_ieeg.edf")]
        try:
            names = _good_channels(base)
            onset = _onset(base)
            if onset is None or len(names) < MIN_CH:
                continue
            raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
            fs = float(raw.info["sfreq"])
            picks = [raw.ch_names.index(n) for n in names if n in raw.ch_names]
            if len(picks) < MIN_CH:
                continue
            dur = raw.n_times / fs
            if onset + POST > dur or onset - PRE < 0:
                continue
            pre = raw.get_data(picks=picks, start=int((onset - PRE) * fs), stop=int(onset * fs))
            post = raw.get_data(picks=picks, start=int(onset * fs), stop=int((onset + POST) * fs))
            nper = int(min(fs, pre.shape[1], post.shape[1]))
            fpre, Ppre = welch(pre, fs=fs, nperseg=nper, axis=1)
            fpost, Ppost = welch(post, fs=fs, nperseg=nper, axis=1)
            b = (fpre >= BETA[0]) & (fpre <= BETA[1])
            bp_pre = Ppre[:, b].mean(1); bp_post = Ppost[:, b].mean(1)
            ok = (bp_pre > 0) & (bp_post > 0)
            lr = np.log2(bp_post[ok] / bp_pre[ok])
            n_beta = int((np.abs(lr) > np.log2(BETA_FACTOR)).sum())
            return (pid, _side(folder, names), len(picks), n_beta)
        except Exception:
            continue
    return (pid, np.nan, np.nan, np.nan)


def main():
    part = pd.read_csv(os.path.join(DS, "participants.tsv"), sep="\t", encoding="utf-8-sig")
    part = part[part["engel"].notna()].copy()
    part["good"] = (part["engel"].astype(str).str[0].astype(int) == 1).astype(int)
    jobs = [(p, os.path.join(DS, p)) for p in part["participant_id"]]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(_patient, jobs))
    f = pd.DataFrame(rows, columns=["participant_id", "side", "n_ch", "n_beta"])
    t = part.merge(f, on="participant_id").dropna(subset=["side", "n_ch", "n_beta"]).reset_index(drop=True)
    # beta involvement as a fraction of the implant: focality independent of size
    t["beta_frac"] = t["n_beta"] / t["n_ch"]
    y = t["good"].to_numpy(int)

    # a-priori focality / candidacy score (no fitting): unilateral + small + focal
    def z(x):
        x = x.to_numpy(float)
        return (x - x.mean()) / x.std()
    t["candidacy"] = z(t["side"]) - z(t["n_ch"]) - z(t["beta_frac"])

    # fitted comparison: leave-one-out L2 logistic on the same three features
    X = t[["side", "n_ch", "beta_frac"]].to_numpy(float)
    p = np.full(len(t), np.nan)
    for i in range(len(t)):
        tr = np.arange(len(t)) != i
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
        m.fit(X[tr], y[tr])
        p[i] = m.predict_proba(X[i:i + 1])[0, 1]
    t["p_good_candidate_loo"] = p

    cols = ["participant_id", "engel", "implant", "target", "lesion_status",
            "side", "n_ch", "n_beta", "beta_frac", "candidacy", "good"]
    print(t[cols].round(3).to_string(index=False))
    print(f"\nn = {len(t)} patients ({int(y.sum())} good / {int((1 - y).sum())} not)")
    print("univariate AUC vs good outcome (oriented so larger = better candidate):")
    print(f"  implant size (smaller better)   {roc_auc_score(y, -t['n_ch']):.3f}")
    print(f"  ictal beta focality (fewer)     {roc_auc_score(y, -t['beta_frac']):.3f}")
    print(f"  implant laterality (unilateral) {roc_auc_score(y, t['side']):.3f}")
    print(f"  focality score (a-priori)       {roc_auc_score(y, t['candidacy']):.3f}")
    les = (t["lesion_status"].astype(str) == "LESIONAL").astype(int)
    print(f"  [reference] lesional on MRI     {roc_auc_score(y, les):.3f}")
    print(f"\nfitted LOO logistic P(good candidate) AUC = {roc_auc_score(y, p):.3f} "
          f"(no gain: collinear features, n={len(t)})")
    # routing: the two arms by candidacy tertile
    t["arm"] = pd.qcut(t["candidacy"], 3, labels=["multifocal", "mid", "focal"])
    g = t.groupby("arm", observed=True).agg(
        n=("good", "size"), median_contacts=("n_ch", "median"),
        beta_involvement=("beta_frac", "mean"), unilateral=("side", "mean"),
        success=("good", "mean"))
    print("\nsurgical success by candidacy tertile (the two routing arms):")
    print(g.round(2).to_string())
    t.to_csv("candidacy_ds004100.csv", index=False)
    print("wrote candidacy_ds004100.csv")


if __name__ == "__main__":
    main()
