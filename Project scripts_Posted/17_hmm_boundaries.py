#!/usr/bin/env python3
# Neural event boundaries from a hidden Markov model (Sherlock).
# Input:
#   output/parcel_ts/sherlock/*_ga208.tsv, cpm_events_sherlock.tsv (14)
#   output/events_, recall_sherlock.tsv (03)
# Output: output/hmm_events_sherlock.tsv, hmm_bounds_sherlock.tsv, hmm_tests_sherlock.tsv
# Run:    python3 17_hmm_boundaries.py


import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

warnings.filterwarnings("ignore")
PARCEL_DIR = "output/parcel_ts/sherlock"
OUT_DIR = "output"
RUNS = ["task-sherlockPart1", "task-sherlockPart2"]
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
SHIFT = 3
EVENT_TR = 15
LAGS = np.arange(-15, 21)
PRE, POST = (LAGS >= -8) & (LAGS <= -1), (LAGS >= 0) & (LAGS <= 8)
N_PERM = 1000


def zrows(x):
    x = x - x.mean(1, keepdims=True)
    return x / np.where(x.std(1, keepdims=True) > 0, x.std(1, keepdims=True), 1)


def hmm_segment(D, K, n_iter=60):
    T, V = D.shape
    Dz = zrows(D)
    p_stay = 1 - K / T
    logP = np.full((K, K), -np.inf)
    for k in range(K):
        logP[k, k] = np.log(p_stay)
        if k + 1 < K:
            logP[k, k + 1] = np.log(1 - p_stay)
    seg = np.minimum((np.arange(T) * K) // T, K - 1)
    gamma = np.eye(K)[seg]
    best_ll, best_gamma = -np.inf, gamma
    for it in range(n_iter):
        M = (gamma.T @ D) / gamma.sum(0)[:, None]
        Mz = zrows(M)
        var = 4 * 0.98 ** it
        lp = (-0.5 * V * np.log(2 * np.pi * var) - 0.5 * ((Dz[:, None, :] - Mz[None]) ** 2).sum(2) / var) / V
        la = np.full((T, K), -np.inf)
        la[0, 0] = lp[0, 0]
        for t in range(1, T):
            la[t] = logsumexp(la[t - 1][:, None] + logP, axis=0) + lp[t]
        lb = np.full((T, K), -np.inf)
        lb[-1, -1] = 0.0
        for t in range(T - 2, -1, -1):
            lb[t] = logsumexp(logP + (lp[t + 1] + lb[t + 1])[None], axis=1)
        ll = logsumexp(la[-1] + lb[-1])
        g = la + lb
        gamma = np.exp(g - logsumexp(g, axis=1, keepdims=True))
        if ll < best_ll and it > 5:
            break
        if ll > best_ll:
            best_ll, best_gamma = ll, gamma
    ev = best_gamma.argmax(1)
    return best_gamma, np.where(np.diff(ev) > 0)[0] + 1


def clean(X):
    X = X[:, :200].astype(float)
    X = X[:, ~np.all(np.isnan(X), 0)]
    X = pd.DataFrame(X).interpolate(limit_direction="both").values
    return (X - X.mean(0)) / X.std(0)


def arousal(tc):
    z = {m: (tc[m] - tc[m].mean()) / tc[m].std() for m in FAIR + ["Movies"]}
    return {"fair3": np.nanmean([z[m].values for m in FAIR], 0), "Movies": z["Movies"].values}


def cut(x, t):
    idx = t + LAGS
    out = np.full(len(LAGS), np.nan)
    ok = (idx >= 0) & (idx < len(x))
    out[ok] = x[idx[ok]]
    return out


def main():
    rng = np.random.default_rng(1)
    ev = pd.read_csv(os.path.join(OUT_DIR, "events_sherlock.tsv"), sep="\t")
    data, ars = {}, {}
    for f in sorted(glob.glob(os.path.join(PARCEL_DIR, "sub-*", "*_crop_ga208.tsv"))):
        s = os.path.basename(f).split("_")[0]
        run = os.path.basename(f)[len(s) + 1:].replace("_crop_ga208.tsv", "")
        cf = os.path.join(OUT_DIR, "cpm_tc", "sherlock", f"{s}_{run}_cpm.tsv")
        if run in RUNS and os.path.exists(cf):
            data[(s, run)] = clean(pd.read_csv(f, sep="\t").values)
            ars[(s, run)] = arousal(pd.read_csv(cf, sep="\t"))
    subs = sorted({k[0] for k in data})
    print(f"Sherlock: {len(subs)} subjects, runs {RUNS}")
    tests, bounds = [], []

    print("\n=== Part 1: group HMM, K = annotated events per run ===")
    for run in RUNS:
        keys = [k for k in data if k[1] == run]
        L = min(len(data[k]) for k in keys)
        G = np.mean([data[k][:L] for k in keys], 0)
        ann = (ev[ev.run == run].sort_values("start_tr").start_tr.values + SHIFT).astype(int)
        ann = ann[(ann > 0) & (ann < L)][1:]
        K = len(ann) + 1
        _, hb = hmm_segment(G, K)
        bounds += [dict(sub="group", run=run, tr=int(t)) for t in hb]
        dist = lambda b: np.mean([np.min(np.abs(b - a)) for a in ann])
        obs = dist(hb)
        lens = np.diff(np.concatenate([[0], hb, [L]]))
        null = np.array([dist(np.cumsum(rng.permutation(lens))[:-1]) for _ in range(N_PERM)])
        p = (1 + np.sum(null <= obs)) / (N_PERM + 1)
        exact = np.mean([np.min(np.abs(hb - a)) <= 3 for a in ann])
        print(f"  {run}: K = {K}; mean distance annotated -> nearest HMM boundary {obs:.1f} TRs "
              f"(null {null.mean():.1f}, p {p:.3f}); {100 * exact:.0f}% of annotated boundaries within 3 TRs")
        tests.append(dict(part="1 group HMM match to annotated", run=run, value=round(obs, 2),
                          null=round(null.mean(), 2), p=round(p, 4), within3=round(exact, 3)))

    print(f"\n=== Part 2: subject HMMs, one event per ~{EVENT_TR} TRs ===")
    sb = {}
    for i, (key, D) in enumerate(sorted(data.items())):
        K = max(2, len(D) // EVENT_TR)
        _, hb = hmm_segment(D, K)
        sb[key] = hb
        bounds += [dict(sub=key[0], run=key[1], tr=int(t)) for t in hb]
        print(f"  {key[0]} {key[1]}: K = {K}, {len(hb)} boundaries", flush=True)
    pd.DataFrame(bounds).to_csv(os.path.join(OUT_DIR, "hmm_bounds_sherlock.tsv"), sep="\t", index=False)

    for m in ["fair3", "Movies"]:
        def change(shift=None):
            out = []
            for s in subs:
                cs = []
                for run in RUNS:
                    if (s, run) not in sb:
                        continue
                    x = ars[(s, run)][m]
                    b = sb[(s, run)] if shift is None else (sb[(s, run)] + shift[(s, run)]) % len(x)
                    cs += [cut(x, t) for t in b]
                C = np.nanmean(cs, 0)
                out.append(np.nanmean(C[POST]) - np.nanmean(C[PRE]))
            return np.array(out)
        obs = change()
        null = []
        for _ in range(N_PERM):
            sh = {k: rng.integers(20, len(ars[k][m]) - 20) for k in sb}
            null.append(np.nanmean(change(sh)))
        null = np.array(null)
        p = (1 + np.sum(np.abs(null) >= abs(np.nanmean(obs)))) / (N_PERM + 1)
        tt = stats.ttest_1samp(obs, 0, nan_policy="omit")
        print(f"  arousal around own HMM boundaries, {m}: change {np.nanmean(obs):+.3f} "
              f"(t {tt.statistic:.2f}, p {tt.pvalue:.2g}; shifted null p {p:.3f})")
        tests.append(dict(part="2a arousal change at subject HMM boundaries", run=m, value=round(np.nanmean(obs), 4),
                          null=round(null.mean(), 4), p=round(p, 4), t=round(tt.statistic, 2), p_t=float(f"{tt.pvalue:.2g}")))

    import statsmodels.formula.api as smf
    warnings.simplefilter("ignore")
    rows = []
    for (s, run), hb in sb.items():
        for _, e in ev[ev.run == run].iterrows():
            a, b = int(e.start_tr) + SHIFT, int(e.end_tr) + SHIFT + 1
            if b - a < 5:
                continue
            inner = np.sum((hb > a + 1) & (hb < b - 1))
            rows.append(dict(sub=s, event=e.event, n_tr=b - a, n_inner=int(inner), rate=inner / (b - a)))
    E = pd.DataFrame(rows)
    rc = pd.read_csv(os.path.join(OUT_DIR, "recall_sherlock.tsv"), sep="\t")
    cp = pd.read_csv(os.path.join(OUT_DIR, "cpm_events_sherlock.tsv"), sep="\t")
    for m in FAIR:
        cp[m] = cp.groupby("sub")[m].transform(lambda v: (v - v.mean()) / v.std())
    cp["cpm"] = cp[FAIR].mean(1)
    E = E.merge(ev[["event", "arousal_behav"]], on="event").merge(cp[["sub", "event", "cpm"]], on=["sub", "event"], how="left")
    E = E.merge(rc[["sub", "event", "recall_fidelity"]], on=["sub", "event"], how="left")
    E.to_csv(os.path.join(OUT_DIR, "hmm_events_sherlock.tsv"), sep="\t", index=False, float_format="%.5f")
    Z = E.copy()
    for c in ["rate", "arousal_behav", "cpm", "n_tr", "recall_fidelity"]:
        Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
    print(f"\n  Boundary rate inside annotated events: {E.n_inner.mean():.2f} boundaries per event, "
          f"{E.rate.mean():.3f} per TR ({E['sub'].nunique()} subjects, {E.event.nunique()} events)")
    for src in ["arousal_behav", "cpm"]:
        d = Z.dropna(subset=[src, "rate", "recall_fidelity"])
        f1 = smf.mixedlm(f"rate ~ {src} + n_tr", d, groups=d["sub"]).fit()
        f2 = smf.mixedlm(f"recall_fidelity ~ {src} + rate + n_tr", d, groups=d["sub"]).fit()
        for lab, fit, term in [("rate ~ arousal", f1, src), ("recall ~ rate | arousal", f2, "rate"),
                               ("recall ~ arousal | rate", f2, src)]:
            b, se, p = fit.params[term], fit.bse[term], fit.pvalues[term]
            print(f"  {src:13s} {lab:24s} b = {b:+.3f} [{b - 1.96 * se:+.3f}, {b + 1.96 * se:+.3f}], p = {p:.2g}")
            tests.append(dict(part="2b " + lab, run=src, value=round(b, 4), lo=round(b - 1.96 * se, 4),
                              hi=round(b + 1.96 * se, 4), p=float(f"{p:.2g}")))
    pd.DataFrame(tests).to_csv(os.path.join(OUT_DIR, "hmm_tests_sherlock.tsv"), sep="\t", index=False)
    print("\nSaved hmm_bounds_sherlock.tsv, hmm_events_sherlock.tsv, hmm_tests_sherlock.tsv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
