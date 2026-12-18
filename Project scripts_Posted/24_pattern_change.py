#!/usr/bin/env python3
# Pattern change between successive TRs within events.
# Input:
#   output/parcel_ts/ (02)
#   output/events_<dataset>.tsv (03)
#   output/hmm_events_sherlock.tsv (17)
# Output: output/h4_check_<dataset>.tsv, h4_check_models.tsv
# Run:    python3 24_pattern_change.py [sherlock|filmfest]


import os
import sys
import warnings

import numpy as np
import pandas as pd

PARCEL_DIR = os.environ.get("PARCEL_DIR", "output/parcel_ts")
OUT_DIR = os.environ.get("RESULTS_DIR", "output")
SHIFT_TR = 3
WIN = {"sherlock": 10, "filmfest": 6}
FILMFEST_15 = ["sub-%02d" % i for i in [1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]]
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
MEAS = ["sim_lag1", "sim_lagmax", "sim_all", "persist", "sim_lag1_shared", "sim_lag1_idio", "amp"]


def fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def rowz(X):
    X = X - X.mean(1, keepdims=True)
    sd = X.std(1, keepdims=True)
    return X / np.where(sd > 0, sd, 1)


def lagsim(X, k):
    Z = rowz(X)
    if len(Z) <= k:
        return np.nan
    return np.nanmean(fz((Z[:-k] * Z[k:]).mean(1)))


def load_runs(ds, sub, runs):
    out = {}
    tag = "_crop" if ds == "sherlock" else ""
    for run in runs:
        f = os.path.join(PARCEL_DIR, ds, sub, f"{sub}_{run}{tag}_parcels216.tsv")
        if os.path.exists(f):
            ts = pd.read_csv(f, sep="\t").values.astype(float)
            out[run] = (ts - np.nanmean(ts, 0)) / np.nanstd(ts, 0)
    return out


def measures(ds):
    N = WIN[ds]
    ev = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    lab = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    cortex = np.where(lab["network"].values != "Subcortex")[0]
    subs = sorted(d for d in os.listdir(os.path.join(PARCEL_DIR, ds)) if d.startswith("sub-"))
    if ds == "filmfest":
        subs = [s for s in subs if s in FILMFEST_15]
    runs = list(dict.fromkeys(ev.run))
    data = {s: load_runs(ds, s, runs) for s in subs}
    print(f"{ds}: {len(subs)} subjects, {len(ev)} events, window {N} TRs")
    rows = []
    for _, e in ev.iterrows():
        a, b = int(e.start_tr) + SHIFT_TR, int(e.end_tr) + SHIFT_TR + 1
        have = [s for s in subs if e.run in data[s]]
        if len(have) < 3:
            continue
        T = min(len(data[s][e.run]) for s in have)
        if b > T or b - a < max(5, N):
            continue
        blocks = [(i, i + N) for i in range(0, b - a - N + 1, N)]
        seg = {s: np.nan_to_num(data[s][e.run][a:b][:, cortex]) for s in have}
        total = sum(seg.values())
        for s in have:
            X = seg[s]
            G = (total - X) / (len(have) - 1)
            I = X - G
            r = {"sub": s, "event": e.event, "n_tr": b - a, "n_windows": len(blocks)}
            r["sim_lag1"] = np.nanmean([lagsim(X[i:j], 1) for i, j in blocks])
            r["sim_lagmax"] = np.nanmean([lagsim(X[i:j], N - 1) for i, j in blocks])
            sa = []
            for i, j in blocks:
                C = np.corrcoef(X[i:j])
                sa.append(np.nanmean(fz(C[np.triu_indices_from(C, 1)])))
            r["sim_all"] = np.nanmean(sa)
            means = [X[i:j].mean(0) for i, j in blocks]
            r["persist"] = (np.nanmean([fz(np.corrcoef(means[k], means[k + 1])[0, 1]) for k in range(len(means) - 1)])
                            if len(means) > 1 else np.nan)
            r["sim_lag1_shared"] = np.nanmean([lagsim(G[i:j], 1) for i, j in blocks])
            r["sim_lag1_idio"] = np.nanmean([lagsim(I[i:j], 1) for i, j in blocks])
            r["amp"] = np.nanmean(X.std(1))
            rows.append(r)
    D = pd.DataFrame(rows)
    if ds == "sherlock":
        D = D.merge(ev[["event", "arousal_behav"]], on="event")
        D["A"] = D["arousal_behav"]
    else:
        cp = pd.read_csv(os.path.join(OUT_DIR, "cpm_events_filmfest.tsv"), sep="\t")
        for m in FAIR:
            cp[m] = cp.groupby("sub")[m].transform(lambda v: (v - v.mean()) / v.std())
        cp["ind"] = cp[FAIR].mean(1)
        s, n = cp.groupby("event")["ind"].transform("sum"), cp.groupby("event")["ind"].transform("count")
        cp["fair3_grp"] = (s - cp["ind"]) / (n - 1)
        D = D.merge(cp[["sub", "event", "fair3_grp"]], on=["sub", "event"])
        D["A"] = D["fair3_grp"]
    D.to_csv(os.path.join(OUT_DIR, f"h4_check_{ds}.tsv"), sep="\t", index=False, float_format="%.5f")
    print(f"  saved h4_check_{ds}.tsv {D.shape}")
    return D


def mixed(d, y, xs):
    import statsmodels.formula.api as smf
    d = d[[y] + xs + ["sub"]].dropna().copy()
    for c in [y] + xs:
        d[c] = (d[c] - d[c].mean()) / d[c].std()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = smf.mixedlm(f"{y} ~ " + " + ".join(xs), d, groups=d["sub"]).fit(reml=True)
    return {x: (f.params[x], f.bse[x], f.pvalues[x]) for x in xs}, len(d)


def main():
    dsets = sys.argv[1:] or ["sherlock", "filmfest"]
    out = []

    def add(ds, model, term, res, n):
        b, se, p = res[term]
        out.append(dict(dataset=ds, model=model, term=term, beta=round(b, 4), lo=round(b - 1.96 * se, 4),
                        hi=round(b + 1.96 * se, 4), p=float(f"{p:.2g}"), n=n))

    for ds in dsets:
        D = measures(ds)
        D["length"] = D["n_tr"]
        print(f"\n  {ds}: correlations between measures (subject x event):")
        print(D[MEAS].corr().round(2).to_string())
        for m in MEAS:
            res, n = mixed(D, m, ["A", "length"])
            add(ds, f"{m} ~ arousal + length", "A", res, n)
        if ds == "sherlock":
            H = pd.read_csv(os.path.join(OUT_DIR, "hmm_events_sherlock.tsv"), sep="\t")
            HM = H[["sub", "event", "rate"]].merge(D, on=["sub", "event"])
            for m in MEAS:
                res, n = mixed(HM, "rate", [m, "length"])
                add(ds, f"HMM rate ~ {m} + length", m, res, n)
                res, n = mixed(HM, "rate", ["A", m, "length"])
                add(ds, f"HMM rate ~ arousal + {m} + length", "A", res, n)
            res, n = mixed(HM, "rate", ["A", "length"])
            add(ds, "HMM rate ~ arousal + length (same rows)", "A", res, n)
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(OUT_DIR, "h4_check_models.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 200)
    print("\nMixed models (z-scored, random intercept per subject):")
    print(R.to_string(index=False))
    print("\nReading: (A) fast change in a held state if sim_lag1 drops but persist does not, the drop is in"
          "\nsim_lag1_shared rather than sim_lag1_idio, and HMM rate goes with persist rather than sim_lag1."
          "\nSaved h4_check_models.tsv")


if __name__ == "__main__":
    sys.exit(main())
