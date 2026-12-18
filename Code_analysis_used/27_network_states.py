#!/usr/bin/env python3
# Network state changes (hidden Markov model) per event.
# Input:
#   output/parcel_ts/ (02)
#   output/events_<dataset>.tsv (03)
#   output/cpm_events_filmfest.tsv (14)
# Output: output/network_states_<dataset>.tsv, network_states_models.tsv
# Run:    python3 27_network_states.py [--jobs N]


import importlib
import argparse
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PARCEL_DIR = os.environ.get("PARCEL_DIR", "output/parcel_ts")
OUT_DIR = os.environ.get("RESULTS_DIR", "output")
SHIFT = 3
EVENT_TR = 15
WIN = {"sherlock": 10, "filmfest": 6}
YEO = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
FILMFEST_15 = ["sub-%02d" % i for i in [1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]]
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]


def zt(X):
    X = pd.DataFrame(X).interpolate(limit_direction="both").values
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1)


def load(ds, sub, run):
    tag = "_crop" if ds == "sherlock" else ""
    f = os.path.join(PARCEL_DIR, ds, sub, f"{sub}_{run}{tag}_parcels216.tsv")
    return zt(pd.read_csv(f, sep="\t").values.astype(float)) if os.path.exists(f) else None


def hmm_job(args):
    key, D = args
    _m = importlib.import_module("17_hmm_boundaries")
    hmm_segment = _m.hmm_segment
    K = max(2, len(D) // EVENT_TR)
    return key, hmm_segment(D, K)[1]


def lag1(X):
    Z = X - X.mean(1, keepdims=True)
    Z /= np.where(Z.std(1, keepdims=True) > 0, Z.std(1, keepdims=True), 1)
    return np.nanmean(np.arctanh(np.clip((Z[:-1] * Z[1:]).mean(1), -.999999, .999999)))


def arousal(ds, ev):
    if ds == "sherlock":
        return ev[["event", "arousal_behav"]].rename(columns={"arousal_behav": "A"}), ["event"]
    cp = pd.read_csv(os.path.join(OUT_DIR, "cpm_events_filmfest.tsv"), sep="\t")
    for m in FAIR:
        cp[m] = cp.groupby("sub")[m].transform(lambda v: (v - v.mean()) / v.std())
    cp["ind"] = cp[FAIR].mean(1)
    s, n = cp.groupby("event")["ind"].transform("sum"), cp.groupby("event")["ind"].transform("count")
    cp["A"] = (s - cp["ind"]) / (n - 1)
    return cp[["sub", "event", "A"]], ["sub", "event"]


def run_ds(ds, jobs):
    lab = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    nidx = {n: np.where(lab["network"].values == n)[0] for n in YEO}
    ev = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    subs = sorted(d for d in os.listdir(os.path.join(PARCEL_DIR, ds)) if d.startswith("sub-"))
    if ds == "filmfest":
        subs = [s for s in subs if s in FILMFEST_15]
    runs = list(dict.fromkeys(ev.run))
    data = {(s, r): load(ds, s, r) for s in subs for r in runs}
    data = {k: v for k, v in data.items() if v is not None}
    print(f"{ds}: {len(subs)} subjects, {len(data)} runs, {len(ev)} events", flush=True)
    hb = {}
    if ds == "sherlock":
        tasks = [((s, r, n), data[(s, r)][:, nidx[n]]) for (s, r) in data for n in YEO]
        print(f"  {len(tasks)} HMMs on {jobs} processes ...", flush=True)
        with Pool(jobs) as pool:
            for i, (key, b) in enumerate(pool.imap_unordered(hmm_job, tasks)):
                hb[key] = b
                if (i + 1) % 50 == 0:
                    print(f"    {i + 1}/{len(tasks)}", flush=True)
    rows = []
    N = WIN[ds]
    for (s, r), X in data.items():
        for _, e in ev[ev.run == r].iterrows():
            a, b = int(e.start_tr) + SHIFT, int(e.end_tr) + SHIFT + 1
            if b > len(X) or b - a < max(5, N):
                continue
            blocks = [(i, i + N) for i in range(a, b - N + 1, N)]
            for n in YEO:
                row = dict(sub=s, event=e.event, network=n, length=b - a,
                           sim_lag1=np.nanmean([lag1(X[i:j][:, nidx[n]]) for i, j in blocks]))
                if (s, r, n) in hb:
                    h = hb[(s, r, n)]
                    row["rate"] = np.sum((h > a + 1) & (h < b - 1)) / (b - a)
                rows.append(row)
    D = pd.DataFrame(rows)
    A, on = arousal(ds, ev)
    D = D.merge(A, on=on)
    D.to_csv(os.path.join(OUT_DIR, f"network_states_{ds}.tsv"), sep="\t", index=False, float_format="%.5f")
    return D


def fdr(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    r = p[o] * len(p) / np.arange(1, len(p) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty_like(p)
    q[o] = np.minimum(r, 1)
    return q


def models(ds, D):
    import statsmodels.formula.api as smf
    out = []
    for meas in ["rate", "sim_lag1"]:
        if meas not in D:
            continue
        for n in YEO:
            d = D[D.network == n][["sub", meas, "A", "length"]].dropna().copy()
            for c in [meas, "A", "length"]:
                d[c] = (d[c] - d[c].mean()) / d[c].std()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = smf.mixedlm(f"{meas} ~ A + length", d, groups=d["sub"]).fit(reml=True)
            b, se = f.params["A"], f.bse["A"]
            out.append(dict(dataset=ds, measure=meas, network=n, beta=b, lo=b - 1.96 * se, hi=b + 1.96 * se,
                            p=f.pvalues["A"], n=len(d)))
    R = pd.DataFrame(out)
    R["q"] = np.nan
    for (dd, m), g in R.groupby(["dataset", "measure"]):
        R.loc[g.index, "q"] = fdr(g.p.values)
    return R


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="*", default=["sherlock", "filmfest"])
    p.add_argument("--jobs", type=int, default=16)
    args = p.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    R = pd.concat([models(ds, run_ds(ds, args.jobs)) for ds in args.datasets])
    R.to_csv(os.path.join(OUT_DIR, "network_states_models.tsv"), sep="\t", index=False, float_format="%.5f")
    pd.set_option("display.width", 200)
    print("\nArousal effect per network (z-scored beta, event length controlled; q = FDR over 7 networks):")
    print(R.round(4).to_string(index=False))
    print("\nSaved network_states_models.tsv")


if __name__ == "__main__":
    sys.exit(main())
