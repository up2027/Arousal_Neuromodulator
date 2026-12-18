#!/usr/bin/env python3
# Network integration (participation coefficient, Louvain) per event or window.
# Input:
#   output/parcel_ts/ (02)
#   output/events_<dataset>.tsv (03)
# Output: output/integration_<dataset>_thr015[_win].tsv
# Run:    OMP_NUM_THREADS=1 python3 04_network_integration.py sherlock|filmfest [--window N] [--jobs N]

import argparse
import glob
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import bct

PARCEL_DIR = "output/parcel_ts"
OUT_DIR = "output"
SHIFT_TR = 3
MIN_TR = 5
FILMFEST_15 = ["sub-%02d" % i for i in [1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]]
NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortex"]


def consensus_louvain(W, n_iter, rng):
    n = W.shape[0]
    parts = np.zeros((n_iter, n), dtype=np.int32)
    for i in range(n_iter):
        ci, _ = bct.community_louvain(W, gamma=1, seed=int(rng.integers(1 << 31)))
        _, first = np.unique(ci, return_index=True)
        order = np.argsort(first)
        lut = np.zeros(ci.max() + 1, dtype=np.int32)
        lut[np.unique(ci)[order]] = np.arange(1, len(order) + 1)
        parts[i] = lut[ci]
    uniq, counts = np.unique(parts, axis=0, return_counts=True)
    return uniq[np.argmax(counts)]


def modularity(W, ci):
    k = W.sum(1)
    m2 = k.sum()
    same = ci[:, None] == ci[None, :]
    return float(((W - np.outer(k, k) / m2) * same).sum() / m2)


def event_graph(X, thr):
    good_tr = ~np.isnan(X[:, ~np.isnan(X).all(axis=0)]).any(axis=1)
    X = X[good_tr]
    if X.shape[0] < MIN_TR:
        return None
    C = np.corrcoef(X.T)
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 0)
    Z = np.arctanh(np.clip(C, -0.999999, 0.999999))
    Wt = bct.threshold_proportional(Z, thr)
    return (Wt > 0).astype(float)


def run_subject(job):
    ds, sub, events, labels, args, seed = job
    rng = np.random.default_rng(seed)
    net_of_roi = labels["network"].values
    yeo_ci = np.array([NETWORKS.index(n) + 1 for n in net_of_roi])
    out = []
    cache = {}
    for _, ev in events.iterrows():
        run = ev.run
        if run not in cache:
            tag = "_crop" if ds == "sherlock" else ""
            f = os.path.join(args.parcel_dir or PARCEL_DIR, ds, sub, f"{sub}_{run}{tag}_parcels216.tsv")
            if not os.path.exists(f):
                cache[run] = None
            else:
                ts = pd.read_csv(f, sep="\t").values.astype(float)
                ts = (ts - np.nanmean(ts, 0)) / np.nanstd(ts, 0)
                cache[run] = ts
        ts = cache[run]
        if ts is None:
            continue
        a, b = int(ev.start_tr) + SHIFT_TR, int(ev.end_tr) + SHIFT_TR + 1
        if a >= len(ts):
            continue
        seg = ts[a:min(b, len(ts))]
        if args.window:
            N = args.window
            pieces = [seg[i:i + N] for i in range(0, len(seg) - N + 1, N)]
        else:
            pieces = [seg]
        rows = []
        for X in pieces:
            W = event_graph(X, args.threshold)
            if W is None or W.sum() == 0:
                continue
            ci = consensus_louvain(W, args.n_iter, rng)
            P = bct.participation_coef(W, ci)
            P_yeo = bct.participation_coef(W, yeo_ci)
            r = {"PC_avg": P.mean(), "Q": modularity(W, ci), "n_modules": int(ci.max()),
                 "Eg": bct.efficiency_bin(W), "PC_yeo_avg": P_yeo.mean()}
            for n in NETWORKS:
                r[f"PC_{n}"] = P[net_of_roi == n].mean()
            rows.append(r)
        if not rows:
            continue
        row = {"sub": sub, "event": ev.event, "n_tr": b - a, "n_windows": len(rows)}
        row.update(pd.DataFrame(rows).mean().to_dict())
        out.append(row)
    print(f"  {sub}: {len(out)} events", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["sherlock", "filmfest"])
    p.add_argument("--subjects", nargs="*")
    p.add_argument("--all-subjects", action="store_true", help="filmfest: use all 20, not the 15 used in the paper")
    p.add_argument("--threshold", type=float, default=0.15, help="proportion of edges kept (.15 in the paper)")
    p.add_argument("--n-iter", type=int, default=1000, help="Louvain repetitions (1000 in the paper)")
    p.add_argument("--jobs", type=int, default=8, help="subjects processed in parallel")
    p.add_argument("--window", type=int, default=0,
                   help="equal-length control: compute the graph on blocks of exactly N TRs and average "
                        "(e.g. 10 for sherlock, 6 for filmfest). Output gets the suffix _win.")
    p.add_argument("--parcel-dir", default=None, help="parcel folder (default PARCEL_DIR), e.g. 5 mm parcels")
    p.add_argument("--tag", default="", help="output name suffix, e.g. _s5")
    args = p.parse_args()
    global PARCEL_DIR
    if args.parcel_dir:
        PARCEL_DIR = args.parcel_dir
    print("parcels from", PARCEL_DIR, flush=True)

    events = pd.read_csv(os.path.join(OUT_DIR, f"events_{args.dataset}.tsv"), sep="\t")
    labels = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    subs = args.subjects or sorted(os.path.basename(x) for x in glob.glob(os.path.join(PARCEL_DIR, args.dataset, "sub-*")))
    if args.dataset == "filmfest" and not args.all_subjects and not args.subjects:
        subs = [s for s in subs if s in FILMFEST_15]
    print(f"{args.dataset}: {len(subs)} subjects, {len(events)} events, threshold {args.threshold}, "
          f"{args.n_iter} Louvain runs" + (f", windows of {args.window} TRs" if args.window else ""))
    jobs = [(args.dataset, s, events, labels, args, 1000 + i) for i, s in enumerate(subs)]
    with Pool(min(args.jobs, len(jobs))) as pool:
        res = pool.map(run_subject, jobs)
    df = pd.DataFrame([r for rr in res for r in rr])
    thr = f"{int(round(args.threshold * 100)):03d}"
    win = "_win" if args.window else ""
    f = os.path.join(OUT_DIR, f"integration_{args.dataset}_thr{thr}{args.tag}{win}.tsv")
    df.to_csv(f, sep="\t", index=False, float_format="%.5f")
    print("Saved", f, df.shape)


if __name__ == "__main__":
    sys.exit(main())
