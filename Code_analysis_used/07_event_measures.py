#!/usr/bin/env python3
# Event measures: ISC by network, hippocampus and amygdala responses, boundary shift.
# Input:
#   output/parcel_ts/ (02)
#   output/events_<dataset>.tsv (03)
# Output: output/mechanisms_<dataset>[_win].tsv
# Run:    python3 07_event_measures.py sherlock|filmfest [--window N]

import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PARCEL_DIR = "output/parcel_ts"
OUT_DIR = "output"
SHIFT_TR = 3
MIN_TR = 5
OFFSET_POST = 4
OFFSET_PRE = 3
BOUND_K = 4
FILMFEST_15 = ["sub-%02d" % i for i in [1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]]
YEO = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def load_runs(ds, sub, runs):
    out = {}
    tag = "_crop" if ds == "sherlock" else ""
    for run in runs:
        f = os.path.join(PARCEL_DIR, ds, sub, f"{sub}_{run}{tag}_parcels216.tsv")
        if os.path.exists(f):
            ts = pd.read_csv(f, sep="\t").values.astype(float)
            out[run] = (ts - np.nanmean(ts, 0)) / np.nanstd(ts, 0)
    return out


def colcorr(a, b):
    a = a - np.nanmean(a, 0)
    b = b - np.nanmean(b, 0)
    num = np.nansum(a * b, 0)
    den = np.sqrt(np.nansum(a * a, 0) * np.nansum(b * b, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def patcorr(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    return np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 2 else np.nan


def fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["sherlock", "filmfest"])
    p.add_argument("--subjects", nargs="*")
    p.add_argument("--all-subjects", action="store_true", help="filmfest: use all 20, not the 15 used in the paper")
    p.add_argument("--window", type=int, default=0, help="equal-length blocks of N TRs (0 = whole event)")
    p.add_argument("--parcel-dir", default=None, help="parcel folder (default PARCEL_DIR)")
    p.add_argument("--tag", default="", help="output name suffix, e.g. _s5")
    args = p.parse_args()
    ds = args.dataset
    global PARCEL_DIR
    if args.parcel_dir:
        PARCEL_DIR = args.parcel_dir
    print("parcels from", PARCEL_DIR, "| window", args.window or "whole event")

    events = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    labels = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    net = labels["network"].values
    name = labels["name"].values
    cortex = np.where(net != "Subcortex")[0]
    groups = {"cortex": cortex}
    for n in YEO:
        groups[n] = np.where(net == n)[0]
    groups["amyg"] = np.where(pd.Series(name).str.contains("AMY"))[0]
    groups["hipp"] = np.where(pd.Series(name).str.contains("HIP"))[0]
    dmn = groups["Default"]

    subs = args.subjects or sorted(os.path.basename(x) for x in glob.glob(os.path.join(PARCEL_DIR, ds, "sub-*")))
    if ds == "filmfest" and not args.all_subjects and not args.subjects:
        subs = [s for s in subs if s in FILMFEST_15]
    runs = list(dict.fromkeys(events.run))
    data = {s: load_runs(ds, s, runs) for s in subs}
    print(f"{ds}: {len(subs)} subjects, {len(events)} events; ROI groups:",
          {k: len(v) for k, v in groups.items()})
    if len(subs) < 3:
        print("  note: fewer than 3 subjects -> ISC is computed but very noisy (test only)")

    rows = []
    ev_sorted = events.sort_values(["run", "start_tr"]).reset_index(drop=True)
    for i, ev in ev_sorted.iterrows():
        run = ev.run
        a, b = int(ev.start_tr) + SHIFT_TR, int(ev.end_tr) + SHIFT_TR + 1
        nxt = ev_sorted.iloc[i + 1] if i + 1 < len(ev_sorted) and ev_sorted.run[i + 1] == run else None
        have = [s for s in subs if run in data[s]]
        if not have:
            continue
        T = min(len(data[s][run]) for s in have)
        if b > T or b - a < max(MIN_TR, args.window):
            continue
        N = args.window or (b - a)
        blocks = [(i, i + N) for i in range(0, b - a - N + 1, N)]
        seg = {s: data[s][run][a:b] for s in have}
        total = sum(seg[s] for s in have)
        for s in have:
            X = seg[s]
            row = {"sub": s, "event": ev.event, "n_tr": b - a}
            if len(have) > 1:
                others = (total - X) / (len(have) - 1)
                z = np.nanmean([fz(colcorr(X[i:j], others[i:j])) for i, j in blocks], 0)
                for g, idx in groups.items():
                    row[f"ISC_{g}"] = np.nanmean(z[idx])
            ts = data[s][run]
            post = ts[b:b + OFFSET_POST]
            pre = ts[b - OFFSET_PRE:b]
            for g in ["hipp", "amyg"]:
                idx = groups[g]
                row[f"{g}_mean"] = np.nanmean(X[:, idx])
                row[f"{g}_offset"] = (np.nanmean(post[:, idx]) - np.nanmean(pre[:, idx])
                                      if len(post) == OFFSET_POST else np.nan)
            for g, idx in [("cortex", cortex), ("Default", dmn)]:
                val = np.nan
                if nxt is not None:
                    na = int(nxt.start_tr) + SHIFT_TR
                    if na + BOUND_K <= len(ts):
                        last = np.nanmean(X[-BOUND_K:, idx], 0)
                        first = np.nanmean(ts[na:na + BOUND_K, idx], 0)
                        val = 1 - patcorr(last, first)
                row[f"bshift_{g}"] = val
            st = []
            for i, j in blocks:
                C = np.corrcoef(X[i:j][:, cortex])
                iu = np.triu_indices_from(C, 1)
                st.append(np.nanmean(fz(C[iu])))
            row["stab_cortex"] = np.nanmean(st)
            row["n_windows"] = len(blocks)
            rows.append(row)
    df = pd.DataFrame(rows)
    f = os.path.join(OUT_DIR, f"mechanisms_{ds}{args.tag}{'_win' if args.window else ''}.tsv")
    df.to_csv(f, sep="\t", index=False, float_format="%.5f")
    print("Saved", f, df.shape)
    print(df.drop(columns=["sub", "event", "n_windows"]).describe().T[["mean", "std"]].round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
