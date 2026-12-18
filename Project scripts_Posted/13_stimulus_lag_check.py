#!/usr/bin/env python3
# Check the time alignment of the film features with brain activity.
# Input:
#   output/features_sherlock_tr.tsv (11)
#   output/parcel_ts/sherlock (02)
# Output: console
# Run:    python3 13_stimulus_lag_check.py


import os
import warnings
from math import gamma as G

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
OUT_DIR = "output"
PARCEL_DIR = "output/parcel_ts"
RUN, TR = "task-sherlockPart1", 1.5


def hrf(tr, length=32.0):
    t = np.arange(0, length, tr)
    h = t ** 5 * np.exp(-t) / G(6) - t ** 15 * np.exp(-t) / G(16) / 6.0
    return h / h.sum()


g = pd.read_csv(os.path.join(OUT_DIR, "features_sherlock_tr.tsv"), sep="\t")
labels = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
ts = []
for s in sorted(d for d in os.listdir(os.path.join(PARCEL_DIR, "sherlock")) if d.startswith("sub-")):
    f = os.path.join(PARCEL_DIR, "sherlock", s, f"{s}_{RUN}_crop_parcels216.tsv")
    if os.path.exists(f):
        x = pd.read_csv(f, sep="\t").values.astype(float)
        ts.append((x - np.nanmean(x, 0)) / np.nanstd(x, 0))
T = min(len(x) for x in ts)
avg = np.nanmean([x[:T] for x in ts], axis=0)
n = min(T, len(g))
net = labels.network.values
h = hrf(TR)
LAGS = range(-15, 16)


def xcorr(x, y):
    out = []
    for k in LAGS:
        a, b = (x[0:n - k], y[k:n]) if k >= 0 else (x[-k:n], y[0:n + k])
        ok = np.isfinite(a) & np.isfinite(b)
        out.append(np.corrcoef(a[ok], b[ok])[0, 1])
    return np.array(out)

print(f"{len(ts)} subjects, {n} TRs. Lags in TRs (1 TR = 1.5 s); brain[t + lag] vs feature[t].")
for feat, nw in [("speech", "SomMot"), ("speech", "Default"), ("brightness", "Vis"),
                 ("shot_change", "Vis"), ("any_faces", "Vis"), ("sharpness", "Vis")]:
    if feat not in g:
        continue
    brain = np.nanmean(avg[:n, net == nw], 1)
    x = g[feat].values[:n].astype(float)
    xc = np.convolve((x - x.mean()) / (x.std() or 1), h)[:n]
    r_raw, r_hrf = xcorr(x, brain), xcorr(xc, brain)
    k_raw = list(LAGS)[int(np.nanargmax(np.abs(r_raw)))]
    k_hrf = list(LAGS)[int(np.nanargmax(np.abs(r_hrf)))]
    print(f"\n{feat} vs {nw}:  raw peak at lag {k_raw:+d} (r = {r_raw[list(LAGS).index(k_raw)]:+.2f}),"
          f"  HRF-convolved peak at lag {k_hrf:+d} (r = {r_hrf[list(LAGS).index(k_hrf)]:+.2f})")
    print("  lag:   " + " ".join(f"{k:+5d}" for k in LAGS))
    print("  r raw: " + " ".join(f"{v:+5.2f}" for v in r_raw))
    print("  r hrf: " + " ".join(f"{v:+5.2f}" for v in r_hrf))
