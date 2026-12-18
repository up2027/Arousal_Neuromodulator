#!/usr/bin/env python3
# Pooled indirect effects across the two films.
# Input:
#   output/crossed_re.tsv (31)
#   output/idiosyncratic_crossed.tsv (32)
# Output: console
# Run:    python3 45_pooled_mediation.py output/crossed_re.tsv output/idiosyncratic_crossed.tsv


import sys

import numpy as np
import pandas as pd
from scipy import stats

D = pd.read_csv(sys.argv[1], sep="\t")
D = D[D.re == "subj+event"]
Q = pd.read_csv(sys.argv[2], sep="\t")
AR = {"sherlock": "rated", "filmfest": "decoded"}


def ab_isc(ds, M):
    a = D[(D.dataset == ds) & (D.path == f"a: arousal -> {M}")].iloc[0]
    b = D[(D.dataset == ds) & (D.path == f"b: {M} -> recall")].iloc[0]
    return (a.beta, a.se), (b.beta, b.se)


def ab_q(ds, m):
    q = Q[(Q.dataset == ds) & (Q.arousal == AR[ds]) & (Q.network == "cortex") & (Q.measure == m)]
    a = q[q.part == "1 arousal -> M"].iloc[0]
    b = q[q.part == "2 M -> recall (b)"].iloc[0]
    return (a.beta, a.se), (b.beta, b.se)


def pool(e):
    b = np.array([x[0] for x in e]); s = np.array([x[1] for x in e]); w = 1 / s ** 2
    m = (w * b).sum() / w.sum()
    return m, w.sum() ** -.5, 1 - stats.chi2.cdf((w * (b - m) ** 2).sum(), 1)


rng = np.random.default_rng(1)
med = {"ISC salience, whole events": lambda ds: ab_isc(ds, "ISC_SalVentAttn"),
       "ISC cortex, equal-length windows": lambda ds: ab_isc(ds, "ISC_cortex (windows)"),
       "Idiosyncratic autocorrelation": lambda ds: ab_q(ds, "own_ac1"),
       "Autoregressive coefficient": lambda ds: ab_q(ds, "self_persist"),
       "ISC cortex, whole events": lambda ds: ab_isc(ds, "ISC_cortex"),
       "ISC salience, equal-length windows": lambda ds: ab_isc(ds, "ISC_SalVentAttn (windows)")}
for k, f in med.items():
    e = [f(ds) for ds in ["sherlock", "filmfest"]]
    a, b = pool([x[0] for x in e]), pool([x[1] for x in e])
    mc = rng.normal(a[0], a[1], 200000) * rng.normal(b[0], b[1], 200000)
    lo, hi = np.percentile(mc, [2.5, 97.5])
    p = 2 * min((mc <= 0).mean(), (mc >= 0).mean())
    print(f"{k:36s} a {a[0]:.3f} (het p {a[2]:.2f})  b {b[0]:.3f} (het p {b[2]:.2f})  "
          f"indirect {a[0] * b[0]:.4f} [{lo:.4f}, {hi:.4f}] p={p:.4f}")
