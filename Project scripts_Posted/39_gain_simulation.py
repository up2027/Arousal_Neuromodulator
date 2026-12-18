#!/usr/bin/env python3
# Simulation: which change in the input to a viewer reproduces the observed signs.
# Input:
#   none (simulated data; imports 28_window_measures.py)
# Output: output/gain_model/gain_model_effects.tsv, gain_model_summary.txt
# Run:    python3 39_gain_simulation.py [--sims 20] [--sigma-e 0.5]


import importlib
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
pg = importlib.import_module("28_window_measures")

TR, W = 1.5, 10
MEAS = ["isc", "shared_var", "own_var", "own_ac1", "self_persist", "input_drive"]
OBSERVED = dict(isc="+", shared_var="0", own_var="-", own_ac1="-", self_persist="-", input_drive="+ (weak)")
MECH = {
    "baseline_no_change": {},
    "input_gain": dict(c=1.3),
    "noise_suppression": dict(su=0.75),
    "damped_recurrence": dict(a=0.45),
    "global_gain": dict(c=1.3, su=1.3),
    "suppression+damping": dict(su=0.85, a=0.5),
    "gain+damping": dict(c=1.3, a=0.45),
}


def hrf(tr=TR, dur=30.0):
    from math import gamma
    t = np.arange(0, dur, tr)
    g = lambda x, k: x ** (k - 1) * np.exp(-x) / gamma(k)
    h = g(t, 6) - g(t, 16) / 6.0
    return h / h.sum()


def simulate(mech, rng, V=16, R=20, T=1000, a0=0.6, c0=1.0, su0=1.5, se=1.0, rho_s=0.8):
    nW = T // W
    high = rng.random(nW) < 0.5
    hi_t = np.repeat(high, W)[:T]
    a = np.where(hi_t, mech.get("a", a0), a0)
    c = np.where(hi_t, c0 * mech.get("c", 1.0), c0)
    su = np.where(hi_t, su0 * mech.get("su", 1.0), su0)
    h = hrf()
    s = np.zeros((T, R))
    w = rng.normal(size=(T, R)) * np.sqrt(1 - rho_s ** 2)
    for t in range(1, T):
        s[t] = rho_s * s[t - 1] + w[t]
    Y = np.zeros((V, T, R))
    for i in range(V):
        u = rng.normal(size=(T, R))
        x = np.zeros((T, R))
        for t in range(1, T):
            x[t] = a[t] * x[t - 1] + c[t] * s[t] + su[t] * u[t]
        b = np.apply_along_axis(lambda v: np.convolve(v, h)[:T], 0, x) + se * rng.normal(size=(T, R))
        Y[i] = (b - b.mean(0)) / b.std(0)
    return Y, high


def measure(Y, high):
    V, T, R = Y.shape
    tot = Y.sum(0)
    rows = []
    for i in range(V):
        G = (tot - Y[i]) / (V - 1)
        for k in range(2, T // W):
            x, g = Y[i, k * W:(k + 1) * W], G[k * W:(k + 1) * W]
            wm = pg.window_measures(x, g)
            xc, gc = x - x.mean(0), g - g.mean(0)
            r = (xc * gc).sum(0) / np.sqrt((xc ** 2).sum(0) * (gc ** 2).sum(0) + pg.EPS)
            sp, ind = pg.dynamics(x, g)
            rows.append(dict(sub=i, window=k, high=int(high[k]), isc=np.mean(pg.fz(r)),
                             shared_var=np.mean(wm["shared_var"]), own_var=np.mean(wm["own_var"]),
                             own_ac1=np.mean(wm["own_ac1"]), self_persist=sp, input_drive=ind))
    D = pd.DataFrame(rows)
    out = {}
    for m in MEAS:
        sd = D.groupby("sub")[m].transform(lambda v: v - v.mean()).std()
        g = D.groupby(["sub", "high"])[m].mean().unstack()
        out[m] = float((g[1] - g[0]).mean() / sd)
    return out


def sign(v, tol=0.1):
    return "+" if v > tol else ("-" if v < -tol else "0")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", type=int, default=20)
    ap.add_argument("--sigma-e", type=float, default=1.0)
    ap.add_argument("--out", default="output/gain_model")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, mech in MECH.items():
        rng = np.random.default_rng(41)
        eff = [measure(*simulate(mech, rng, se=a.sigma_e)) for _ in range(a.sims)]
        E = pd.DataFrame(eff)
        for m in MEAS:
            rows.append(dict(mechanism=name, measure=m, effect_d=E[m].mean(), sd_over_sims=E[m].std(),
                             sign=sign(E[m].mean()), observed=OBSERVED[m]))
        print(f"{name:22s} " + "  ".join(f"{m} {E[m].mean():+.2f}" for m in MEAS), flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.out, "gain_model_effects.tsv"), sep="\t", index=False, float_format="%.4f")
    P = T.pivot(index="mechanism", columns="measure", values="effect_d")[MEAS].loc[list(MECH)]
    obs = {"isc": 1, "shared_var": 0, "own_var": -1, "own_ac1": -1, "self_persist": -1, "input_drive": 1}
    match = P.apply(lambda r: sum((sign(r[m]) == {1: "+", 0: "0", -1: "-"}[obs[m]]) for m in MEAS), axis=1)
    with open(os.path.join(a.out, "gain_model_summary.txt"), "w") as f:
        f.write(f"Gain-model simulation; sims {a.sims}; sigma_e {a.sigma_e}; effect = standardized "
                f"high-minus-low difference (|d| <= 0.1 counted as 0)\n\n")
        f.write(P.round(3).to_string() + "\n\nobserved signs: " + str(OBSERVED) + "\n\n")
        f.write("signs matching the data (of 6):\n" + match.to_string() + "\n")
    print(P.round(3).to_string())
    print("\nsigns matching the data (of 6):\n" + match.to_string())
    print("done:", os.path.abspath(a.out))


if __name__ == "__main__":
    sys.exit(main())
