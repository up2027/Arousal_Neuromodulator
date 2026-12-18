#!/usr/bin/env python3
# Simulation with a recurrent network of regions.
# Input:
#   none (simulated data; imports 28 and 39)
# Output: output/gain_network/gain_network_effects.tsv, gain_network_summary.txt
# Run:    python3 40_network_simulation.py [--sims 30]


import importlib
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
gm = importlib.import_module("39_gain_simulation")

R, V, T = 20, 16, 1000
OBS = {"isc": "+", "shared_var": "0", "own_var": "-", "own_ac1": "-", "self_persist": "-", "input_drive": "+"}
MECH = {
    "baseline_no_change": ("linear", {}),
    "shared_input_gain": ("linear", dict(c=1.3)),
    "noise_suppression": ("linear", dict(su=0.75)),
    "shared_gain_normalized": ("linear", dict(c=1.3, norm=True)),
    "recurrent_damping": ("linear", dict(k=0.5)),
    "rate_baseline": ("rate", {}),
    "neural_gain": ("rate", dict(g=1.3)),
    "neural_gain_recurrent": ("rate", dict(g=1.3, k=0.7)),
    "rate_shared_gain_normalized": ("rate", dict(c=1.3, norm=True)),
}


def coupling(rng):
    Wm = rng.normal(size=(R, R)) * (rng.random((R, R)) < 0.2)
    np.fill_diagonal(Wm, 0)
    return Wm / np.max(np.abs(np.linalg.eigvals(Wm))) * 0.5


def simulate(kind, mech, rng, se=1.0, a0=0.5, k0=0.4, c0=1.0, su0=1.5, l=0.5, g0=1.0):
    nW = T // gm.W
    high = rng.random(nW) < 0.5
    hi = np.repeat(high, gm.W)[:T]
    c = np.where(hi, c0 * mech.get("c", 1), c0)
    su = np.where(hi, su0 * mech.get("su", 1), su0)
    if mech.get("norm"):
        su = np.where(hi, np.sqrt(max(c0 ** 2 + su0 ** 2 - (c0 * mech["c"]) ** 2, 1e-6)), su0)
    k = np.where(hi, k0 * mech.get("k", 1), k0)
    g = np.where(hi, g0 * mech.get("g", 1), g0)
    Wm = coupling(np.random.default_rng(7))
    s = np.zeros((T, R))
    w = rng.normal(size=(T, R)) * np.sqrt(1 - 0.8 ** 2)
    for t in range(1, T):
        s[t] = 0.8 * s[t - 1] + w[t]
    h = gm.hrf()
    Y = np.zeros((V, T, R))
    for i in range(V):
        u = rng.normal(size=(T, R))
        x = np.zeros((T, R))
        for t in range(1, T):
            drive = k[t] * Wm @ x[t - 1] + c[t] * s[t] + su[t] * u[t]
            if kind == "linear":
                x[t] = a0 * x[t - 1] + drive
            else:
                x[t] = (1 - l) * x[t - 1] + l * np.tanh(g[t] * drive)
        b = np.apply_along_axis(lambda v: np.convolve(v, h)[:T], 0, x) + se * rng.normal(size=(T, R)) * x.std()
        Y[i] = (b - b.mean(0)) / b.std(0)
    return Y, high


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", type=int, default=30)
    ap.add_argument("--sigma-e", type=float, default=1.0)
    ap.add_argument("--out", default="output/gain_network")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, (kind, mech) in MECH.items():
        rng = np.random.default_rng(50)
        E = pd.DataFrame([gm.measure(*simulate(kind, mech, rng, se=a.sigma_e)) for _ in range(a.sims)])
        for m in gm.MEAS:
            rows.append(dict(mechanism=name, model=kind, measure=m, effect_d=E[m].mean(), sd_over_sims=E[m].std(),
                             sign=gm.sign(E[m].mean()), observed=OBS[m]))
        print(f"{name:28s} " + "  ".join(f"{m} {E[m].mean():+.2f}" for m in gm.MEAS), flush=True)
    Tb = pd.DataFrame(rows)
    Tb.to_csv(os.path.join(a.out, "gain_network_effects.tsv"), sep="\t", index=False, float_format="%.4f")
    P = Tb.pivot(index="mechanism", columns="measure", values="effect_d")[gm.MEAS].loc[list(MECH)]
    match = P.apply(lambda r: sum(gm.sign(r[m]) == OBS[m] for m in gm.MEAS), axis=1)
    txt = (f"Recurrent-network simulation; sims {a.sims}; sigma_e {a.sigma_e} (x SD of neural activity); "
           f"effect = standardized high-minus-low difference (|d| <= 0.1 counted as 0)\n\n{P.round(3).to_string()}\n\n"
           f"observed signs: {OBS}\n\nsigns matching the data (of 6):\n{match.to_string()}\n")
    open(os.path.join(a.out, "gain_network_summary.txt"), "w").write(txt)
    print(txt)
    print("done:", os.path.abspath(a.out))


if __name__ == "__main__":
    sys.exit(main())
