#!/usr/bin/env python3
"""
Dose-response test of the variance model under propofol: does viewer-specific variance rise step by step
from awake to light to deep sedation, with confidence intervals over viewers?

Input:  output/propofol/propofol_windows.tsv (60)
Run:    python3 72_propofol_dose.py --test     # 20 subsets, 2 processes; prints, writes nothing
        python3 72_propofol_dose.py --procs 8  # full run, 300 subsets
Output: output/propofol/propofol_dose_models.tsv, propofol_dose_jackknife.tsv, propofol_dose_summary.txt
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join("output", "propofol")
LEVEL = {"awake": 2.0, "light": 1.0, "deep": 0.0}          # higher = more alert
ANALYSES = {"awake_vs_light": ("awake", "light"), "light_vs_deep": ("light", "deep"),
            "awake_vs_deep": ("awake", "deep"), "dose_linear": ("awake", "light", "deep")}


def units(wins, states, fdz, weights=None):
    """Variance-model units; A = alertness level (z-scored over the windows used)."""
    sel = [w for w in wins if w["state"] in states]
    A = np.array([LEVEL[w["state"]] for w in sel])
    A = (A - A.mean()) / A.std()
    mu, sd = fdz
    U = []
    for w, a in zip(sel, A):
        idx = list(range(len(w["subs"])))
        if weights is not None:
            idx = [i for i in idx if weights.get(w["subs"][i], 1)]
            if len(idx) < 3:
                continue
        X = w["X"][idx]
        U.append(dict(X=X, A=a, D=(w["fd"][idx] - mu) / sd, q=(X ** 2).sum(1), T=X.shape[1], state=w["state"]))
    return U


def fit_full(F, U, th0=None):
    idx = np.arange(len(U))
    t0 = F.start(U, idx) if th0 is None else th0
    r = minimize(F.nll_grad, t0, args=("full", U, idx), jac=True, method="L-BFGS-B", options=dict(maxiter=3000))
    return r


def per_state(F, theta, U, R):
    al, be, a1, b1, b2 = F.unpack(theta, "full", R)
    out = {}
    for st in ("awake", "light", "deep"):
        As = [u["A"] for u in U if u["state"] == st]
        if As:
            a = As[0]
            out[f"S_{st}"] = float(np.exp(al + a1 * a).mean())
            out[f"P_{st}"] = float(np.exp(be + b1 * a).mean())
    return dict(a1=a1, b1=b1, b2=b2, **out)


_G = {}


def _one(job):
    rep, out_ = job
    F, wins, fdz, R, th = _G["F"], _G["wins"], _G["fdz"], _G["R"], _G["th"]
    wts = {s: 0 for s in out_}
    row = dict(rep=rep)
    for lab, st in ANALYSES.items():
        U = units(wins, st, fdz, wts)
        if len({u["state"] for u in U}) < len(st):
            return None
        r = fit_full(F, U, th[lab])
        e = per_state(F, r.x, U, R)
        row.update({f"{lab}_{k}": v for k, v in e.items()})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    import importlib
    ps = importlib.import_module("60_propofol_states")
    pv = importlib.import_module("64_propofol_variance")
    F = importlib.import_module("58_variance_models_bodily")
    D, net = ps.load()
    D = {k: v for k, v in D.items() if k in LEVEL}
    print("viewers per state:", {k: len(v) for k, v in D.items()}, flush=True)
    wins = pv.build_windows(D, ps.WIN)
    allfd = np.concatenate([w["fd"] for w in wins])
    fdz = (allfd.mean(), allfd.std())
    R = wins[0]["X"].shape[2]
    rows, th = [], {}
    for lab, st in ANALYSES.items():
        U = units(wins, st, fdz)
        r = fit_full(F, U)
        th[lab] = r.x
        e = per_state(F, r.x, U, R)
        rows.append(dict(analysis=lab, n_windows=len(U), nll=r.fun, converged=bool(r.success), **e))
    M = pd.DataFrame(rows)
    lines = ["Full variance model with motion (A = alertness, z-scored; b1 < 0 = more viewer-specific variance when less alert):",
             M.round(4).to_string(index=False)]
    print("\n".join(lines), flush=True)
    subs = sorted({s for w in wins for s in w["subs"]})
    n, d = len(subs), int(round(0.3 * len(subs)))
    rng = np.random.default_rng(82)
    nb = 20 if a.test else a.boot
    jobs = [(b, list(rng.choice(subs, d, replace=False))) for b in range(nb)]
    _G.update(F=F, wins=wins, fdz=fdz, R=R, th=th)
    B = []
    with Pool(2 if a.test else a.procs) as p:
        for i, r in enumerate(p.imap_unordered(_one, jobs)):
            if r is not None:
                B.append(r)
            if (i + 1) % 20 == 0:
                print(f"  delete-{d} jackknife {i + 1}/{nb}", flush=True)
    B = pd.DataFrame(B)
    infl = (n - d) / d
    lb = [f"\nDelete-{d} jackknife over viewers ({len(B)} subsets of {n - d} of {n}); 95% CI = est +/- 1.96 SE, "
          f"z-test p:"]
    from scipy.stats import norm
    for _, r in M.iterrows():
        for c in ("a1", "b1"):
            k = f"{r.analysis}_{c}"
            se = np.sqrt(infl * B[k].var())
            z = r[c] / se
            lb.append(f"  {r.analysis:15s} {c}: {r[c]:.4f} [{r[c] - 1.96 * se:.4f}, {r[c] + 1.96 * se:.4f}], "
                      f"p = {2 * norm.sf(abs(z)):.4f}; subsets < 0: {(B[k] < 0).mean():.3f}")
    step = ((B["awake_vs_light_b1"] < 0) & (B["light_vs_deep_b1"] < 0)).mean()
    lb.append(f"Stepwise (viewer-specific variance higher at each lower level: b1 < 0 in awake_vs_light AND "
              f"light_vs_deep): {step:.3f} of subsets")
    dm = M.set_index("analysis").loc["dose_linear"]
    lb.append("Dose model, absolute scale (mean over regions; units of each region's pooled variance): "
              + ", ".join(f"{st}: shared {dm[f'S_{st}']:.4f}, viewer-specific {dm[f'P_{st}']:.4f}"
                          for st in ("awake", "light", "deep")))
    for st in ("awake", "light", "deep"):
        k = f"dose_linear_P_{st}"
        se = np.sqrt(infl * B[k].var())
        lb.append(f"  viewer-specific variance {st}: {dm[f'P_{st}']:.4f} [{dm[f'P_{st}'] - 1.96 * se:.4f}, "
                  f"{dm[f'P_{st}'] + 1.96 * se:.4f}]")
    print("\n".join(lb), flush=True)
    lines += lb
    if a.test:
        print("TEST ONLY: nothing written")
        return
    os.makedirs(OUT, exist_ok=True)
    M.to_csv(os.path.join(OUT, "propofol_dose_models.tsv"), sep="\t", index=False, float_format="%.6g")
    B.to_csv(os.path.join(OUT, "propofol_dose_jackknife.tsv"), sep="\t", index=False, float_format="%.6g")
    open(os.path.join(OUT, "propofol_dose_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("done:", OUT)


if __name__ == "__main__":
    main()
