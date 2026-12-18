#!/usr/bin/env python3
# Comparison of variance models for the window measures.
# Input:
#   output/parcel_ts/ (02)
#   output/events_<dataset>.tsv (03)
# Output: output/variance_models_<dataset>.tsv, variance_models_boot_<dataset>.tsv
# Run:    python3 49_variance_models.py sherlock|filmfest [--boot N]


import importlib
import os
import sys
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pg = importlib.import_module("28_window_measures")

MODELS = ["null", "private_input", "shared_gain", "neural_gain", "full"]


def sufficient_stats(ds):
    ev = pd.read_csv(os.path.join(pg.OUT_DIR, "events_%s.tsv" % ds), sep="\t")
    lab = pd.read_csv(os.path.join(pg.PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    cortex = np.where(lab["network"].values != "Subcortex")[0]
    subs = sorted(d for d in os.listdir(os.path.join(pg.PARCEL_DIR, ds)) if d.startswith("sub-"))
    if ds == "filmfest":
        subs = [s for s in subs if s in pg.FILMFEST_15]
    runs = list(dict.fromkeys(ev.run))
    data = {s: pg.load_runs(ds, s, runs) for s in subs}
    rows, Tn, Q1, W = [], [], [], []
    for _, e in ev.iterrows():
        a, b = int(e.start_tr) + pg.SHIFT_TR, int(e.end_tr) + pg.SHIFT_TR + 1
        have = [s for s in subs if e.run in data[s]]
        if len(have) < 3:
            continue
        T = min(len(data[s][e.run]) for s in have)
        if b > T or b - a < 5:
            continue
        X = np.stack([np.nan_to_num(data[s][e.run][a:b][:, cortex]) for s in have])
        X = X - X.mean(1, keepdims=True)
        n = X.shape[0]
        m = X.mean(0)
        rows.append(dict(event=e.event, n=n, T=b - a))
        Tn.append(np.full(len(cortex), b - a, float))
        Q1.append(n * (m ** 2).sum(0))
        W.append(((X - m) ** 2).sum((0, 1)))
    E = pd.DataFrame(rows)
    return E, np.array(Tn).T, np.array(Q1).T, np.array(W).T


def nll_grad(theta, model, A, L, n, T, Q1, W):
    R = T.shape[0]
    al, be = theta[:R], theta[R:2 * R]
    cs, cp, a1, b1 = theta[2 * R:2 * R + 4]
    if model == "null":
        a1 = b1 = 0.0
    elif model == "private_input":
        a1 = 0.0
    elif model == "shared_gain":
        b1 = 0.0
    elif model == "neural_gain":
        b1 = a1
    S = np.exp(al[:, None] + a1 * A[None] + cs * L[None])
    P = np.exp(be[:, None] + b1 * A[None] + cp * L[None])
    lam = P + n[None] * S
    f = 0.5 * np.sum(T * np.log(lam) + Q1 / lam + (n[None] - 1) * T * np.log(P) + W / P)
    g1 = 0.5 * (T / lam - Q1 / lam ** 2)
    g2 = 0.5 * ((n[None] - 1) * T / P - W / P ** 2)
    dS = g1 * n[None] * S
    dP = (g1 + g2) * P
    grad = np.zeros_like(theta)
    grad[:R] = dS.sum(1)
    grad[R:2 * R] = dP.sum(1)
    grad[2 * R] = (dS * L[None]).sum()
    grad[2 * R + 1] = (dP * L[None]).sum()
    ga, gb = (dS * A[None]).sum(), (dP * A[None]).sum()
    if model == "null":
        ga = gb = 0.0
    elif model == "private_input":
        ga = 0.0
    elif model == "shared_gain":
        gb = 0.0
    elif model == "neural_gain":
        ga, gb = ga + gb, 0.0
    grad[2 * R + 2], grad[2 * R + 3] = ga, gb
    return f, grad


def k_params(model, R):
    return 2 * R + 2 + {"null": 0, "private_input": 1, "shared_gain": 1, "neural_gain": 1, "full": 2}[model]


def fit_all(A, L, n, T, Q1, W):
    R = T.shape[0]
    S0 = np.maximum((Q1 / T - W / (T * (n[None] - 1))) / n[None], 1e-3).mean(1)
    P0 = np.maximum(W / (T * (n[None] - 1)), 1e-3).mean(1)
    out = {}
    for model in MODELS:
        th0 = np.concatenate([np.log(S0), np.log(P0), np.zeros(4)])
        r = minimize(nll_grad, th0, args=(model, A, L, n, T, Q1, W), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=5000))
        a1, b1 = r.x[2 * R + 2], r.x[2 * R + 3]
        if model == "null":
            a1 = b1 = 0.0
        elif model == "private_input":
            a1 = 0.0
        elif model == "shared_gain":
            b1 = 0.0
        elif model == "neural_gain":
            b1 = a1
        k = k_params(model, R)
        nobs = float((T * n[None]).sum())
        out[model] = dict(model=model, nll=r.fun, k=k, aic=2 * r.fun + 2 * k, bic=2 * r.fun + k * np.log(nobs),
                          a1_shared=a1, b1_specific=b1, converged=bool(r.success))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["sherlock", "filmfest"])
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args()
    ds = args.dataset
    E, T, Q1, W = sufficient_stats(ds)
    g = pd.read_csv(os.path.join(pg.OUT_DIR, "gain_%s.tsv" % ds), sep="\t")
    A = g.groupby("event")["A"].mean()
    E["arousal"] = E.event.map(A)
    keep = E.arousal.notna().values
    E, T, Q1, W = E[keep].reset_index(drop=True), T[:, keep], Q1[:, keep], W[:, keep]
    Az = ((E.arousal - E.arousal.mean()) / E.arousal.std()).values
    Lz = np.log(E["T"].values.astype(float))
    Lz = (Lz - Lz.mean()) / Lz.std()
    n = E.n.values.astype(float)
    np.savez_compressed(os.path.join(pg.OUT_DIR, "variance_stats_%s.npz" % ds), T=T, Q1=Q1, W=W, n=n, A=Az, L=Lz,
                        event=E.event.values)
    print("%s: %d regions, %d events, viewers per event %d-%d" % (ds, T.shape[0], T.shape[1], n.min(), n.max()),
          flush=True)
    fits = fit_all(Az, Lz, n, T, Q1, W)
    F = pd.DataFrame(fits.values())
    F["d_aic_vs_best"] = F.aic - F.aic.min()
    F["d_bic_vs_best"] = F.bic - F.bic.min()
    F["lr_vs_null"] = 2 * (F.nll[F.model == "null"].values[0] - F.nll)
    F.to_csv(os.path.join(pg.OUT_DIR, "variance_models_%s.tsv" % ds), sep="\t", index=False, float_format="%.6g")
    print(F.to_string(index=False), flush=True)
    if args.boot > 0:
        rng = np.random.default_rng(54)
        B = []
        ne = len(Az)
        for b in range(args.boot):
            idx = rng.integers(0, ne, ne)
            f = fit_all(Az[idx], Lz[idx], n[idx], T[:, idx], Q1[:, idx], W[:, idx])
            best = min(f.values(), key=lambda d: d["aic"])["model"]
            B.append(dict(rep=b, best_aic=best, a1_full=f["full"]["a1_shared"], b1_full=f["full"]["b1_specific"],
                          **{"aic_" + m: f[m]["aic"] for m in MODELS}))
            if (b + 1) % 50 == 0:
                print("  bootstrap %d/%d" % (b + 1, args.boot), flush=True)
        B = pd.DataFrame(B)
        B.to_csv(os.path.join(pg.OUT_DIR, "variance_models_boot_%s.tsv" % ds), sep="\t", index=False,
                 float_format="%.6g")
        print("\nShare of event resamples in which each model has the lowest AIC:")
        print(B.best_aic.value_counts(normalize=True).reindex(MODELS).fillna(0).round(3).to_string())
        for c in ["a1_full", "b1_full"]:
            lo, hi = np.percentile(B[c], [2.5, 97.5])
            print("%s: %.4f [%.4f, %.4f]; share > 0 = %.3f" % (c, fits["full"]["a1_shared" if c == "a1_full" else
                  "b1_specific"], lo, hi, (B[c] > 0).mean()))
        for m in ["shared_gain", "neural_gain", "null"]:
            d = B["aic_" + m] - B["aic_private_input"]
            print("AIC(%s) - AIC(private_input): median %.1f, share > 0 = %.3f" % (m, np.median(d), (d > 0).mean()))


if __name__ == "__main__":
    main()
