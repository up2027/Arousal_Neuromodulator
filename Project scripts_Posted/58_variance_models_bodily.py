#!/usr/bin/env python3
# Variance model (shared and viewer-specific variance as functions of shared and individual arousal)
# fitted in the three datasets with bodily arousal, with window bootstrap (Note S9).
# Input:  output/parcel_ts/ and physiology from 34-36 (NNDb-Teens, Emo-FilM), 43-44 (HCP 7T), 54
# Output: output/model_fit_measured/variance_models_<dataset>.tsv, variance_models_boot_<dataset>.tsv
# Run:    python3 58_variance_models_bodily.py teens|emofilm|hcp7t [--boot 100] [--procs 6]


import importlib
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = "output/model_fit_measured"
AROUSAL = {"teens": "pupil", "hcp7t": "pupil", "emofilm": "scr_count"}
MODELS = ["null", "private_input", "shared_gain", "neural_gain", "full", "full_no_individual"]
NK = {"null": 1, "private_input": 2, "shared_gain": 2, "neural_gain": 2, "full": 3, "full_no_individual": 2}


def build_windows(ds, test):
    mat = importlib.import_module("36_bodily_arousal_tests")
    sc = importlib.import_module("54_systemic_control")
    if ds == "hcp7t":
        hcp = importlib.import_module("44_hcp7t_tests")
        data = hcp.load(None)
    else:
        sc.set_qc(mat, ds)
        data, _ = (mat.load_teens if ds == "teens" else mat.load_emo)(None)
    if test:
        data = dict(list(data.items())[:3])
    a = AROUSAL[ds]
    print(f"{ds}: building windows for arousal values ({a}) ...", flush=True)
    Wt = mat.window_table(ds, data)
    val = Wt.set_index(["run", "window", "sub"])[a]
    val = val[~val.index.duplicated()]
    lab = pd.read_csv(os.path.join(mat.PARCEL, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    cortex = np.where(lab["network"].values != "Subcortex")[0]
    W = mat.CONF[ds]["win"]
    wins = []
    for run, D in data.items():
        subs = sorted(D)
        T = min(len(D[s][0]) for s in subs)
        for w0 in range(0, T - W + 1, W):
            sl = slice(w0, w0 + W)
            keep, ar = [], []
            for s in subs:
                X = D[s][0][sl][:, cortex]
                v = val.get((run, w0 // W, s), np.nan)
                if np.isfinite(X).all() and np.isfinite(v):
                    keep.append(X); ar.append((s, v))
            if len(keep) < 5:
                continue
            X = np.stack(keep).astype(np.float64)
            X = X - X.mean(1, keepdims=True)
            wins.append(dict(run=str(run), window=w0 // W, X=X, subs=[s for s, _ in ar],
                             arousal=np.array([v for _, v in ar])))
    A = np.array([w["arousal"].mean() for w in wins])
    rows = []
    for k, w in enumerate(wins):
        for s, v in zip(w["subs"], w["arousal"]):
            rows.append(dict(k=k, subrun=f"{s}_{w['run']}", d=v - A[k]))
    R = pd.DataFrame(rows)
    R["d"] = R["d"] - R.groupby("subrun")["d"].transform("mean")
    sd_d = R["d"].std()
    Az = (A - A.mean()) / A.std()
    for k, w in enumerate(wins):
        w["A"] = Az[k]
        w["D"] = R.loc[R.k == k, "d"].values / sd_d
        w["q"] = (w["X"] ** 2).sum(1)
        w["T"] = w["X"].shape[1]
    n = [w["X"].shape[0] for w in wins]
    print(f"  {len(wins)} windows, viewers per window {min(n)}-{max(n)}, regions {wins[0]['X'].shape[2]}, "
          f"sd(raw individual arousal) {sd_d:.3f}", flush=True)
    return wins


def unpack(theta, model, R):
    al, be = theta[:R], theta[R:2 * R]
    a1, b1, b2 = theta[2 * R:2 * R + 3]
    if model in ("null",):
        a1 = b1 = 0.0
    elif model == "private_input":
        a1 = 0.0
    elif model == "shared_gain":
        b1 = 0.0
    elif model == "neural_gain":
        b1 = a1
    if model == "full_no_individual":
        b2 = 0.0
    return al, be, a1, b1, b2


def nll_grad(theta, model, wins, idx):
    R = wins[0]["X"].shape[2]
    al, be, a1, b1, b2 = unpack(theta, model, R)
    f = 0.0
    g_al, g_be = np.zeros(R), np.zeros(R)
    ga1 = gb1 = gb2 = 0.0
    for k in idx:
        w = wins[k]
        X, q, T, A, D = w["X"], w["q"], w["T"], w["A"], w["D"]
        S = np.exp(al + a1 * A)
        logP = be[None] + b1 * A + b2 * D[:, None]
        P = np.exp(logP)
        v = 1.0 / P
        K = v.sum(0)
        J = 1.0 + S * K
        Z = np.einsum("ntr,nr->tr", X, v)
        Zsq = (Z ** 2).sum(0)
        G = np.einsum("ntr,tr->nr", X, Z)
        f += 0.5 * np.sum(T * logP.sum(0) + T * np.log(J) + (q * v).sum(0) - S * Zsq / J)
        ds_ = 0.5 * (T * S * K / J - S * Zsq / J ** 2)
        dp = 0.5 * (T - T * S * v / J - q * v + 2 * S * G * v / J - S ** 2 * Zsq * v / J ** 2)
        g_al += ds_
        g_be += dp.sum(0)
        ga1 += A * ds_.sum()
        gb1 += A * dp.sum()
        gb2 += (D[:, None] * dp).sum()
    if model == "null":
        ga1 = gb1 = 0.0
    elif model == "private_input":
        ga1 = 0.0
    elif model == "shared_gain":
        gb1 = 0.0
    elif model == "neural_gain":
        ga1, gb1 = ga1 + gb1, 0.0
    if model == "full_no_individual":
        gb2 = 0.0
    return f, np.concatenate([g_al, g_be, [ga1, gb1, gb2]])


def start(wins, idx):
    R = wins[0]["X"].shape[2]
    sw, pw = np.zeros(R), np.zeros(R)
    for k in idx:
        X = wins[k]["X"]
        n, T = X.shape[:2]
        m = X.mean(0)
        P0 = ((X - m) ** 2).sum((0, 1)) / (T * (n - 1))
        sw += np.maximum((m ** 2).mean(0) - P0 / n, 1e-3)
        pw += P0
    return np.concatenate([np.log(sw / len(idx)), np.log(pw / len(idx)), np.zeros(3)])


def fit_all(wins, idx, th0=None):
    R = wins[0]["X"].shape[2]
    nobs = float(sum(wins[k]["X"].shape[0] * wins[k]["T"] for k in idx))
    out = {}
    base = start(wins, idx)
    for model in MODELS:
        t0 = base if th0 is None else th0[model]
        r = minimize(nll_grad, t0, args=(model, wins, idx), jac=True, method="L-BFGS-B", options=dict(maxiter=3000))
        al, be, a1, b1, b2 = unpack(r.x, model, R)
        k = 2 * R + NK[model]
        out[model] = dict(model=model, nll=r.fun, k=k, aic=2 * r.fun + 2 * k, bic=2 * r.fun + k * np.log(nobs),
                          a1_shared=a1, b1_specific_shared=b1, b2_specific_individual=b2, converged=bool(r.success),
                          theta=r.x)
    return out


def grad_check(wins):
    idx = list(range(min(4, len(wins))))
    th = start(wins, idx) + np.random.default_rng(0).normal(0, .05, 2 * wins[0]["X"].shape[2] + 3)
    th[-3:] = [.1, -.2, .15]
    f, g = nll_grad(th, "full", wins, idx)
    for j in [0, wins[0]["X"].shape[2], len(th) - 3, len(th) - 2, len(th) - 1]:
        e = np.zeros_like(th); e[j] = 1e-5
        num = (nll_grad(th + e, "full", wins, idx)[0] - nll_grad(th - e, "full", wins, idx)[0]) / 2e-5
        print(f"  gradient check param {j}: analytic {g[j]:.5f}, numeric {num:.5f}")


_W, _TH0 = None, None


def _boot_one(job):
    b, ib = job
    f = fit_all(_W, ib, _TH0)
    best = min((v for m, v in f.items() if m != "full_no_individual"), key=lambda d: d["aic"])["model"]
    return dict(rep=b, best_aic=best, a1=f["full"]["a1_shared"], b1=f["full"]["b1_specific_shared"],
                b2=f["full"]["b2_specific_individual"], **{"aic_" + m: f[m]["aic"] for m in MODELS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["teens", "hcp7t", "emofilm"])
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--procs", type=int, default=6, help="parallel bootstrap processes (memory: ~1 GB each for hcp7t)")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    ds = a.dataset
    wins = build_windows(ds, a.test)
    if a.test:
        grad_check(wins)
    idx = np.arange(len(wins))
    fits = fit_all(wins, idx)
    F = pd.DataFrame([{k: v for k, v in d.items() if k != "theta"} for d in fits.values()])
    cmp_ = F[F.model != "full_no_individual"]
    F["d_aic_vs_best"] = F.aic - cmp_.aic.min()
    F["lr_vs_null"] = 2 * (F.nll[F.model == "null"].values[0] - F.nll)
    lr_ind = 2 * (fits["full_no_individual"]["nll"] - fits["full"]["nll"])
    with pd.option_context("display.width", 220):
        print(F.round(4).to_string(index=False))
    print(f"individual arousal (b2): LR full vs full_no_individual = {lr_ind:.1f} (1 df)", flush=True)
    if a.test:
        print("TEST ONLY: nothing written")
        return
    os.makedirs(OUT, exist_ok=True)
    F["dataset"], F["arousal"] = ds, AROUSAL[ds]
    F.to_csv(os.path.join(OUT, f"variance_models_{ds}.tsv"), sep="\t", index=False, float_format="%.6g")
    if a.boot > 0:
        rng = np.random.default_rng(65)
        global _W, _TH0
        _W, _TH0 = wins, {m: fits[m]["theta"] for m in MODELS}
        jobs = [(b, rng.integers(0, len(wins), len(wins))) for b in range(a.boot)]
        B = []
        from multiprocessing import Pool
        with Pool(a.procs) as p:
            for i, r in enumerate(p.imap_unordered(_boot_one, jobs)):
                B.append(r)
                if (i + 1) % 10 == 0:
                    print(f"  bootstrap {i + 1}/{a.boot}", flush=True)
        B = pd.DataFrame(B).sort_values("rep")
        B.to_csv(os.path.join(OUT, f"variance_models_boot_{ds}.tsv"), sep="\t", index=False, float_format="%.6g")
        print("\nShare of window resamples in which each model has the lowest AIC:")
        print(B.best_aic.value_counts(normalize=True).reindex(MODELS[:-1]).fillna(0).round(3).to_string())
        for c, nm in [("a1", "a1_shared"), ("b1", "b1_specific_shared"), ("b2", "b2_specific_individual")]:
            lo, hi = np.percentile(B[c], [2.5, 97.5])
            print(f"{nm}: {fits['full'][nm]:.4f} [{lo:.4f}, {hi:.4f}]; share > 0 = {(B[c] > 0).mean():.3f}")
        for m in ["shared_gain", "neural_gain", "null"]:
            d = B["aic_" + m] - B["aic_private_input"]
            print(f"AIC({m}) - AIC(private_input): median {np.median(d):.1f}, share > 0 = {(d > 0).mean():.3f}")
    print("done:", ds, OUT)


if __name__ == "__main__":
    main()
