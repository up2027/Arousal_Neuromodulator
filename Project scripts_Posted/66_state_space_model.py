#!/usr/bin/env python3
# State-space model of each viewer's activity in the two films: shared input, viewer-specific input and the
# persistence of viewer-generated activity, each allowed to change with event arousal (Note S4).
# Input:  output/parcel_ts/ (02), output/events_<dataset>.tsv (03), output/gain_<dataset>.tsv (28)
# Output: output/state_space/ss_stats_<dataset>.npz, ss_models_, ss_boot_, ss_perm_ (.tsv), ss_summary_<dataset>.txt
# Run:    python3 66_state_space_model.py simulate   (recovery check on simulated data)
#         python3 66_state_space_model.py sherlock | filmfest [--boot 500] [--perm 200]



import argparse
import importlib
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODELS = ["null", "shared_gain", "private_input", "persistence", "neural_gain", "private+persistence", "full"]
FREE = {"null": (0, 0, 0), "shared_gain": (1, 0, 0), "private_input": (0, 1, 0), "persistence": (0, 0, 1),
        "neural_gain": ("tied", "tied", 0), "private+persistence": (0, 1, 1), "full": (1, 1, 1)}
STATS = ["T", "M00", "M01", "M11", "W00", "W01", "W11"]


def event_stats(X):
    n = X.shape[0]
    m = X.mean(0)
    d = X - m[None]
    m0, m1 = m[1:], m[:-1]
    d0, d1 = d[:, 1:], d[:, :-1]
    return dict(T=np.full(X.shape[2], X.shape[1] - 1, float), M00=(m0 ** 2).sum(0), M01=(m0 * m1).sum(0),
                M11=(m1 ** 2).sum(0), W00=(d0 ** 2).sum((0, 1)), W01=(d0 * d1).sum((0, 1)),
                W11=(d1 ** 2).sum((0, 1))), n


def build_stats(ds):
    pg = importlib.import_module("28_window_measures")
    ev = pd.read_csv(os.path.join(pg.OUT_DIR, "events_%s.tsv" % ds), sep="\t")
    lab = pd.read_csv(os.path.join(pg.PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    cortex = np.where(lab["network"].values != "Subcortex")[0]
    subs = sorted(d for d in os.listdir(os.path.join(pg.PARCEL_DIR, ds)) if d.startswith("sub-"))
    if ds == "filmfest":
        subs = [s for s in subs if s in pg.FILMFEST_15]
    runs = list(dict.fromkeys(ev.run))
    data = {s: pg.load_runs(ds, s, runs) for s in subs}
    rows, cols = [], {k: [] for k in STATS}
    for _, e in ev.iterrows():
        a, b = int(e.start_tr) + pg.SHIFT_TR, int(e.end_tr) + pg.SHIFT_TR + 1
        have = [s for s in subs if e.run in data[s]]
        if len(have) < 3:
            continue
        T = min(len(data[s][e.run]) for s in have)
        if b > T or b - a < 6:
            continue
        X = np.stack([np.nan_to_num(data[s][e.run][a:b][:, cortex]) for s in have])
        X = X - X.mean(1, keepdims=True)
        st, n = event_stats(X)
        rows.append(dict(event=e.event, n=n, T=b - a))
        for k in STATS:
            cols[k].append(st[k])
    E = pd.DataFrame(rows)
    return E, {k: np.array(v).T for k, v in cols.items()}


def unpack(theta, R, model):
    al, be, pi, sg = (theta[i * R:(i + 1) * R] for i in range(4))
    cs, cp, cpi, csi, a1, b1, g1, h1 = theta[4 * R:4 * R + 8]
    fa, fb, fg = FREE[model]
    if fa == "tied":
        b1 = a1
    else:
        a1 = a1 if fa else 0.0
        b1 = b1 if fb else 0.0
    g1 = g1 if fg else 0.0
    return al, be, pi, sg, cs, cp, cpi, csi, a1, b1, g1, h1


def nll_grad(theta, model, A, L, n, St):
    R = St["T"].shape[0]
    al, be, pi, sg, cs, cp, cpi, csi, a1, b1, g1, h1 = unpack(theta, R, model)
    T = St["T"]
    S = np.exp(al[:, None] + a1 * A[None] + cs * L[None])
    P = np.exp(be[:, None] + b1 * A[None] + cp * L[None])
    ap = pi[:, None] + g1 * A[None] + cpi * L[None]
    as_ = sg[:, None] + h1 * A[None] + csi * L[None]
    N = n[None]
    Q1 = N * (St["M00"] - 2 * as_ * St["M01"] + as_ ** 2 * St["M11"])
    W = St["W00"] - 2 * ap * St["W01"] + ap ** 2 * St["W11"]
    lam = P + N * S
    f = 0.5 * np.sum(T * np.log(lam) + Q1 / lam + (N - 1) * T * np.log(P) + W / P)
    g_lam = 0.5 * (T / lam - Q1 / lam ** 2)
    g_P = 0.5 * ((N - 1) * T / P - W / P ** 2)
    dS = g_lam * N * S
    dP = (g_lam + g_P) * P
    dap = 0.5 * (-2 * St["W01"] + 2 * ap * St["W11"]) / P
    das = 0.5 * N * (-2 * St["M01"] + 2 * as_ * St["M11"]) / lam
    grad = np.zeros_like(theta)
    grad[:R], grad[R:2 * R], grad[2 * R:3 * R], grad[3 * R:4 * R] = dS.sum(1), dP.sum(1), dap.sum(1), das.sum(1)
    o = 4 * R
    grad[o] = (dS * L[None]).sum()
    grad[o + 1] = (dP * L[None]).sum()
    grad[o + 2] = (dap * L[None]).sum()
    grad[o + 3] = (das * L[None]).sum()
    ga, gb, gg = (dS * A[None]).sum(), (dP * A[None]).sum(), (dap * A[None]).sum()
    fa, fb, fg = FREE[model]
    if fa == "tied":
        ga, gb = ga + gb, 0.0
    else:
        ga, gb = (ga if fa else 0.0), (gb if fb else 0.0)
    grad[o + 4], grad[o + 5], grad[o + 6] = ga, gb, (gg if fg else 0.0)
    grad[o + 7] = (das * A[None]).sum()
    return f, grad


def n_free(model):
    fa, fb, fg = FREE[model]
    return (1 if fa == "tied" else fa + fb) + fg


def start(St, n):
    T = St["T"]
    ap0 = np.clip((St["W01"] / np.maximum(St["W11"], 1e-9)).mean(1), -0.9, 0.95)
    as0 = np.clip((St["M01"] / np.maximum(St["M11"], 1e-9)).mean(1), -0.9, 0.95)
    W = St["W00"] - 2 * ap0[:, None] * St["W01"] + ap0[:, None] ** 2 * St["W11"]
    P0 = np.maximum(W / (T * (n[None] - 1)), 1e-4).mean(1)
    Q = St["M00"] - 2 * as0[:, None] * St["M01"] + as0[:, None] ** 2 * St["M11"]
    S0 = np.maximum(Q / T - P0[:, None] / n[None], 1e-4).mean(1)
    return np.concatenate([np.log(S0), np.log(P0), ap0, as0, np.zeros(8)])


def fit_all(A, L, n, St, models=MODELS):
    R = St["T"].shape[0]
    th0 = start(St, n)
    nobs = float((St["T"] * n[None]).sum())
    out = {}
    for model in models:
        r = minimize(nll_grad, th0, args=(model, A, L, n, St), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=10000))
        al, be, pi, sg, cs, cp, cpi, csi, a1, b1, g1, h1 = unpack(r.x, R, model)
        k = 4 * R + 5 + n_free(model)
        P = np.exp(be[:, None] + b1 * A[None] + cp * L[None])
        ap = pi[:, None] + g1 * A[None] + cpi * L[None]
        stat = P / np.maximum(1 - ap ** 2, 1e-3)
        out[model] = dict(model=model, nll=r.fun, k=k, aic=2 * r.fun + 2 * k, bic=2 * r.fun + k * np.log(nobs),
                          a1_shared=a1, b1_specific=b1, g1_persist=g1, h1_shared_persist=h1,
                          mean_a_p=float(np.mean(pi)), mean_a_s=float(np.mean(sg)),
                          slope_log_stationary_P=float(np.polyfit(np.repeat(A[None], R, 0).ravel(),
                                                                  np.log(stat).ravel(), 1)[0]),
                          converged=bool(r.success))
    return out


def simulate_data(rng, mech, R=40, E=60, n=15, Tlen=(12, 30)):
    A = rng.normal(size=E)
    Lraw = rng.integers(Tlen[0], Tlen[1], E)
    pi = rng.uniform(0.3, 0.6, R)
    sg = rng.uniform(0.4, 0.8, R)
    al = rng.normal(-0.3, 0.2, R)
    be = rng.normal(0.0, 0.2, R)
    eff = dict(a1=0.0, b1=0.0, g1=0.0, h1=0.0)
    if mech == "shared":
        eff["a1"] = 0.3
    elif mech == "private":
        eff["b1"] = -0.3
    elif mech == "persist":
        eff["g1"] = -0.12
    elif mech == "film":
        eff["h1"] = -0.15
    cols = {k: [] for k in STATS}
    for e in range(E):
        T = int(Lraw[e]) + 20
        S = np.exp(al + eff["a1"] * A[e])
        P = np.exp(be + eff["b1"] * A[e])
        ap = np.clip(pi + eff["g1"] * A[e], -0.95, 0.95)
        x = np.zeros((n, T, R))
        for t in range(1, T):
            m = x[:, t - 1].mean(0)
            d = x[:, t - 1] - m
            x[:, t] = np.clip(sg + eff["h1"] * A[e], -0.95, 0.95) * m + ap * d + rng.normal(0, 1, R) * np.sqrt(S) + rng.normal(0, 1, (n, R)) * np.sqrt(P)
        X = x[:, 20:]
        X = X - X.mean(1, keepdims=True)
        st, _ = event_stats(X)
        for k in STATS:
            cols[k].append(st[k])
    St = {k: np.array(v).T for k, v in cols.items()}
    Lz = np.log(Lraw.astype(float))
    Lz = (Lz - Lz.mean()) / Lz.std()
    return (A - A.mean()) / A.std(), Lz, np.full(E, float(n)), St, eff


def do_simulate():
    rng = np.random.default_rng(73)
    A, L, n, St, _ = simulate_data(rng, "private", R=5, E=10)
    th = start(St, n) + rng.normal(0, 0.05, 4 * 5 + 8)
    ok_all = True
    for model in MODELS:
        f, g = nll_grad(th, model, A, L, n, St)
        num = np.zeros_like(th)
        for j in range(len(th)):
            e = np.zeros_like(th); e[j] = 1e-6
            num[j] = (nll_grad(th + e, model, A, L, n, St)[0] - nll_grad(th - e, model, A, L, n, St)[0]) / 2e-6
        err = np.max(np.abs(num - g)) / max(1.0, np.max(np.abs(g)))
        ok_all &= err < 1e-4
        print("gradient check %-20s max rel error %.2e" % (model, err))
    want = dict(null="null", shared="shared_gain", private="private_input", persist="persistence", film="null")
    for mech in ["null", "shared", "private", "persist", "film"]:
        A, L, n, St, eff = simulate_data(rng, mech)
        F = fit_all(A, L, n, St)
        best = min(F.values(), key=lambda d: d["aic"])["model"]
        full = F["full"]
        gap = F[want[mech]]["aic"] - min(d["aic"] for d in F.values())
        ok = best == want[mech] or gap < 2
        ok_all &= ok
        print("planted %-8s (a1 %+.2f b1 %+.2f g1 %+.2f) -> best %-20s (planted model dAIC %.1f) full: a1 %+.3f "
              "b1 %+.3f g1 %+.3f  %s" % (mech, eff["a1"], eff["b1"], eff["g1"], best, gap, full["a1_shared"],
                                         full["b1_specific"], full["g1_persist"], "ok" if ok else "MISMATCH"))
    print("SIMULATION", "PASSED" if ok_all else "FAILED")
    return ok_all


def do_fit(ds, nboot, nperm):
    pg = importlib.import_module("28_window_measures")
    out = os.path.join(pg.OUT_DIR, "state_space")
    os.makedirs(out, exist_ok=True)
    E, St = build_stats(ds)
    g = pd.read_csv(os.path.join(pg.OUT_DIR, "gain_%s.tsv" % ds), sep="\t")
    E["arousal"] = E.event.map(g.groupby("event")["A"].mean())
    keep = E.arousal.notna().values
    E = E[keep].reset_index(drop=True)
    St = {k: v[:, keep] for k, v in St.items()}
    A = ((E.arousal - E.arousal.mean()) / E.arousal.std()).values
    L = np.log(E["T"].values.astype(float))
    L = (L - L.mean()) / L.std()
    n = E.n.values.astype(float)
    np.savez_compressed(os.path.join(out, "ss_stats_%s.npz" % ds), A=A, L=L, n=n, event=E.event.values, **St)
    lines = ["%s: %d regions, %d events, viewers per event %d-%d" % (ds, St["T"].shape[0], len(A), n.min(), n.max())]
    F = pd.DataFrame(fit_all(A, L, n, St).values())
    F["d_aic_vs_best"] = F.aic - F.aic.min()
    F["lr_vs_null"] = 2 * (F.nll[F.model == "null"].values[0] - F.nll)
    F.to_csv(os.path.join(out, "ss_models_%s.tsv" % ds), sep="\t", index=False, float_format="%.6g")
    lines.append(F[["model", "nll", "k", "d_aic_vs_best", "a1_shared", "b1_specific", "g1_persist", "mean_a_p",
                    "slope_log_stationary_P", "converged"]].round(4).to_string(index=False))
    print("\n".join(lines), flush=True)
    if nboot > 0:
        rng = np.random.default_rng(73)
        B = []
        ne = len(A)
        for b in range(nboot):
            idx = rng.integers(0, ne, ne)
            f = fit_all(A[idx], L[idx], n[idx], {k: v[:, idx] for k, v in St.items()})
            best = min(f.values(), key=lambda d: d["aic"])["model"]
            B.append(dict(rep=b, best_aic=best, a1=f["full"]["a1_shared"], b1=f["full"]["b1_specific"],
                          g1=f["full"]["g1_persist"], **{"aic_" + m: f[m]["aic"] for m in MODELS}))
            if (b + 1) % 50 == 0:
                print("  bootstrap %d/%d" % (b + 1, nboot), flush=True)
        B = pd.DataFrame(B)
        B.to_csv(os.path.join(out, "ss_boot_%s.tsv" % ds), sep="\t", index=False, float_format="%.6g")
        lines.append("\nShare of event resamples in which each model has the lowest AIC:")
        lines.append(B.best_aic.value_counts(normalize=True).reindex(MODELS).fillna(0).round(3).to_string())
        full = F[F.model == "full"].iloc[0]
        for c, name in [("a1", "a1_shared"), ("b1", "b1_specific"), ("g1", "g1_persist")]:
            lo, hi = np.percentile(B[c], [2.5, 97.5])
            lines.append("full model %s: %.4f [%.4f, %.4f]; share > 0 = %.3f" % (name, full[name], lo, hi,
                                                                                (B[c] > 0).mean()))
        for m in ["shared_gain", "neural_gain", "persistence", "null"]:
            d = B["aic_" + m] - B["aic_private_input"]
            lines.append("AIC(%s) - AIC(private_input): median %.1f, share > 0 = %.3f" % (m, np.median(d),
                                                                                         (d > 0).mean()))
        d = B["aic_private_input"] - B["aic_private+persistence"]
        lines.append("AIC(private_input) - AIC(private+persistence): median %.1f, share > 0 = %.3f"
                     % (np.median(d), (d > 0).mean()))
        print("\n".join(lines[-12:]), flush=True)
    if nperm > 0:
        rng = np.random.default_rng(730)
        full = F[F.model == "full"].iloc[0]
        Pm = []
        for b in range(nperm):
            f = fit_all(rng.permutation(A), L, n, St, models=["full"])["full"]
            Pm.append((f["a1_shared"], f["b1_specific"], f["g1_persist"]))
        Pm = np.array(Pm)
        pd.DataFrame(Pm, columns=["a1", "b1", "g1"]).to_csv(os.path.join(out, "ss_perm_%s.tsv" % ds), sep="\t",
                                                            index=False, float_format="%.6g")
        lines.append("\nArousal permuted across events (%d permutations, full model): two-sided p" % nperm)
        for j, name in enumerate(["a1_shared", "b1_specific", "g1_persist"]):
            p = (1 + np.sum(np.abs(Pm[:, j]) >= abs(full[name]))) / (nperm + 1)
            lines.append("  %s %.4f: permutation p = %.4f (null SD %.4f)" % (name, full[name], p, Pm[:, j].std()))
        print("\n".join(lines[-4:]), flush=True)
    open(os.path.join(out, "ss_summary_%s.txt" % ds), "w").write("\n".join(lines) + "\n")
    print("DONE:", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["simulate", "sherlock", "filmfest"])
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--perm", type=int, default=200)
    a = ap.parse_args()
    if a.mode == "simulate":
        sys.exit(0 if do_simulate() else 1)
    do_fit(a.mode, a.boot, a.perm)


if __name__ == "__main__":
    main()
