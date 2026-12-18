#!/usr/bin/env python3
# Propofol sedation: variance model with head motion in the viewer-specific variance for each pair of states,
# delete-d jackknife and leave-one-out over participants, low-motion windows and networks (Note S14).
# Input:  output/parcel_ts/propofol/ and head motion (60); likelihood of 58
# Output: output/propofol/propofol_variance_models.tsv, _scales, _jackknife, _loo, _networks, propofol_variance_summary.txt
# Run:    python3 64_propofol_variance.py [--boot 300] [--test]


import argparse
import importlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = "output/propofol"
PAIRS = [("awake", "deep"), ("awake", "light"), ("recovery", "deep"), ("awake", "recovery")]
MODELS = ["null", "private_input", "shared_gain", "neural_gain", "full", "full_no_motion"]
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
FD_LOW = 0.5


def build_windows(D, win, fd_max=None, regions=None):
    out = []
    for st, S in D.items():
        subs = sorted(S)
        T = min(len(S[s][0]) for s in subs)
        for w0 in range(0, T - win + 1, win):
            sl = slice(w0, w0 + win)
            keep = []
            for s in subs:
                X = S[s][0][sl]
                if regions is not None:
                    X = X[:, regions]
                f = float(np.nanmean(S[s][1][sl]))
                if np.isfinite(X).all() and np.isfinite(f) and (fd_max is None or f <= fd_max):
                    keep.append((s, X, f))
            if len(keep) < 5:
                continue
            X = np.stack([k[1] for k in keep]).astype(np.float64)
            out.append(dict(state=st, window=w0 // win, subs=[k[0] for k in keep], fd=np.array([k[2] for k in keep]),
                            X=X - X.mean(1, keepdims=True)))
    return out


def model_units(wins, pair, fd_mu_sd, sub_weights=None):
    hi, lo = pair
    sel = [w for w in wins if w["state"] in pair]
    A = np.array([1.0 if w["state"] == hi else 0.0 for w in sel])
    A = (A - A.mean()) / A.std()
    mu, sd = fd_mu_sd
    U = []
    for w, a in zip(sel, A):
        idx = list(range(len(w["subs"])))
        if sub_weights is not None:
            idx = [i for i in idx for _ in range(sub_weights.get(w["subs"][i], 0))]
            if len(idx) < 3:
                continue
        X = w["X"][idx]
        U.append(dict(X=X, A=a, D=(w["fd"][idx] - mu) / sd, q=(X ** 2).sum(1), T=X.shape[1], state=w["state"]))
    return U


def fit(F, U, th0=None):
    f = F.fit_all(U, np.arange(len(U)), th0)
    f["full_no_motion"] = dict(f.pop("full_no_individual"), model="full_no_motion")
    return f


def scales(F, fit_full, U, R):
    al, be, a1, b1, b2 = F.unpack(fit_full["theta"], "full", R)
    Ahi = max(u["A"] for u in U); Alo = min(u["A"] for u in U)
    S_hi, S_lo = np.exp(al + a1 * Ahi).mean(), np.exp(al + a1 * Alo).mean()
    P_hi, P_lo = np.exp(be + b1 * Ahi).mean(), np.exp(be + b1 * Alo).mean()
    dS, dP = S_hi - S_lo, P_hi - P_lo
    return dict(dlogS=a1 * (Ahi - Alo), dlogP=b1 * (Ahi - Alo), S_alert=S_hi, S_less=S_lo, P_alert=P_hi,
                P_less=P_lo, dS=dS, dP=dP, share_specific=abs(dP) / (abs(dS) + abs(dP)),
                abs_dlogP_minus_abs_dlogS=abs(b1) - abs(a1), abs_dP_minus_abs_dS=abs(dP) - abs(dS), b2_fd=b2)


def summarize(F, fits, U, R, label):
    rows = []
    best = min(v["aic"] for m, v in fits.items() if m != "full_no_motion")
    for m in MODELS:
        d = {k: v for k, v in fits[m].items() if k != "theta"}
        d["d_aic_vs_best"] = d["aic"] - best
        d["analysis"] = label
        rows.append(d)
    sc = scales(F, fits["full"], U, R)
    return rows, sc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    ps = importlib.import_module("60_propofol_states")
    F = importlib.import_module("58_variance_models_bodily")
    rng = np.random.default_rng(69)
    D, net = ps.load()
    print("viewers per state:", {k: len(v) for k, v in D.items()}, flush=True)
    wins = build_windows(D, ps.WIN)
    allfd = np.concatenate([w["fd"] for w in wins])
    fdz = (allfd.mean(), allfd.std())
    R = wins[0]["X"].shape[2]
    print("mean FD per state:", {st: round(float(np.concatenate([w["fd"] for w in wins if w["state"] == st]).mean()), 3)
                                for st in D}, flush=True)
    rows, srows, lines = [], [], []
    keep_fit = {}
    for pair in PAIRS:
        lab = f"{pair[0]}_vs_{pair[1]}"
        U = model_units(wins, pair, fdz)
        fits = fit(F, U)
        keep_fit[pair] = (U, fits)
        r, sc = summarize(F, fits, U, R, lab)
        rows += r
        srows.append(dict(analysis=lab, **sc))
    wl = build_windows(D, ps.WIN, fd_max=FD_LOW)
    Ul = model_units(wl, PAIRS[0], fdz) if len({w["state"] for w in wl if w["state"] in PAIRS[0]}) == 2 else []
    if Ul:
        fl = fit(F, Ul)
        r, sc = summarize(F, fl, Ul, R, f"awake_vs_deep_fd<={FD_LOW}")
        rows += r
        srows.append(dict(analysis=f"awake_vs_deep_fd<={FD_LOW}", n_viewer_windows=sum(len(u["D"]) for u in Ul),
                          n_windows_deep=sum(u["state"] == "deep" for u in Ul), **sc))
    else:
        print(f"low-motion check skipped: too few deep-sedation windows with >= 5 viewers at FD <= {FD_LOW}")
    M, S = pd.DataFrame(rows), pd.DataFrame(srows)
    with pd.option_context("display.width", 240, "display.max_rows", 200):
        lines.append("Model fits (A = 1 for the more alert state; b2 = head-motion term in viewer-specific variance):")
        lines.append(M[["analysis", "model", "nll", "aic", "d_aic_vs_best", "a1_shared", "b1_specific_shared",
                        "b2_specific_individual", "converged"]].round(4).to_string(index=False))
        lines.append("\nSize of the state change (full model, at mean FD): log scale and absolute variance:")
        lines.append(S.round(4).to_string(index=False))
    print("\n".join(lines), flush=True)
    subs = sorted({s for w in wins for s in w["subs"]})
    U0, f0 = keep_fit[PAIRS[0]]
    th0 = {m: f0["full_no_motion" if m == "full_no_individual" else m]["theta"] for m in F.MODELS}
    nb = 100 if a.test else a.boot
    n_sub = len(subs)
    d_out = int(round(0.3 * n_sub))
    B = []
    for b in range(nb):
        out_ = set(rng.choice(subs, d_out, replace=False))
        wts = {x: (0 if x in out_ else 1) for x in subs}
        Ub = model_units(wins, PAIRS[0], fdz, wts)
        if len({u["state"] for u in Ub}) < 2:
            continue
        fb = fit(F, Ub, th0)
        sc = scales(F, fb["full"], Ub, R)
        best = min((v for m, v in fb.items() if m != "full_no_motion"), key=lambda d: d["aic"])["model"]
        B.append(dict(rep=b, best_aic=best, a1=fb["full"]["a1_shared"], b1=fb["full"]["b1_specific_shared"],
                      b2=fb["full"]["b2_specific_individual"], aic_pi_minus_sg=fb["private_input"]["aic"] -
                      fb["shared_gain"]["aic"], **{k: sc[k] for k in ["dlogS", "dlogP", "dS", "dP", "share_specific",
                                                                     "abs_dlogP_minus_abs_dlogS", "abs_dP_minus_abs_dS"]}))
        if (b + 1) % 100 == 0:
            print(f"  delete-{d_out} jackknife {b + 1}/{nb}", flush=True)
    B = pd.DataFrame(B)
    L = []
    for s in subs:
        wts = {x: (0 if x == s else 1) for x in subs}
        Uj = model_units(wins, PAIRS[0], fdz, wts)
        fj = fit(F, Uj, th0)
        sc = scales(F, fj["full"], Uj, R)
        L.append(dict(left_out=s, a1=fj["full"]["a1_shared"], b1=fj["full"]["b1_specific_shared"],
                      b2=fj["full"]["b2_specific_individual"], best_aic=min(
                          (v for m, v in fj.items() if m != "full_no_motion"), key=lambda d: d["aic"])["model"],
                      aic_pi_minus_sg=fj["private_input"]["aic"] - fj["shared_gain"]["aic"],
                      share_specific=sc["share_specific"]))
    L = pd.DataFrame(L)
    full0 = dict(a1=f0["full"]["a1_shared"], b1=f0["full"]["b1_specific_shared"], b2=f0["full"]["b2_specific_individual"],
                 aic_pi_minus_sg=f0["private_input"]["aic"] - f0["shared_gain"]["aic"], **scales(F, f0["full"], U0, R))
    infl = (n_sub - d_out) / d_out
    lb = [f"\nAwake vs deep, full model with motion: estimate and delete-{d_out} jackknife over viewers "
          f"({len(B)} random subsets of {n_sub - d_out} of {n_sub} viewers; SE = sqrt((n-d)/d * var); 95% CI = est +/- 1.96 SE):",
          "  best model share in subsets: " + str(B.best_aic.value_counts(normalize=True).round(3).to_dict())]
    for c in ["a1", "b1", "b2", "dlogS", "dlogP", "dS", "dP", "share_specific", "abs_dlogP_minus_abs_dlogS",
              "abs_dP_minus_abs_dS", "aic_pi_minus_sg"]:
        se = np.sqrt(infl * B[c].var())
        lb.append(f"  {c}: {full0[c]:.4f} [{full0[c] - 1.96 * se:.4f}, {full0[c] + 1.96 * se:.4f}], SE {se:.4f}, "
                  f"z {full0[c] / se if se > 0 else np.nan:.2f}; share of subsets > 0 = {(B[c] > 0).mean():.3f}")
    lb.append(f"Leave-one-viewer-out ({len(L)}): a1 {L.a1.min():.3f} to {L.a1.max():.3f}; b1 {L.b1.min():.3f} to "
              f"{L.b1.max():.3f}; private_input better than shared_gain in {(L.aic_pi_minus_sg < 0).sum()}/{len(L)}; "
              f"share of change that is viewer-specific {L.share_specific.min():.3f} to {L.share_specific.max():.3f}")
    print("\n".join(lb), flush=True)
    lines += lb
    Nt = []
    if not a.test:
        for nn in NETS:
            reg = np.where(net == nn)[0]
            wn = build_windows(D, ps.WIN, regions=reg)
            Un = model_units(wn, PAIRS[0], fdz)
            fn = fit(F, Un)
            sc = scales(F, fn["full"], Un, len(reg))
            Nt.append(dict(network=nn, regions=len(reg), a1=fn["full"]["a1_shared"],
                           b1=fn["full"]["b1_specific_shared"], b2=fn["full"]["b2_specific_individual"],
                           aic_pi_minus_sg=fn["private_input"]["aic"] - fn["shared_gain"]["aic"],
                           share_specific=sc["share_specific"], dS=sc["dS"], dP=sc["dP"]))
        Nt = pd.DataFrame(Nt)
        lines += ["\nAwake vs deep by network (full model with motion):", Nt.round(4).to_string(index=False)]
        print("\n".join(lines[-2:]))
    if a.test:
        print("TEST ONLY: nothing written")
        return
    os.makedirs(OUT, exist_ok=True)
    M.to_csv(os.path.join(OUT, "propofol_variance_models.tsv"), sep="\t", index=False, float_format="%.6g")
    S.to_csv(os.path.join(OUT, "propofol_variance_scales.tsv"), sep="\t", index=False, float_format="%.6g")
    B.to_csv(os.path.join(OUT, "propofol_variance_jackknife.tsv"), sep="\t", index=False, float_format="%.6g")
    L.to_csv(os.path.join(OUT, "propofol_variance_loo.tsv"), sep="\t", index=False, float_format="%.6g")
    Nt.to_csv(os.path.join(OUT, "propofol_variance_networks.tsv"), sep="\t", index=False, float_format="%.6g")
    open(os.path.join(OUT, "propofol_variance_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("DONE:", OUT)


if __name__ == "__main__":
    main()
