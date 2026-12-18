#!/usr/bin/env python3
# HCP 7T: variance model with film arousal decoded from brain connectivity for all viewers (Note S4).
# extract: 208-region series from the HCP CIFTI files; score: decoded arousal per TR from the four
# Generalized Arousal models; fit: variance model on 15 s windows (arousal decoded in one half of the viewers
# and used to model the other half), with resamples of clips and of windows.
# Input:  data/hcp7t/ and data/hcp7t/resources/ (42; Schaefer 200-parcel 17-network dlabel from
#         github.com/ThomasYeoLab/CBIG), data/repos/GeneralizedArousal (14), output/parcel_ts/hcp7t/ (43)
# Output: output/parcel_ts/hcp7t/<sub>/*_ga208.tsv, output/cpm_tc/hcp7t/, output/hcp7t_decoded/
# Run:    python3 63_hcp7t_decoded_variance.py extract | score | fit [--test] [--boot 500]
#         python3 63_hcp7t_decoded_variance.py simulate   (recovery check on simulated data)


import argparse
import glob
import importlib
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PDIR = "output/parcel_ts/hcp7t"
RES = "data/hcp7t/resources"
RAW = "data/hcp7t"
DL17 = os.path.join(RES, "Schaefer2018_200Parcels_17Networks_order.dlabel.nii")
GA_REPO = "data/repos/GeneralizedArousal"
GA_ATLAS = os.path.join(GA_REPO, "3_atlases", "Schaefer", "Schaefer200_17N_plus_8ROIs_208Parcels.nii.gz")
CPM_DIR = "output/cpm_tc/hcp7t"
OUT = "output/hcp7t_decoded"
RUNS = ["MOVIE1_7T_AP", "MOVIE2_7T_PA", "MOVIE3_7T_PA", "MOVIE4_7T_AP"]
CPMS = ["Pupil_Rest", "EEG_Rest", "Pupil_Story", "Movies"]
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
MODELS = ["null", "private_input", "shared_gain", "neural_gain", "full"]
SHIFT, WIN, MIN_HALF = 5, 15, 5


_MAP = {}


def ga_labels(img):
    import nibabel as nib
    hx = importlib.import_module("43_hcp7t_extract")
    ax = img.header.get_axis(1)
    if ax.size in _MAP:
        return _MAP[ax.size]
    d = hx.load_dlabel(DL17)
    lab17 = np.asarray(d.get_fdata()).ravel().astype(int)
    surf = {name: dict(zip(bm.vertex, lab17[slc])) for name, slc, bm in d.header.get_axis(1).iter_structures()
            if "CORTEX" in name}
    lab = np.zeros(ax.size, int)
    for name, slc, bm in ax.iter_structures():
        idx = np.arange(ax.size)[slc]
        if name in surf:
            lab[idx] = [surf[name].get(v, 0) for v in bm.vertex]
        else:
            t = hx.vol_lookup(GA_ATLAS, bm.voxel, ax.affine)
            lab[idx] = np.where(t > 200, t, 0)
    _MAP[ax.size] = lab
    return lab


def extract_sub(sub, verbose=False):
    import nibabel as nib
    rows = []
    for run in RUNS:
        out = os.path.join(PDIR, sub, f"{sub}_{run}_ga208.tsv")
        f = os.path.join(RAW, sub, "Results", f"tfMRI_{run}", f"tfMRI_{run}_Atlas_MSMAll_hp2000_clean.dtseries.nii")
        if os.path.exists(out) and not verbose:
            rows.append(dict(sub=sub, run=run, status="exists")); continue
        if not os.path.exists(f):
            rows.append(dict(sub=sub, run=run, status="missing dtseries")); continue
        img = nib.load(f)
        X = np.asarray(img.get_fdata(dtype=np.float32))
        lab = ga_labels(img)
        P = np.column_stack([X[:, lab == k].mean(1) if (lab == k).any() else np.full(len(X), np.nan)
                             for k in range(1, 209)])
        pd.DataFrame(P, columns=[f"roi{k:03d}" for k in range(1, 209)]).to_csv(out, sep="\t", index=False,
                                                                                float_format="%.4f")
        r = dict(sub=sub, run=run, status="ok", n_tr=len(X), empty_rois=int(np.isnan(P).all(0).sum()))
        if verbose:
            cnt = np.bincount(lab, minlength=209)[1:]
            r.update(min_cortex_go=int(cnt[:200].min()), median_cortex_go=float(np.median(cnt[:200])),
                     subcortex_go=cnt[200:].tolist())
            print(r, flush=True)
        rows.append(r)
    return rows


def viewers():
    return sorted({os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(PDIR, "*", "*_extra.tsv"))})


def do_extract(test):
    for f in [DL17, GA_ATLAS]:
        print(("found   " if os.path.exists(f) else "MISSING ") + f, flush=True)
        if not os.path.exists(f):
            sys.exit("missing input; see the Input lines at the top")
    subs = viewers()
    print(f"{len(subs)} extracted HCP viewers", flush=True)
    if test:
        extract_sub(subs[0], verbose=True)
        return
    with Pool(6) as p:
        rows = sum(p.map(extract_sub, subs), [])
    S = pd.DataFrame(rows)
    print(S.status.value_counts().to_string())
    if "empty_rois" in S:
        print("runs with empty ROIs:", int((S.empty_rois.fillna(0) > 0).sum()))
    print("EXTRACT DONE")


_W = None


def score_sub(sub):
    pca = importlib.import_module("14_decoded_arousal")
    global _W
    if _W is None:
        _W = pca.get_repo()
    iu = np.triu_indices(208, 1)
    n = 0
    for run in RUNS:
        f = os.path.join(PDIR, sub, f"{sub}_{run}_ga208.tsv")
        out = os.path.join(CPM_DIR, f"{sub}_{run}_cpm.tsv")
        if not os.path.exists(f) or os.path.exists(out):
            continue
        ts = pca.clean(pd.read_csv(f, sep="\t").values, gsr=True)
        a = pca.sliding_arousal(ts, 1.0, _W, iu)
        pd.DataFrame(a)[CPMS].to_csv(out, sep="\t", index=False, float_format="%.6f")
        n += 1
    return n


def do_score(test):
    os.makedirs(CPM_DIR, exist_ok=True)
    subs = [s for s in viewers() if glob.glob(os.path.join(PDIR, s, "*_ga208.tsv"))]
    print(f"{len(subs)} viewers with 208-ROI series", flush=True)
    if test:
        score_sub(subs[0])
        for f in sorted(glob.glob(os.path.join(CPM_DIR, f"{subs[0]}_*_cpm.tsv"))):
            d = pd.read_csv(f, sep="\t")
            print(os.path.basename(f), d.shape, "valid TRs", int(d.notna().all(axis=1).sum()))
            print("  correlation between CPMs:\n", d.corr().round(2).to_string())
        return
    with Pool(6) as p:
        n = sum(p.map(score_sub, subs))
    print(f"SCORE DONE: {n} runs scored")


def nll_grad(theta, model, A, n, T, Q1, W):
    R = T.shape[0]
    al, be = theta[:R], theta[R:2 * R]
    a1, b1 = theta[2 * R], theta[2 * R + 1]
    if model == "null":
        a1 = b1 = 0.0
    elif model == "private_input":
        a1 = 0.0
    elif model == "shared_gain":
        b1 = 0.0
    elif model == "neural_gain":
        b1 = a1
    S = np.exp(al[:, None] + a1 * A[None])
    P = np.exp(be[:, None] + b1 * A[None])
    lam = P + n[None] * S
    f = 0.5 * np.sum(T * np.log(lam) + Q1 / lam + (n[None] - 1) * T * np.log(P) + W / P)
    g1 = 0.5 * (T / lam - Q1 / lam ** 2)
    g2 = 0.5 * ((n[None] - 1) * T / P - W / P ** 2)
    dS = g1 * n[None] * S
    dP = (g1 + g2) * P
    ga, gb = (dS * A[None]).sum(), (dP * A[None]).sum()
    if model == "null":
        ga = gb = 0.0
    elif model == "private_input":
        ga = 0.0
    elif model == "shared_gain":
        gb = 0.0
    elif model == "neural_gain":
        ga, gb = ga + gb, 0.0
    return f, np.concatenate([dS.sum(1), dP.sum(1), [ga, gb]])


def fit_all(A, n, T, Q1, W, th0=None):
    R = T.shape[0]
    S0 = np.maximum((Q1 / T - W / (T * (n[None] - 1))) / n[None], 1e-3).mean(1)
    P0 = np.maximum(W / (T * (n[None] - 1)), 1e-3).mean(1)
    base = np.concatenate([np.log(S0), np.log(P0), np.zeros(2)])
    nobs = float((T * n[None]).sum())
    out = {}
    for m in MODELS:
        r = minimize(nll_grad, base if th0 is None else th0[m], args=(m, A, n, T, Q1, W), jac=True,
                     method="L-BFGS-B", options=dict(maxiter=5000))
        a1, b1 = r.x[2 * R], r.x[2 * R + 1]
        a1 = 0.0 if m in ("null", "private_input") else a1
        b1 = 0.0 if m in ("null", "shared_gain") else (a1 if m == "neural_gain" else b1)
        k = 2 * R + {"null": 0, "full": 2}.get(m, 1)
        S_hi = np.exp(r.x[:R] + a1).mean(); S_lo = np.exp(r.x[:R] - a1).mean()
        P_hi = np.exp(r.x[R:2 * R] + b1).mean(); P_lo = np.exp(r.x[R:2 * R] - b1).mean()
        out[m] = dict(model=m, nll=r.fun, k=k, aic=2 * r.fun + 2 * k, bic=2 * r.fun + k * np.log(nobs),
                      a1_shared=a1, b1_specific=b1, converged=bool(r.success),
                      S_at_plus1sd=S_hi, S_at_minus1sd=S_lo, P_at_plus1sd=P_hi, P_at_minus1sd=P_lo, theta=r.x)
    return out


def table(fits):
    F = pd.DataFrame([{k: v for k, v in d.items() if k != "theta"} for d in fits.values()])
    F["d_aic_vs_best"] = F.aic - F.aic.min()
    F["lr_vs_null"] = 2 * (F.nll[F.model == "null"].values[0] - F.nll)
    return F


def bootstrap(A, n, T, Q1, W, clusters, nboot, fits, seed):
    rng = np.random.default_rng(seed)
    th0 = {m: fits[m]["theta"] for m in MODELS}
    if clusters is None:
        groups = [np.array([u]) for u in range(len(A))]
    else:
        groups = [np.flatnonzero(clusters == c) for c in pd.unique(clusters)]
    B = []
    for b in range(nboot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        f = fit_all(A[idx], n[idx], T[:, idx], Q1[:, idx], W[:, idx], th0)
        best = min(f.values(), key=lambda d: d["aic"])["model"]
        B.append(dict(rep=b, best_aic=best, a1_full=f["full"]["a1_shared"], b1_full=f["full"]["b1_specific"],
                      **{"aic_" + m: f[m]["aic"] for m in MODELS}))
    return pd.DataFrame(B)


def boot_lines(B, fits, label):
    L = [f"  {label}: share of resamples with the lowest AIC: " +
         ", ".join(f"{m} {v:.3f}" for m, v in B.best_aic.value_counts(normalize=True).reindex(MODELS).fillna(0)
                   .items())]
    for c, k in [("a1_full", "a1_shared"), ("b1_full", "b1_specific")]:
        lo, hi = np.percentile(B[c], [2.5, 97.5])
        L.append(f"    {c} = {fits['full'][k]:.4f} [{lo:.4f}, {hi:.4f}]; share > 0 = {(B[c] > 0).mean():.3f}")
    for m in ["shared_gain", "neural_gain", "null"]:
        d = B["aic_" + m] - B["aic_private_input"]
        L.append(f"    AIC({m}) - AIC(private_input): median {np.median(d):.1f}, share > 0 = {(d > 0).mean():.3f}")
    return L


def suff(X):
    n, T = X.shape[:2]
    m = X.mean(0)
    return T, n, n * (m ** 2).sum(0), ((X - m) ** 2).sum((0, 1))


def zrun(v, ok):
    v = v.astype(float).copy()
    v[~ok] = np.nan
    sd = np.nanstd(v)
    return (v - np.nanmean(v)) / (sd if sd > 0 else 1)


def build_units(test):
    hcp = importlib.import_module("44_hcp7t_tests")
    hx = importlib.import_module("43_hcp7t_extract")
    mat = importlib.import_module("36_bodily_arousal_tests")
    subs = None
    if test:
        subs = [s for s in viewers() if len(glob.glob(os.path.join(CPM_DIR, f"{s}_*_cpm.tsv"))) >= 2][:12]
    data = hcp.load(subs)
    lab = pd.read_csv(os.path.join(mat.PARCEL, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    cortex = np.where(lab["network"].values != "Subcortex")[0]
    allsubs = sorted({s for k, D in data.items() for s in D
                      if os.path.exists(os.path.join(CPM_DIR, f"{s}_{k[:-3]}_cpm.tsv"))})
    perm = np.random.default_rng(68).permutation(len(allsubs))
    half = {allsubs[j]: int(k % 2) for k, j in enumerate(perm)}
    rows, stats = [], []
    for key, D in data.items():
        run = key[:-3]
        mv = int(run[5])
        T = min(len(D[s][0]) for s in D)
        clip, _ = hx.clip_labels(run, T)
        last = clip.max()
        dec, pup = {}, {}
        for s in D:
            f = os.path.join(CPM_DIR, f"{s}_{run}_cpm.tsv")
            if not os.path.exists(f):
                continue
            C = pd.read_csv(f, sep="\t")
            n = min(len(C), T)
            ok = np.zeros(len(C), bool)
            ok[:T] = np.isfinite(D[s][0][:T]).all(1)
            Z = np.column_stack([mat.shift_up(C[m].values[:, None], SHIFT)[:, 0] for m in CPMS])
            Z = np.column_stack([zrun(Z[:, j], ok) for j in range(len(CPMS))])[:T]
            dec[s] = dict(fair3=np.nanmean(Z[:, :3], 1), movies=Z[:, 3])
            p = D[s][2]["pupil"].values.astype(float)[:T]
            pup[s] = zrun(p, np.isfinite(p)) if np.isfinite(p).sum() > 50 else np.full(T, np.nan)
        for w0 in range(0, T - WIN + 1, WIN):
            sl = slice(w0, w0 + WIN)
            c = clip[w0]
            if c == 0 or (clip[sl] != c).any():
                continue
            keep = []
            for s in D:
                if s not in dec:
                    continue
                X = D[s][0][sl][:, cortex]
                fa, mo = dec[s]["fair3"][sl], dec[s]["movies"][sl]
                if np.isfinite(X).all() and np.isfinite(fa).sum() >= 10 and np.isfinite(mo).sum() >= 10:
                    keep.append((s, X, np.nanmean(fa), np.nanmean(mo), np.nanmean(pup[s][sl])
                                 if np.isfinite(pup[s][sl]).sum() >= 8 else np.nan))
            if len(keep) < 2 * MIN_HALF:
                continue
            X = np.stack([k[1] for k in keep]).astype(np.float64)
            X = X - X.mean(1, keepdims=True)
            h = np.array([half[k[0]] for k in keep])
            fa = np.array([k[2] for k in keep]); mo = np.array([k[3] for k in keep]); pu = np.array([k[4] for k in keep])
            if min((h == 0).sum(), (h == 1).sum()) < MIN_HALF:
                continue
            cl = "repeat" if c == last else f"m{mv}_c{c}"
            u = dict(key=key, run=run, window=w0 // WIN, clip=cl, n_all=len(keep), n_h0=int((h == 0).sum()),
                     n_h1=int((h == 1).sum()), fair3_all=fa.mean(), movies_all=mo.mean(),
                     fair3_h0=fa[h == 0].mean(), fair3_h1=fa[h == 1].mean(),
                     movies_h0=mo[h == 0].mean(), movies_h1=mo[h == 1].mean(),
                     pupil_all=np.nanmean(pu) if np.isfinite(pu).sum() >= 5 else np.nan,
                     n_pupil=int(np.isfinite(pu).sum()))
            rows.append(u)
            stats.append(dict(all=suff(X), h0=suff(X[h == 0]), h1=suff(X[h == 1])))
    U = pd.DataFrame(rows)
    print(f"  {len(U)} windows in {U['clip'].nunique()} clips, {len(allsubs)} viewers, viewers per window "
          f"{U.n_all.min()}-{U.n_all.max()} (halves {min(U.n_h0.min(), U.n_h1.min())}-"
          f"{max(U.n_h0.max(), U.n_h1.max())})", flush=True)
    return U, stats


def arrays(U, stats, variant):
    A, n, T, Q1, W, cl = [], [], [], [], [], []
    dec = "movies" if variant.startswith("movies") else "fair3"
    for i, u in U.iterrows():
        if variant == "fair3_all":
            parts = [("all", u[f"{dec}_all"])]
        else:
            parts = [("h0", u[f"{dec}_h1"]), ("h1", u[f"{dec}_h0"])]
        for p, a in parts:
            t, nn, q, w = stats[i][p]
            A.append(a); n.append(nn); T.append(np.full(len(q), float(t))); Q1.append(q); W.append(w); cl.append(u["clip"])
    A, cl = np.array(A, float), np.array(cl)
    if variant.endswith("withinclip"):
        A = A - pd.Series(A).groupby(cl).transform("mean").values
    A = (A - A.mean()) / A.std()
    return A, np.array(n, float), np.array(T).T, np.array(Q1).T, np.array(W).T, cl


def do_fit(a):
    U, stats = build_units(a.test)
    v = U[["fair3_all", "movies_all", "pupil_all"]].dropna()
    print(f"\nValidation over windows (n = {len(v)} with >= 5 pupil viewers): r(shared fair3, shared pupil) = "
          f"{v.fair3_all.corr(v.pupil_all):.3f}; r(shared Movies CPM, shared pupil) = "
          f"{v.movies_all.corr(v.pupil_all):.3f}; r(fair3, Movies) = {U.fair3_all.corr(U.movies_all):.3f}")
    print(f"Split-half agreement of shared decoded arousal over windows: fair3 r = "
          f"{U.fair3_h0.corr(U.fair3_h1):.3f}, Movies r = {U.movies_h0.corr(U.movies_h1):.3f}", flush=True)
    variants = ["fair3_crossfit", "fair3_all", "movies_crossfit", "fair3_withinclip"]
    lines = []
    if not a.test:
        os.makedirs(OUT, exist_ok=True)
        U.to_csv(os.path.join(OUT, "decoded_units_hcp7t.tsv"), sep="\t", index=False, float_format="%.5f")
    for vname in variants:
        A, n, T, Q1, W, cl = arrays(U, stats, vname)
        if a.test and vname == variants[0]:
            th = np.concatenate([np.full(T.shape[0], -1.0), np.zeros(T.shape[0]), [.2, -.1]])
            f, g = nll_grad(th, "full", A, n, T, Q1, W)
            for j in [0, T.shape[0], len(th) - 2, len(th) - 1]:
                e = np.zeros_like(th); e[j] = 1e-5
                num = (nll_grad(th + e, "full", A, n, T, Q1, W)[0] - nll_grad(th - e, "full", A, n, T, Q1, W)[0]) / 2e-5
                print(f"  gradient check param {j}: analytic {g[j]:.4f}, numeric {num:.4f}")
        fits = fit_all(A, n, T, Q1, W)
        start = len(lines)
        F = table(fits)
        F["variant"] = vname
        lines.append(f"\n=== {vname}: {T.shape[1]} units, {len(set(cl))} clips, {T.shape[0]} regions ===")
        with pd.option_context("display.width", 240):
            lines.append(F[["model", "nll", "aic", "d_aic_vs_best", "lr_vs_null", "a1_shared", "b1_specific",
                            "S_at_minus1sd", "S_at_plus1sd", "P_at_minus1sd", "P_at_plus1sd", "converged"]]
                         .round(5).to_string(index=False))
        nb_c = a.boot if vname == "fair3_crossfit" else max(a.boot // 2, 10) if not a.test else 10
        Bc = bootstrap(A, n, T, Q1, W, cl, 10 if a.test else nb_c, fits, 68)
        lines += boot_lines(Bc, fits, f"clip bootstrap ({len(Bc)})")
        if vname in ("fair3_crossfit", "fair3_all"):
            Bw = bootstrap(A, n, T, Q1, W, None, 10 if a.test else max(a.boot // 2, 10), fits, 6868)
            lines += boot_lines(Bw, fits, f"window bootstrap ({len(Bw)})")
        print("\n".join(lines[start:]), flush=True)
        if not a.test:
            F.to_csv(os.path.join(OUT, f"variance_models_{vname}.tsv"), sep="\t", index=False, float_format="%.6g")
            Bc.to_csv(os.path.join(OUT, f"variance_boot_{vname}.tsv"), sep="\t", index=False, float_format="%.6g")
    head = ["HCP 7T decoded arousal variance model",
            "Predictions (suppression account, as in the two films): private_input beats shared_gain; b1 < 0; a1 not > 0."]
    if a.test:
        print("TEST ONLY: nothing written")
        return
    open(os.path.join(OUT, "variance_summary.txt"), "w").write("\n".join(head + lines) + "\n")
    print("\n".join(head + lines))
    print("DONE:", OUT)


def do_simulate():
    rng = np.random.default_rng(1)
    R, U, n, T = 40, 300, 40, 15
    al, be = rng.normal(-1.5, .3, R), rng.normal(0, .2, R)
    A = rng.normal(0, 1, U)
    for name, a1, b1 in [("private_input", 0.0, -.10), ("shared_gain", .15, 0.0), ("null", 0.0, 0.0)]:
        Tm, Q1, W = np.full((R, U), float(T)), np.zeros((R, U)), np.zeros((R, U))
        for u in range(U):
            S = np.exp(al + a1 * A[u]); P = np.exp(be + b1 * A[u])
            s = rng.normal(0, 1, (T, R)) * np.sqrt(S)
            X = s[None] + rng.normal(0, 1, (n, T, R)) * np.sqrt(P)
            X = X - X.mean(1, keepdims=True)
            _, _, Q1[:, u], W[:, u] = suff(X)
        f = fit_all(A, np.full(U, float(n)), Tm, Q1, W)
        best = min(f.values(), key=lambda d: d["aic"])["model"]
        print(f"planted {name} (a1 {a1}, b1 {b1}): best AIC = {best}; full a1 {f['full']['a1_shared']:.3f}, "
              f"b1 {f['full']['b1_specific']:.3f}; AIC(shared_gain)-AIC(private_input) "
              f"{f['shared_gain']['aic'] - f['private_input']['aic']:.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["extract", "score", "fit", "simulate"])
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--boot", type=int, default=500, help="clip-bootstrap resamples for the primary variant")
    a = ap.parse_args()
    if a.mode == "extract":
        do_extract(a.test)
    elif a.mode == "score":
        do_score(a.test)
    elif a.mode == "simulate":
        do_simulate()
    else:
        do_fit(a)


if __name__ == "__main__":
    main()
