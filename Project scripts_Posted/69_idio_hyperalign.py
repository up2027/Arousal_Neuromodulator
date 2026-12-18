#!/usr/bin/env python3
# Hyperalignment control for 68: region-wise orthogonal Procrustes alignment of each viewer's voxels to a common
# template, cross-validated by movie run; shared and idiosyncratic reinstatement recomputed in the common space and,
# for the same events, in anatomical space.
# Input:  as 68 (output/afni_preproc/ movie + recall runs, events, recall timing as in 30)
# Output: output/idio_hyperalign/ patterns_ha_<dataset>.pkl, idio_rs_{ha,anat_cv}_<dataset>.tsv,
#         idio_rs_T1_{ha,anat_cv}_<dataset>.tsv, idio_rs_models_{ha,anat_cv}_<dataset>.tsv, ha_fit_<dataset>.tsv
# Run:    python3 69_idio_hyperalign.py mock   (recovery check on simulated data)
#         python3 69_idio_hyperalign.py sherlock | filmfest;
#         python3 69_idio_hyperalign.py models <dataset>

import argparse
import importlib
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
prr = importlib.import_module("30_recall_reinstatement")
ir = importlib.import_module("68_idio_reinstatement")

OUT = os.path.join(prr.OUT_DIR, "idio_hyperalign")
NETS = prr.NETS


def procrustes(X, Y):
    U, _, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)
    return (U @ Vt).astype(np.float32)


def hyperalign(Ds):
    T = Ds[0].copy()
    for i, D in enumerate(Ds[1:], 1):
        T = (T * i + D @ procrustes(D, T)) / (i + 1)
    T = np.mean([D @ procrustes(D, T) for D in Ds], 0)
    return [procrustes(D, T) for D in Ds]


def loo_corr(Ds):
    out = []
    S = np.sum(Ds, 0)
    for D in Ds:
        G = (S - D) / (len(Ds) - 1)
        a, b = D - D.mean(0), G - G.mean(0)
        den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
        r = np.where(den > 0, (a * b).sum(0) / np.where(den > 0, den, 1), np.nan)
        out.append(np.nanmean(r))
    return float(np.mean(out))


def load_dataset(ds, subs, ev, rt):
    labels = pd.read_csv(os.path.join(prr.PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    atlas = os.path.join(prr.PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_MNI2mm.nii.gz")
    movie_runs = list(dict.fromkeys(ev.run))
    TS, EV, REC, RLEN, ref_regions = {}, {}, {}, {}, None
    for s in subs:
        d = os.path.join(prr.AFNI_OUT, ds, s)
        num = int(s.split("-")[1])
        first = os.path.join(d, f"{s}_{movie_runs[0]}_errts_MNI3mm.nii.gz")
        if not os.path.exists(first):
            print(f"  {s}: no movie data, skipped", flush=True)
            continue
        _, A = prr.masks_for(first, atlas, labels)
        flatA = A.ravel()
        regions = [np.where(flatA == i)[0] for i in range(1, 201)]
        if ref_regions is None:
            ref_regions = regions
        elif any(len(a) != len(b) or (a != b).any() for a, b in zip(regions, ref_regions)):
            sys.exit("atlas voxels differ between viewers: data are not on the same MNI grid")
        cvox = np.concatenate(regions)
        crop = (lambda run: prr.CROP_BEGIN.get(run, {}).get(num, 0) if ds == "sherlock" else 0)
        TS[s], EV[s], REC[s], RLEN[s] = {}, {}, {}, {}
        for run in movie_runs:
            f = os.path.join(d, f"{s}_{run}_errts_MNI3mm.nii.gz")
            if not os.path.exists(f):
                continue
            X = prr.load_run(f, crop(run))[:, cvox]
            X = np.nan_to_num(X).astype(np.float32)
            TS[s][run] = X
            for _, e in ev[ev.run == run].iterrows():
                v = prr.seg_mean(X, int(e.start_tr), int(e.end_tr))
                if v is not None:
                    EV[s][e.event] = (run, int(e.start_tr), v.astype(np.float32))
        g = rt[rt["sub"] == s]
        for run in g.run.unique():
            f = os.path.join(d, f"{s}_{run}_errts_MNI3mm.nii.gz")
            if not os.path.exists(f):
                continue
            X = np.nan_to_num(prr.load_run(f, crop(run))[:, cvox]).astype(np.float32)
            for evn, gg in g[g.run == run].groupby("event"):
                vs, n = [], 0
                for _, r in gg.iterrows():
                    v = prr.seg_mean(X, int(r.start_tr), int(r.end_tr))
                    if v is not None:
                        vs.append(v * (r.end_tr - r.start_tr + 1))
                        n += r.end_tr - r.start_tr + 1
                if vs:
                    REC[s][evn] = (np.nansum(vs, 0) / n).astype(np.float32)
                    RLEN[s][evn] = n
            del X
        print(f"  {s}: {len(EV[s])} movie events, {len(REC[s])} recalled", flush=True)
    net = dict(zip(labels["index"], labels["network"]))
    sizes = [len(r) for r in ref_regions]
    return TS, EV, REC, RLEN, sizes, net, movie_runs


def folds_for(movie_runs, TS, subs):
    if len(movie_runs) >= 2:
        return [(r, {q: slice(None) for q in movie_runs if q != r}, (lambda run, st, r=r: run == r))
                for r in movie_runs]
    r = movie_runs[0]
    T = min(TS[s][r].shape[0] for s in subs)
    h = T // 2
    return [("half1", {r: slice(h, T)}, (lambda run, st, h=h: st < h)),
            ("half2", {r: slice(0, h)}, (lambda run, st, h=h: st >= h))]


def build_patterns(ds, subs, ev, rt):
    TS, EV, REC, RLEN, sizes, net, movie_runs = load_dataset(ds, subs, ev, rt)
    subs = [s for s in subs if s in TS and TS[s]]
    runs_all = [r for r in movie_runs if all(r in TS[s] for s in subs)]
    edges = np.concatenate([[0], np.cumsum(sizes)])
    P = {s: {"movie": {}, "recall": {}, "rlen": RLEN[s]} for s in subs}
    P_anat = {s: {"movie": {}, "recall": {}, "rlen": RLEN[s]} for s in subs}
    fit = []
    region_net = [net.get(i + 1) for i in range(200)]

    def masks(vec):
        p = {"cortex": vec}
        for n in NETS:
            idx = np.concatenate([np.arange(edges[i], edges[i + 1]) for i in range(200) if region_net[i] == n])
            p[n] = vec[idx]
        return p

    for fname, train, is_test in folds_for(runs_all, TS, subs):
        rot = {s: [] for s in subs}
        for i in range(200):
            a, b = edges[i], edges[i + 1]
            Ds = []
            for s in subs:
                parts = []
                for run, sl in train.items():
                    X = TS[s][run][sl, a:b]
                    T = min(TS[o][run][sl].shape[0] for o in subs)
                    parts.append(X[:T])
                Ds.append(np.vstack(parts))
            Rs = hyperalign(Ds)
            for s, R in zip(subs, Rs):
                rot[s].append(R)
            if i % 20 == 0:
                fit.append(dict(fold=fname, region=i + 1, n_vox=b - a, loo_r_anat=round(loo_corr(Ds), 4),
                                loo_r_aligned=round(loo_corr([D @ R for D, R in zip(Ds, Rs)]), 4)))
        print(f"  fold {fname}: 200 regions aligned", flush=True)

        def rotate(s, v):
            return np.concatenate([v[edges[i]:edges[i + 1]] @ rot[s][i] for i in range(200)])

        for s in subs:
            for e, (run, st, v) in EV[s].items():
                if not is_test(run, st):
                    continue
                P[s]["movie"][e] = masks(rotate(s, v))
                P_anat[s]["movie"][e] = masks(v)
                if e in REC[s]:
                    P[s]["recall"][e] = masks(rotate(s, REC[s][e]))
                    P_anat[s]["recall"][e] = masks(REC[s][e])
    for s in subs:
        for Q in (P, P_anat):
            Q[s]["recall"] = {e: x for e, x in Q[s]["recall"].items() if e in Q[s]["movie"]}
    return P, P_anat, pd.DataFrame(fit)


def run_dataset(ds, subjects, nboot):
    os.makedirs(OUT, exist_ok=True)
    tag = "_test" if subjects else ""
    pk = os.path.join(OUT, f"patterns_ha_{ds}{tag}.pkl")
    ev = pd.read_csv(os.path.join(prr.OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    subs = subjects or sorted(os.path.basename(x) for x in glob.glob(os.path.join(prr.AFNI_OUT, ds, "sub-*"))
                              if os.path.exists(os.path.join(x, "DONE")))
    if ds == "filmfest" and not subjects:
        subs = [s for s in subs if s in prr.FILMFEST_PARK]
    if os.path.exists(pk):
        P, P_anat, fit = pickle.load(open(pk, "rb"))
        print(f"loaded cached patterns {pk}")
    else:
        rt = prr.sherlock_timing() if ds == "sherlock" else prr.filmfest_timing(subs)
        rt = rt[rt["sub"].isin(subs) & rt.event.isin(ev.event)]
        P, P_anat, fit = build_patterns(ds, subs, ev, rt)
        pickle.dump((P, P_anat, fit), open(pk, "wb"))
    fit.to_csv(os.path.join(OUT, f"ha_fit_{ds}{tag}.tsv"), sep="\t", index=False)
    print("\nBetween-viewer time-series correlation on training data (every 20th region):")
    print(fit.groupby("fold")[["loo_r_anat", "loo_r_aligned"]].mean().round(4).to_string())
    ir.OUT = OUT
    res = {}
    for name, Q in (("ha", P), ("anat_cv", P_anat)):
        print(f"\n===== {ds}: {'hyperaligned' if name == 'ha' else 'anatomical (same events and masks)'} =====")
        D = ir.covariates(ds, ir.measures(Q))
        D.to_csv(os.path.join(OUT, f"idio_rs_{name}_{ds}{tag}.tsv"), sep="\t", index=False, float_format="%.5f")
        res[name] = ir.models(f"{name}_{ds}{tag}", D, nboot=nboot, boot_masks=("cortex",))
    return res


def mock(seed=75, n_sub=10, n_ev=40, n_reg=6, v_reg=40, T=1000, topo_only=True):
    global OUT
    rng = np.random.default_rng(seed)
    V = n_reg * v_reg
    film = rng.normal(size=(2 * T, V)).astype(np.float32)
    starts = np.sort(rng.choice(np.arange(0, 2 * T - 10, 10), n_ev, replace=False))
    rows, P, P_anat = [], {}, {}
    q = rng.normal(size=n_ev)
    rots = {}
    for s in range(n_sub):
        Rs = [np.linalg.qr(rng.normal(size=(v_reg, v_reg)))[0].astype(np.float32) for _ in range(n_reg)]
        rots[s] = Rs
    TS, SIG = {}, {}
    for s in range(n_sub):
        Rs = rots[s]
        SIG[s] = np.hstack([film[:, i * v_reg:(i + 1) * v_reg] @ Rs[i] for i in range(n_reg)])
        TS[s] = SIG[s] + 1.0 * rng.normal(size=SIG[s].shape).astype(np.float32)
    subs = list(range(n_sub))
    edges = np.arange(0, V + 1, v_reg)
    for fold, (tr_sl, te) in enumerate([(slice(T, 2 * T), lambda st: st < T), (slice(0, T), lambda st: st >= T)]):
        rot = {s: [] for s in subs}
        for i in range(n_reg):
            Ds = [TS[s][tr_sl, edges[i]:edges[i + 1]] for s in subs]
            for s, R in zip(subs, hyperalign(Ds)):
                rot[s].append(R)
        for s in subs:
            sub = f"sub-{s + 1:02d}"
            P.setdefault(sub, {"movie": {}, "recall": {}, "rlen": {}})
            P_anat.setdefault(sub, {"movie": {}, "recall": {}, "rlen": {}})
            for e, st in enumerate(starts):
                if not te(st):
                    continue
                m = TS[s][st:st + 10].mean(0)
                pers = rng.normal(size=V).astype(np.float32)
                m = m + pers
                if rng.random() < 0.3:
                    continue
                w = 0.0 if topo_only else max(0, 0.6 + 0.3 * rng.normal())
                rec = (0.5 + 0.2 * q[e]) * SIG[s][st:st + 10].mean(0) + w * pers + 2 * rng.normal(size=V)
                rot_v = (lambda v: np.concatenate([v[edges[i]:edges[i + 1]] @ rot[s][i] for i in range(n_reg)]))
                P[sub]["movie"][e] = {"cortex": rot_v(m)}
                P[sub]["recall"][e] = {"cortex": rot_v(rec)}
                P_anat[sub]["movie"][e] = {"cortex": m}
                P_anat[sub]["recall"][e] = {"cortex": rec}
                for Q in (P, P_anat):
                    Q[sub]["rlen"][e] = int(rng.integers(5, 30))
                rows.append((sub, e, w + 0.8 * q[e] + rng.normal(0, .5)))
    F = pd.DataFrame(rows, columns=["sub", "event", "recall_fidelity"])
    OUT = os.path.join(os.getcwd(), "mock_out75")
    os.makedirs(OUT, exist_ok=True)
    ir.OUT = OUT
    lab = "topography_only" if topo_only else "personal_content"
    for name, Q in (("ha", P), ("anat_cv", P_anat)):
        D = ir.measures(Q).merge(F, on=["sub", "event"])
        D["duration_tr"] = 10
        D["A"] = D["event"].map(dict(enumerate(q))) + rng.normal(0, 1, len(D))
        T1 = D.groupby("sub")[["idio_rs_cortex", "idio_self_cortex"]].mean()
        print(f"\nMOCK {lab} / {name}: viewer means idio_rs {T1.idio_rs_cortex.mean():+.4f} "
              f"(t {T1.idio_rs_cortex.mean() / T1.idio_rs_cortex.std() * np.sqrt(len(T1)):.2f}), "
              f"idio_self {T1.idio_self_cortex.mean():+.4f} "
              f"(t {T1.idio_self_cortex.mean() / T1.idio_self_cortex.std() * np.sqrt(len(T1)):.2f})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("first", help="sherlock | filmfest | models | mock")
    p.add_argument("dataset", nargs="?")
    p.add_argument("--subjects", nargs="*")
    p.add_argument("--nboot", type=int, default=1000)
    a = p.parse_args()
    if a.first == "mock":
        mock(topo_only=True)
        mock(topo_only=False)
        return
    if a.first == "models":
        ir.OUT = OUT
        for name in ("ha", "anat_cv"):
            f = os.path.join(OUT, f"idio_rs_{name}_{a.dataset}.tsv")
            if os.path.exists(f):
                ir.models(f"{name}_{a.dataset}", pd.read_csv(f, sep="\t"), nboot=a.nboot, boot_masks=("cortex",))
        return
    if a.first not in ("sherlock", "filmfest"):
        sys.exit("dataset must be sherlock or filmfest")
    run_dataset(a.first, a.subjects, nboot=50 if a.subjects else a.nboot)


if __name__ == "__main__":
    sys.exit(main())
