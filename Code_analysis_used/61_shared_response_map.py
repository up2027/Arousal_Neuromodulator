#!/usr/bin/env python3
# Shared-response map: leave-one-out ISC in each of 200 cortical regions in the five datasets,
# circular-shift max-t family-wise error (Fig. 2a).
# Input:  output/parcel_ts/ (02, 34, 43) and the loaders of 28, 36, 44, 54
# Output: output/shared_map/shared_isc_regions.tsv, shared_isc_summary.tsv; output/figures/Figure_shared_response.png/.pdf
# Run:    python3 61_shared_response_map.py [--test | --plot-only]


import importlib
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PARCEL = "output/parcel_ts"
OUT = "output/shared_map"
FIG = "output/figures"
DATASETS = [("sherlock", "Sherlock (n = 16)"), ("filmfest", "Film Festival"), ("teens", "NNDb-Teens"),
            ("hcp7t", "Human Connectome Project 7 T"), ("emofilm", "Emo-FilM")]
NAMES = dict(DATASETS)
EPS = 1e-8


def cortex_idx():
    lab = pd.read_csv(os.path.join(PARCEL, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    c = np.where(lab["network"].values != "Subcortex")[0]
    return c, lab["network"].values[c]


def load(ds):
    cx, _ = cortex_idx()
    runs = []
    if ds in ("sherlock", "filmfest"):
        pg = importlib.import_module("28_window_measures")
        ev = pd.read_csv(os.path.join(pg.OUT_DIR, f"events_{ds}.tsv"), sep="\t")
        rl = list(dict.fromkeys(ev.run))
        subs = sorted(d for d in os.listdir(os.path.join(pg.PARCEL_DIR, ds)) if d.startswith("sub-"))
        if ds == "filmfest":
            subs = [s for s in subs if s in pg.FILMFEST_15]
        data = {s: pg.load_runs(ds, s, rl) for s in subs}
        for r in rl:
            runs.append({s: data[s][r][:, cx] for s in subs if r in data[s]})
    elif ds == "hcp7t":
        hcp = importlib.import_module("44_hcp7t_tests")
        for D in hcp.load(None).values():
            runs.append({s: v[0][:, cx] for s, v in D.items()})
    else:
        mat = importlib.import_module("36_bodily_arousal_tests")
        sc = importlib.import_module("54_systemic_control")
        sc.set_qc(mat, ds)
        data, _ = (mat.load_teens if ds == "teens" else mat.load_emo)(None)
        for D in data.values():
            runs.append({s: v[0][:, cx] for s, v in D.items()})
    return [r for r in runs if len(r) >= 5]


def prep(run):
    subs = sorted(run)
    T = min(len(run[s]) for s in subs)
    X = np.stack([run[s][:T] for s in subs])
    ok = np.isfinite(X).all((0, 2))
    X = X[:, ok]
    X = X - X.mean(1, keepdims=True)
    X = X / (X.std(1, keepdims=True) + EPS)
    return subs, X


def loo_z(X):
    n = X.shape[0]
    G = (X.sum(0, keepdims=True) - X) / (n - 1)
    G = G - G.mean(1, keepdims=True)
    r = (X * G).sum(1) / np.sqrt((X ** 2).sum(1) * (G ** 2).sum(1) + EPS)
    return np.arctanh(np.clip(r, -.999999, .999999))


def shifted(X, rng):
    n, T = X.shape[:2]
    lo = max(1, int(.1 * T))
    k = rng.integers(lo, T - lo + 1, n)
    return np.stack([np.roll(X[i], k[i], axis=0) for i in range(n)])


def viewer_maps(P, rng=None):
    acc, w = {}, {}
    for subs, X in P:
        Z = loo_z(X if rng is None else shifted(X, rng))
        for i, s in enumerate(subs):
            acc[s] = acc.get(s, 0) + Z[i] * X.shape[1]
            w[s] = w.get(s, 0) + X.shape[1]
    return np.stack([acc[s] / w[s] for s in sorted(acc)])


def tstat(V):
    return V.mean(0) / (V.std(0, ddof=1) / np.sqrt(len(V)) + EPS)


def analyse(ds, nperm, seed=67):
    print(f"\n{ds}: loading ...", flush=True)
    P = [prep(r) for r in load(ds)]
    P = [p for p in P if p[1].shape[1] >= 20]
    V = viewer_maps(P)
    t = tstat(V)
    rng = np.random.default_rng(seed)
    mx = np.empty(nperm)
    for i in range(nperm):
        mx[i] = tstat(viewer_maps(P, rng)).max()
        if (i + 1) % 100 == 0:
            print(f"  permutation {i + 1}/{nperm}", flush=True)
    p = (1 + (mx[None, :] >= t[:, None]).sum(1)) / (1 + nperm)
    cx, net = cortex_idx()
    R = pd.DataFrame(dict(dataset=ds, label=cx + 1, network=net, mean_isc_r=np.tanh(V.mean(0)), t=t, p_fwe=p,
                          n_viewers=len(V), n_runs=len(P), n_tr=sum(x.shape[1] for _, x in P)))
    print(f"  {len(V)} viewers, {len(P)} runs, {R.n_tr.iloc[0]} TRs; ISC r median {R.mean_isc_r.median():.3f} "
          f"(max {R.mean_isc_r.max():.3f}); FWE p < .05 in {(R.p_fwe < .05).sum()} of {len(R)} regions; "
          f"null max t 95th pct {np.percentile(mx, 95):.2f}", flush=True)
    print(R.groupby("network").agg(mean_isc_r=("mean_isc_r", "mean"),
                                   n_sig=("p_fwe", lambda x: int((x < .05).sum())), n=("p_fwe", "size"))
          .round(3).to_string(), flush=True)
    return R


def surface_images(vals, sig, vmax, cmap):
    import nibabel as nib
    import matplotlib.pyplot as plt
    from nilearn import datasets, surface
    pbi = importlib.import_module("26_brain_surfaces")
    pf = importlib.import_module("51_figures")
    if not hasattr(surface_images, "FS"):
        img = nib.load(os.path.join(PARCEL, "atlas", "Schaefer200_7net_TianS1_216_MNI2mm.nii.gz"))
        atl = np.asarray(img.dataobj).astype(int)
        fs = datasets.fetch_surf_fsaverage("fsaverage5")
        surface_images.FS = {}
        for hemi in ["left", "right"]:
            pial = np.asarray(surface.load_surf_mesh(fs[f"pial_{hemi}"])[0])
            infl = surface.load_surf_mesh(fs[f"infl_{hemi}"])
            sulc = np.asarray(surface.load_surf_data(fs[f"sulc_{hemi}"]))
            surface_images.FS[hemi] = (np.asarray(infl[0]), np.asarray(infl[1]), sulc,
                                       pbi.vertex_labels(atl, img.affine, pial))
    cm = plt.get_cmap(cmap)
    ims = []
    for hemi, az in [("left", 180), ("left", 0), ("right", 180), ("right", 0)]:
        xyz, faces, sulc, vl = surface_images.FS[hemi]
        fl = vl[faces[:, 0]]
        g = np.where(sulc[faces].mean(1) > 0, .62, .84)
        rgb = np.repeat(g[:, None], 3, 1)
        for i, lab in enumerate(fl):
            v = vals.get(lab, np.nan)
            if np.isfinite(v) and lab in sig:
                rgb[i] = cm(np.clip(v / vmax, 0, 1))[:3]
        ims.append(pf._render(xyz, faces, rgb, az))
    return ims


def figure(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colorbar as mcb
    from matplotlib.colors import Normalize
    pf = importlib.import_module("51_figures")
    dss = [d for d, _ in DATASETS if d in set(R.dataset)]
    vmax = float(np.ceil(R.mean_isc_r.quantile(.99) * 10) / 10)
    fig = plt.figure(figsize=(183 * pf.MM, (28 * len(dss) + 14) * pf.MM))
    h = 1 / (len(dss) + .5)
    for k, ds in enumerate(dss):
        r = R[R.dataset == ds]
        vals = dict(zip(r.label, r.mean_isc_r))
        sig = set(r.label[r.p_fwe < .05])
        ims = surface_images(vals, sig, vmax, "YlOrRd")
        y0 = 1 - (k + 1) * h
        name = NAMES[ds].split(" (")[0]
        fig.text(.005, y0 + .82 * h, name, fontsize=6.5, fontweight="bold")
        fig.text(.005, y0 + .62 * h, f"{int(r.n_viewers.iloc[0])} viewers\n{len(sig)} of {len(r)} regions\n"
                 f"FWE p < .05", fontsize=5.3, color="#444444", va="top")
        for i, im in enumerate(ims):
            pf.show_img(fig.add_axes([.16 + i * .21, y0 + .04 * h, .2, .9 * h]), im)
            if k == 0:
                fig.text(.26 + i * .21, y0 + .97 * h, ["Left lateral", "Left medial", "Right medial", "Right lateral"][i],
                         fontsize=5.5, ha="center", color="#444444")
    cax = fig.add_axes([.35, .45 * h, .3, .12 * h])
    cb = mcb.ColorbarBase(cax, cmap=plt.get_cmap("YlOrRd"), norm=Normalize(0, vmax), orientation="horizontal")
    cb.set_ticks([0, vmax / 2, vmax]); cb.ax.tick_params(labelsize=5, length=2)
    cb.set_label("Inter-subject correlation (r), regions with FWE p < .05; gray: not significant",
                 fontsize=5.5, labelpad=1)
    os.makedirs(FIG, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(FIG, f"Figure_shared_response.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("saved", os.path.join(FIG, "Figure_shared_response.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--nperm", type=int, default=1000)
    ap.add_argument("--datasets", nargs="*", default=[d for d, _ in DATASETS])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, "shared_isc_regions.tsv")
    if a.plot_only:
        figure(pd.read_csv(f, sep="\t"))
        return
    if a.test:
        analyse("sherlock", 50)
        print("TEST ONLY: nothing written")
        return
    R = pd.concat([analyse(ds, a.nperm) for ds in a.datasets], ignore_index=True)
    R.to_csv(f, sep="\t", index=False, float_format="%.5g")
    S = R.groupby(["dataset", "network"]).agg(mean_isc_r=("mean_isc_r", "mean"),
                                              n_sig=("p_fwe", lambda x: int((x < .05).sum())),
                                              n=("p_fwe", "size")).reset_index()
    S.to_csv(os.path.join(OUT, "shared_isc_summary.tsv"), sep="\t", index=False, float_format="%.4f")
    try:
        figure(R)
    except Exception as e:
        print("figure not drawn:", e, "- the tables are saved; run with --plot-only after fixing")
    print("done:", OUT)


if __name__ == "__main__":
    main()
