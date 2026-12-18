#!/usr/bin/env python3
# Region and network-pair effects of arousal (Fig. S2).
# Input:
#   output/parcel_ts/ (02)
#   output/events_, recall_<dataset>.tsv (03)
#   output/cpm_events_filmfest.tsv (14)
# Output: output/roi_effects_<dataset>.tsv, netpair_effects_<dataset>.tsv, output/figures/Figure7 (Fig. S2)
# Run:    python3 25_region_network_effects.py [--plot]



import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

PARCEL_DIR = os.environ.get("PARCEL_DIR", "output/parcel_ts")
OUT_DIR = os.environ.get("RESULTS_DIR", "output")
SHIFT_TR = 3
WIN = {"sherlock": 10, "filmfest": 6}
FILMFEST_15 = ["sub-%02d" % i for i in [1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]]
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortex"]
SHORT = {"Vis": "VIS", "SomMot": "MOT", "DorsAttn": "DAN", "SalVentAttn": "SAL", "Limbic": "LIM",
         "Cont": "CON", "Default": "DMN", "Subcortex": "SUB"}
N_MC = 20000


def fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def colcorr(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def load_runs(ds, sub, runs):
    out = {}
    tag = "_crop" if ds == "sherlock" else ""
    for run in runs:
        f = os.path.join(PARCEL_DIR, ds, sub, f"{sub}_{run}{tag}_parcels216.tsv")
        if os.path.exists(f):
            ts = pd.read_csv(f, sep="\t").values.astype(float)
            out[run] = np.nan_to_num((ts - np.nanmean(ts, 0)) / np.nanstd(ts, 0))
    return out


def labels():
    return pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")


def arousal_table(ds, ev):
    if ds == "sherlock":
        return ev[["event", "arousal_behav"]].rename(columns={"arousal_behav": "A"}), ["event"]
    cp = pd.read_csv(os.path.join(OUT_DIR, "cpm_events_filmfest.tsv"), sep="\t")
    for m in FAIR:
        cp[m] = cp.groupby("sub")[m].transform(lambda v: (v - v.mean()) / v.std())
    cp["ind"] = cp[FAIR].mean(1)
    s, n = cp.groupby("event")["ind"].transform("sum"), cp.groupby("event")["ind"].transform("count")
    cp["A"] = (s - cp["ind"]) / (n - 1)
    return cp[["sub", "event", "A"]], ["sub", "event"]


def compute(ds):
    N = WIN[ds]
    ev = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    lab = labels()
    net = lab["network"].values
    nidx = {n: np.where(net == n)[0] for n in NETS}
    subs = sorted(d for d in os.listdir(os.path.join(PARCEL_DIR, ds)) if d.startswith("sub-"))
    if ds == "filmfest":
        subs = [s for s in subs if s in FILMFEST_15]
    runs = list(dict.fromkeys(ev.run))
    data = {s: load_runs(ds, s, runs) for s in subs}
    print(f"{ds}: {len(subs)} subjects, {len(ev)} events, {len(lab)} ROIs, FC windows {N} TRs", flush=True)
    iscs, fcs, keys = [], [], []
    for _, e in ev.iterrows():
        a, b = int(e.start_tr) + SHIFT_TR, int(e.end_tr) + SHIFT_TR + 1
        have = [s for s in subs if e.run in data[s]]
        if len(have) < 3:
            continue
        T = min(len(data[s][e.run]) for s in have)
        if b > T or b - a < max(5, N):
            continue
        seg = {s: data[s][e.run][a:b] for s in have}
        total = sum(seg.values())
        blocks = [(i, i + N) for i in range(0, b - a - N + 1, N)]
        for s in have:
            X = seg[s]
            iscs.append(fz(colcorr(X, (total - X) / (len(have) - 1))))
            F = np.nanmean([fz(np.corrcoef(X[i:j].T)) for i, j in blocks], 0)
            np.fill_diagonal(F, np.nan)
            fcs.append([np.nanmean(F[np.ix_(nidx[p], nidx[q])]) for ii, p in enumerate(NETS) for q in NETS[ii:]])
            keys.append((s, e.event, b - a))
    K = pd.DataFrame(keys, columns=["sub", "event", "length"])
    pairs = [f"{p}-{q}" for ii, p in enumerate(NETS) for q in NETS[ii:]]
    ISC = pd.concat([K, pd.DataFrame(np.array(iscs), columns=[f"r{i}" for i in range(len(lab))])], axis=1)
    FC = pd.concat([K, pd.DataFrame(np.array(fcs), columns=pairs)], axis=1)
    A, on = arousal_table(ds, ev)
    rc = pd.read_csv(os.path.join(OUT_DIR, f"recall_{ds}.tsv"), sep="\t")[["sub", "event", "recall_fidelity"]]
    ISC = ISC.merge(A, on=on).merge(rc, on=["sub", "event"])
    FC = FC.merge(A, on=on).merge(rc, on=["sub", "event"])
    print(f"  {len(ISC)} subject x event rows with arousal and recall", flush=True)
    return ISC, FC, pairs, lab


def z(v):
    return (v - v.mean()) / v.std()


def fit(d, y, xs, term):
    import statsmodels.formula.api as smf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = smf.mixedlm(f"{y} ~ " + " + ".join(xs), d, groups=d["sub"]).fit(reml=True)
    return f.params[term], f.bse[term], f.pvalues[term]


def fdr(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pp = p[ok]
    o = np.argsort(pp)
    r = pp[o] * len(pp) / np.arange(1, len(pp) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty_like(pp)
    out[o] = np.minimum(r, 1)
    q[ok] = out
    return q


def mediation(D, cols, names):
    rng = np.random.default_rng(1)
    rows = []
    for c, nm in zip(cols, names):
        d = D[["sub", "A", "length", "recall_fidelity", c]].dropna().copy()
        d = d.rename(columns={c: "M", "recall_fidelity": "R"})
        for v in ["M", "A", "length", "R"]:
            d[v] = z(d[v])
        a, sa, pa = fit(d, "M", ["A", "length"], "A")
        b, sb, pb = fit(d, "R", ["M", "A", "length"], "M")
        ab = rng.normal(a, sa, N_MC) * rng.normal(b, sb, N_MC)
        rows.append(dict(name=nm, a=a, a_lo=a - 1.96 * sa, a_hi=a + 1.96 * sa, p_a=pa,
                         b=b, b_lo=b - 1.96 * sb, b_hi=b + 1.96 * sb, p_b=pb,
                         ind=a * b, ind_lo=np.quantile(ab, .025), ind_hi=np.quantile(ab, .975),
                         p_ind=2 * min((ab > 0).mean(), (ab < 0).mean())))
    R = pd.DataFrame(rows)
    for k in ["a", "b", "ind"]:
        R[f"q_{k}"] = fdr(R[f"p_{k}"])
    return R


def run_models(ds):
    ISC, FC, pairs, lab = compute(ds)
    print("  ROI models (216 x 2) ...", flush=True)
    R = mediation(ISC, [f"r{i}" for i in range(len(lab))], lab["name"].tolist())
    R.insert(1, "network", lab["network"].values)
    R.to_csv(os.path.join(OUT_DIR, f"roi_effects_{ds}.tsv"), sep="\t", index=False, float_format="%.5f")
    print("  network-pair models (36 x 2) ...", flush=True)
    P = mediation(FC, pairs, pairs)
    P.to_csv(os.path.join(OUT_DIR, f"netpair_effects_{ds}.tsv"), sep="\t", index=False, float_format="%.5f")
    pd.set_option("display.width", 220)
    print(f"\n  {ds}: ROIs where arousal changes ISC (FDR q<.05): {(R.q_a < .05).sum()} "
          f"(up {((R.q_a < .05) & (R.a > 0)).sum()}, down {((R.q_a < .05) & (R.a < 0)).sum()}); "
          f"ROI indirect effects q<.05: {(R.q_ind < .05).sum()}")
    print("  per network, ROIs with arousal -> ISC up (q<.05) / total:")
    print("   " + "; ".join(f"{SHORT[n]} {((R.network == n) & (R.q_a < .05) & (R.a > 0)).sum()}/{(R.network == n).sum()}"
                            for n in NETS))
    print("  top 12 ROIs by arousal -> ISC:")
    print(R.sort_values("a", ascending=False).head(12)[["name", "network", "a", "q_a", "b", "q_b", "ind", "q_ind"]]
          .round(4).to_string(index=False))
    print(f"\n  {ds}: network pairs (FC on {WIN[ds]}-TR windows), sorted by arousal effect:")
    print(P.sort_values("a")[["name", "a", "a_lo", "a_hi", "q_a", "b", "q_b", "ind", "ind_lo", "ind_hi", "q_ind"]]
          .round(4).to_string(index=False))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    from nilearn import datasets, surface, image
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "savefig.dpi": 600})
    MM = 1 / 25.4
    lab = labels()
    atl_img = nib.load(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_MNI2mm.nii.gz"))
    atl = np.asarray(atl_img.dataobj).astype(int)
    roi_val = lab["index"].values
    fsav = datasets.fetch_surf_fsaverage("fsaverage5")
    os.makedirs(os.path.join(OUT_DIR, "figures", "roi_maps"), exist_ok=True)

    def map_img(vals):
        out = np.zeros(atl.shape, float)
        for v, x in zip(roi_val, vals):
            out[atl == v] = x
        return nib.Nifti1Image(out.astype(np.float32), atl_img.affine)

    def v2s(img, hemi):
        try:
            return surface.vol_to_surf(img, fsav[f"pial_{hemi}"], interpolation="nearest", radius=1.5)
        except ValueError:
            return surface.vol_to_surf(img, fsav[f"pial_{hemi}"], interpolation="nearest_most_frequent", radius=1.5)

    def surf_png(tex, hemi, view, vmax):
        import io
        mesh = surface.load_surf_mesh(fsav[f"infl_{hemi}"])
        xyz, faces = np.asarray(mesh[0]), np.asarray(mesh[1])
        sulc = np.asarray(surface.load_surf_data(fsav[f"sulc_{hemi}"]))
        tex = np.nan_to_num(np.asarray(tex, float))
        fv, fs = tex[faces].mean(1), sulc[faces].mean(1)
        azim = {("left", "lateral"): 180, ("left", "medial"): 0, ("right", "lateral"): 0, ("right", "medial"): 180}[(hemi, view)]
        light = np.array([np.cos(np.radians(azim)), np.sin(np.radians(azim)), .35])
        light /= np.linalg.norm(light)
        tri = xyz[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        shade = .55 + .45 * np.clip(nrm @ light, 0, 1)
        g = np.where(fs > 0, .55, .82)
        fc = np.stack([g, g, g, np.ones_like(g)], 1)
        on = np.abs(fv) > 1e-6
        cm = plt.get_cmap("RdBu_r")
        fc[on] = cm(np.clip((fv[on] + vmax) / (2 * vmax), 0, 1))
        fc[:, :3] *= shade[:, None]
        f = plt.figure(figsize=(3, 2.2))
        ax = f.add_subplot(111, projection="3d")
        ax.add_collection3d(Poly3DCollection(tri, facecolors=fc, edgecolors="none", linewidths=0, antialiased=False))
        c, r = xyz.mean(0), (xyz.max(0) - xyz.min(0)).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.view_init(elev=0, azim=azim)
        ax.axis("off")
        buf = io.BytesIO()
        f.savefig(buf, format="png", dpi=300, facecolor="white")
        plt.close(f)
        buf.seek(0)
        im = plt.imread(buf)
        keep = (im[..., :3] < .98).any(2)
        rows, cols = np.where(keep.any(1))[0], np.where(keep.any(0))[0]
        return im[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] if len(rows) else im

    def surf_row(fig, rect_list, img, vmax, title, col):
        for k, (hemi, view) in enumerate([("left", "lateral"), ("left", "medial"), ("right", "medial"), ("right", "lateral")]):
            ax = fig.add_axes(rect_list[k])
            ax.imshow(surf_png(v2s(img, hemi), hemi, view, vmax))
            ax.axis("off")
        for k, t in enumerate(["Left lateral", "Left medial", "Right medial", "Right lateral"]):
            fig.text(rect_list[k][0] + rect_list[k][2] / 2, rect_list[k][1] - .005, t, ha="center", va="top", fontsize=5.5,
                     color="#555555")
        fig.text(rect_list[0][0] + .02, rect_list[0][1] + rect_list[0][3] + .005, title, color=col, fontweight="bold", fontsize=7)
        cax = fig.add_axes([rect_list[3][0] + rect_list[3][2] + .005, rect_list[0][1] + .03, .01, rect_list[0][3] - .06])
        cb = matplotlib.colorbar.ColorbarBase(cax, cmap=plt.get_cmap("RdBu_r"),
                                              norm=matplotlib.colors.Normalize(-vmax, vmax))
        cb.set_label("\u03b2", fontsize=6); cb.ax.tick_params(labelsize=5)

    fig = plt.figure(figsize=(183 * MM, 195 * MM))
    fig.text(.01, .975, "a", fontweight="bold", fontsize=9)
    rows = []
    for k, (ds, col, nm) in enumerate([("sherlock", "#0072B2", "Sherlock, rated arousal"),
                                       ("filmfest", "#D55E00", "Film Festival, decoded arousal")]):
        f = os.path.join(OUT_DIR, f"roi_effects_{ds}.tsv")
        if not os.path.exists(f):
            print(f"  note: {f} missing; run without --plot first")
            continue
        R = pd.read_csv(f, sep="\t")
        rows.append((ds, R))
        nib.save(map_img(R.a.values), os.path.join(OUT_DIR, "figures", "roi_maps", f"arousal_ISC_{ds}.nii.gz"))
        y = .845 - k * .17
        rects = [[.02 + i * .23, y, .21, .125] for i in range(4)]
        surf_row(fig, rects, map_img(np.where(R.q_a < .05, R.a, 0)), .3,
                 f"{nm}: arousal → ISC (β, FDR q < .05)", col)
    fig.text(.01, .625, "b", fontweight="bold", fontsize=9)
    sal = (lab["network"] == "SalVentAttn").values * 1.0
    sub = lab["name"].str.contains("AMY|HIP").values * 2.0
    ax = fig.add_axes([.03, .44, .45, .16])
    roi_img = map_img(sal + sub)
    try:
        tmpl = datasets.load_mni152_template(resolution=2)
    except TypeError:
        tmpl = datasets.load_mni152_template()
    bg = np.asarray(image.resample_to_img(tmpl, atl_img).dataobj, float)
    rv = np.asarray(roi_img.dataobj)
    inv = np.linalg.inv(atl_img.affine)
    ijk = np.rint(inv @ np.array([30, 12, -14, 1])).astype(int)[:3]
    sl = [(bg[ijk[0]].T, rv[ijk[0]].T, "x = 30"), (bg[:, ijk[1]].T, rv[:, ijk[1]].T, "y = 12"),
          (bg[:, :, ijk[2]].T, rv[:, :, ijk[2]].T, "z = -14")]
    ax.axis("off")
    ov = matplotlib.colors.ListedColormap(["#CC79A7", "#009E73"])
    for k, (b_, r_, t_) in enumerate(sl):
        a_ = fig.add_axes([.03 + k * .15, .44, .14, .16])
        brain = b_ > .2 * np.nanmax(bg)
        rr, cc = np.where(brain.any(1))[0], np.where(brain.any(0))[0]
        if len(rr):
            b_, r_, brain = [m[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1] for m in (b_, r_, brain)]
        a_.imshow(np.ma.masked_where(~brain, b_), cmap="gray", origin="lower", interpolation="nearest")
        a_.imshow(np.ma.masked_where(r_ <= 0, r_), cmap=ov, vmin=1, vmax=2, origin="lower", interpolation="nearest", alpha=.9)
        a_.set_title(t_, fontsize=5.5, color="#555555", pad=1)
        a_.axis("off")
    fig.text(.03, .415, "Regions of interest: salience / ventral attention network (pink),\namygdala and hippocampus (green)", fontsize=6, va="top")
    FULL = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention", "SalVentAttn": "Salience",
            "Limbic": "Limbic", "Cont": "Control", "Default": "Default mode", "Subcortex": "Subcortical"}
    FILM = {"sherlock": ("Sherlock", "#0072B2"), "filmfest": ("Film Festival", "#D55E00")}
    fig.text(.53, .625, "c", fontweight="bold", fontsize=9)
    ax = fig.add_axes([.66, .44, .31, .17])
    yb = np.arange(len(NETS))[::-1]
    for k, (ds, R) in enumerate(rows):
        pct = [100 * ((R.network == n) & (R.q_a < .05) & (R.a > 0)).sum() / max((R.network == n).sum(), 1) for n in NETS]
        ax.barh(yb + (.2 if k == 0 else -.2), pct, height=.38, color=FILM[ds][1], label=FILM[ds][0])
    ax.set_yticks(yb); ax.set_yticklabels([FULL[n] for n in NETS], fontsize=6)
    ax.set_xlabel("Regions where arousal raises ISC (% of network, FDR q < .05)", fontsize=6)
    ax.tick_params(axis="x", labelsize=5.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=5.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.text(.01, .355, "d", fontweight="bold", fontsize=9)
    NCOL = {"Vis": "#781286", "SomMot": "#4682B4", "DorsAttn": "#00760E", "SalVentAttn": "#C43AFA",
            "Limbic": "#B5C96A", "Cont": "#E69422", "Default": "#CD3E4E", "Subcortex": "#7F7F7F"}
    cen = {"Vis": (0, -88, 4), "SomMot": (0, -22, 62), "DorsAttn": (0, -58, 50), "SalVentAttn": (0, 6, 36),
           "Limbic": (0, 12, -26), "Cont": (0, 42, 30), "Default": (0, 52, 8), "Subcortex": (0, -8, -4)}
    import scipy.sparse as sps
    from matplotlib.collections import PolyCollection
    pm = surface.load_surf_mesh(fsav["pial_left"])
    pv, pf = np.asarray(pm[0], float), np.asarray(pm[1])
    nv = len(pv)
    I_ = np.r_[pf[:, 0], pf[:, 1], pf[:, 2], pf[:, 1], pf[:, 2], pf[:, 0]]
    J_ = np.r_[pf[:, 1], pf[:, 2], pf[:, 0], pf[:, 0], pf[:, 1], pf[:, 2]]
    Adj = sps.csr_matrix((np.ones(len(I_)), (I_, J_)), shape=(nv, nv)); Adj.data[:] = 1
    deg = np.asarray(Adj.sum(1)).ravel()
    for _ in range(12):
        pv = .5 * pv + .5 * (Adj @ pv) / deg[:, None]
    ptri = pv[pf]
    nrm = np.cross(ptri[:, 1] - ptri[:, 0], ptri[:, 2] - ptri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    lgt = np.array([-1, .3, .6]); lgt /= np.linalg.norm(lgt)
    shade = .8 + .2 * np.clip(nrm @ lgt, 0, 1)
    rim = 1 - np.abs(nrm[:, 0])
    fcol = np.clip(np.array([.88, .91, .89])[None] * shade[:, None], 0, 1)
    fcol = fcol * (1 - .3 * rim[:, None]) + .3 * rim[:, None] * np.array([.62, .68, .65])
    order = np.argsort(-ptri[:, :, 0].mean(1))
    brain_poly = (ptri[order][:, :, 1:], fcol[order])

    vmx = .12
    cmap = plt.get_cmap("RdBu_r")
    any_ind = False
    for k, ds in enumerate(["sherlock", "filmfest"]):
        f = os.path.join(OUT_DIR, f"netpair_effects_{ds}.tsv")
        if not os.path.exists(f):
            continue
        P = pd.read_csv(f, sep="\t").set_index("name")
        ax = fig.add_axes([.03 + k * .45, .05, .42, .28])
        ax.add_collection(PolyCollection(brain_poly[0], facecolors=brain_poly[1], edgecolors=brain_poly[1],
                                         linewidths=.15, zorder=1, rasterized=True))
        ax.set_xlim(-112, 76); ax.set_ylim(-52, 86)
        nsig = 0
        for key, r_ in P.iterrows():
            p_, q_ = key.split("-")
            if r_.q_a >= .05 or p_ not in cen or q_ not in cen:
                continue
            nsig += 1
            c_ = cmap(np.clip((r_.a + vmx) / (2 * vmx), 0, 1))
            w_ = .6 + 14 * min(abs(r_.a), .15)
            if r_.q_ind < .05:
                any_ind = True
            if p_ == q_:
                ax.scatter(cen[p_][1], cen[p_][2], s=290, facecolors="none", edgecolors=[c_], linewidths=.4 + 10 * min(abs(r_.a), .15), zorder=4)
            else:
                ax.plot([cen[p_][1], cen[q_][1]], [cen[p_][2], cen[q_][2]], color=c_, lw=w_, zorder=2,
                        solid_capstyle="round", ls="-" if r_.q_ind >= .05 else (0, (1, .6)))
        for n, c in cen.items():
            ax.scatter(c[1], c[2], s=110, color=NCOL[n], edgecolors="white", linewidths=.9, zorder=5)
            ax.text(c[1], c[2] - 8, SHORT[n], ha="center", va="top", fontsize=5, fontweight="bold", zorder=6,
                    color="#222222", bbox=dict(fc="white", ec="none", alpha=.6, pad=.3, boxstyle="round,pad=0.2"))
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{FILM[ds][0]}: {nsig} of 36 connections change with arousal" if nsig else
                     f"{FILM[ds][0]}: no connection changes with arousal (FDR)",
                     color=FILM[ds][1], fontsize=6.5, fontweight="bold", pad=2)
    ax.text(1.0, .02, "anterior →", transform=ax.transAxes, fontsize=5, color="#777777", ha="right")
    cax = fig.add_axes([.93, .09, .01, .2])
    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=matplotlib.colors.Normalize(-vmx, vmx))
    cb.set_label("Arousal \u2192 connectivity, \u03b2", fontsize=6); cb.ax.tick_params(labelsize=5)
    fig.text(.03, .015, "Dots: networks, placed where each network mainly lies (left hemisphere seen from the left; schematic positions; SUB lies deep, under the cortex). Lines: connectivity between two "
             "networks; rings: connectivity within a network. Only changes with FDR q < .05 are drawn; red = stronger "
             "with arousal, blue = weaker;\nthicker = larger change. " +
             ("Dotted line: the connection also carries arousal to recall. " if any_ind else
              "No connection carried arousal to recall (all indirect q > .05). ") +
             "VIS visual, MOT somatomotor, DAN dorsal attention, SAL salience, LIM limbic, CON control, DMN default mode, "
             "SUB subcortical.", fontsize=5.3, va="bottom")
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(OUT_DIR, "figures", f"Figure7.{ext}"), bbox_inches="tight")
    print("  saved figures/Figure7.pdf / .png and figures/roi_maps/")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="*", default=["sherlock", "filmfest"])
    p.add_argument("--plot", action="store_true", help="figure only, from saved tables")
    args = p.parse_args()
    if not args.plot:
        for ds in args.datasets:
            run_models(ds)
    try:
        figure()
    except Exception as e:
        print(f"  Figure 7 FAILED: {type(e).__name__}: {e}  (tables are saved)")


if __name__ == "__main__":
    sys.exit(main())
