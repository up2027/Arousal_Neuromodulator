#!/usr/bin/env python3
# Figures 2 and 4.
# Input:
#   output/gain_*.tsv, gain_roi_ac1_*.npz (28)
#   output/crossed_re.tsv (31)
#   output/idiosyncratic_crossed.tsv (32)
#   output/parcel_ts/atlas (02)
# Output: output/figures/Figure2_idiosyncratic (Fig. 2), Figure4_consequences (Fig. 4), output/idiosyncratic_regions_<dataset>.tsv
# Run:    python3 52_figures_main.py [2 4]


import importlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pf = importlib.import_module("51_figures")
import matplotlib
import matplotlib.pyplot as plt

DIR = os.environ.get("RESULTS_DIR", "output")
PARCEL_DIR = os.environ.get("PARCEL_DIR", "output/parcel_ts")
OUT = os.path.join(DIR, "figures")
MM = pf.MM
C = {"sherlock": pf.C_SH, "filmfest": pf.C_FF}
NAME = {"sherlock": "Sherlock (rated)", "filmfest": "Film Festival (decoded)"}
AROUSAL = {"sherlock": "rated", "filmfest": "decoded"}
LOG = []
MEAS = [("shared_var", "Shared\nvariance"), ("own_var", "Idiosyncratic\nvariance"), ("own_ac1", "Idiosyncratic\nautocorrelation"),
        ("self_persist", "Autoregressive\ncoefficient"), ("beta", "Coupling"), ("input_drive", "Input\ncoefficient")]


def rd(name):
    f = os.path.join(DIR, name)
    if not os.path.exists(f):
        print("  missing", f)
        return None
    return pd.read_csv(f, sep="\t")


def fdr(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def region_effects(ds):
    f = os.path.join(DIR, f"gain_roi_ac1_{ds}.npz")
    g = rd(f"gain_{ds}.tsv")
    if not os.path.exists(f) or g is None:
        return None
    z = np.load(f, allow_pickle=True)
    ac1, sub, ev, roi = z["ac1"], z["sub"], z["event"], z["roi"]
    if len(g) != len(ac1):
        print(f"  {ds}: gain table and npz differ in length ({len(g)} vs {len(ac1)}); region map skipped")
        return None
    A = g["A"].values.astype(float)
    L = g["n_tr"].values.astype(float)
    df = pd.DataFrame(ac1)
    df["sub"], df["event"] = sub, ev
    cols = list(range(ac1.shape[1]))
    df[cols] = df[cols] - df.groupby("sub")[cols].transform("mean")
    E = df.groupby("event")[cols].mean()
    ea = pd.Series(A).groupby(ev).mean().reindex(E.index).values
    el = pd.Series(L).groupby(ev).mean().reindex(E.index).values
    import statsmodels.api as sm
    zs = lambda v: (v - np.nanmean(v)) / np.nanstd(v)
    X = sm.add_constant(np.c_[zs(ea), zs(el)])
    rows = []
    for k in cols:
        y = E[k].values
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        m = sm.OLS(zs(y[ok]), X[ok]).fit()
        rows.append(dict(roi_index=int(roi[k]), beta=m.params[1], se=m.bse[1], p=m.pvalues[1], n_events=int(ok.sum())))
    R = pd.DataFrame(rows)
    R["q"] = fdr(R["p"].values)
    lab = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    R["label"] = lab["index"].values[R["roi_index"].values]
    R["network"] = lab["network"].values[R["roi_index"].values]
    R.to_csv(os.path.join(DIR, f"idiosyncratic_regions_{ds}.tsv"), sep="\t", index=False, float_format="%.5g")
    n_down, n_up = int(((R.q < .05) & (R.beta < 0)).sum()), int(((R.q < .05) & (R.beta > 0)).sum())
    LOG.append(f"Figure 2\td {ds} region own_ac1 (event-level, FDR over {len(R)} regions)\tdown {n_down}, up {n_up}, "
               f"median beta {R.beta.median():.3f}")
    print(f"  {ds}: carry-over fell in {n_down} and rose in {n_up} of {len(R)} regions (q < .05)")
    from scipy.stats import binomtest
    k = int((R.beta < 0).sum())
    R.attrs["sign"] = (k, len(R), binomtest(k, len(R), .5).pvalue)
    LOG.append(f"Figure 2\td {ds} sign test\t{k} of {len(R)} regions beta < 0, p = {R.attrs['sign'][2]:.2g}; "
               f"p < .05 uncorrected: {int(((R.p < .05) & (R.beta < 0)).sum())} down, {int(((R.p < .05) & (R.beta > 0)).sum())} up")
    return R


_FS = {}


def roi_surface_images(R, vmax=.5):
    try:
        import nibabel as nib
        from nilearn import datasets, surface
        pbi = importlib.import_module("26_brain_surfaces")
    except Exception as e:
        print("  region map skipped:", e)
        return None
    if not _FS:
        img = nib.load(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_MNI2mm.nii.gz"))
        atl = np.asarray(img.dataobj).astype(int)
        fs = datasets.fetch_surf_fsaverage("fsaverage5")
        for hemi in ["left", "right"]:
            pial = np.asarray(surface.load_surf_mesh(fs[f"pial_{hemi}"])[0])
            infl = surface.load_surf_mesh(fs[f"infl_{hemi}"])
            sulc = np.asarray(surface.load_surf_data(fs[f"sulc_{hemi}"]))
            _FS[hemi] = (np.asarray(infl[0]), np.asarray(infl[1]), sulc, pbi.vertex_labels(atl, img.affine, pial))
    val = dict(zip(R["label"], R["beta"]))
    cm = plt.get_cmap("RdBu_r")
    ims = []
    for hemi, az in [("left", 180), ("left", 0), ("right", 180), ("right", 0)]:
        xyz, faces, sulc, vl = _FS[hemi]
        fl = vl[faces[:, 0]]
        g = np.where(sulc[faces].mean(1) > 0, .62, .84)
        rgb = np.repeat(g[:, None], 3, 1)
        for i, lab in enumerate(fl):
            v = val.get(lab, np.nan)
            if np.isfinite(v):
                rgb[i] = cm(np.clip((v + vmax) / (2 * vmax), 0, 1))[:3]
        ims.append(pf._render(xyz, faces, rgb, az))
    return ims


def figure2():
    Q = rd("idiosyncratic_crossed.tsv")
    fig = plt.figure(figsize=(183 * MM, 150 * MM))
    ax = fig.add_axes([.0, .60, .30, .37]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    pf.panel_label(ax, "a", x=0, y=.98)
    t = np.linspace(0, 1, 200)
    rng = np.random.default_rng(2)
    g = .5 * np.sin(2 * np.pi * 2.3 * t) + .25 * np.sin(2 * np.pi * 6 * t + 1)
    e = np.convolve(rng.normal(0, 1, 240), np.ones(25) / 25, "valid")[:200] * 2.0
    for y, s, col, lab in [(.83, .8 * g + e, "black", "viewer's activity  x"), (.6, .8 * g, "#0072B2", "β × others' mean  g\n(shared response)"),
                           (.37, e, pf.C_FF, "residual  e (idiosyncratic)")]:
        ax.plot(.03 + .55 * t, y + .06 * s, color=col, lw=1)
        ax.text(.61, y, lab, fontsize=5.5, color=col, va="center")
    ax.text(.3, .715, "=", fontsize=8, ha="center"); ax.text(.3, .485, "+", fontsize=8, ha="center")
    ax.text(.0, .17, "x(t) = φ·x(t−1) + γ·g(t) + δ·g(t−1) + ε(t)", fontsize=5.8)
    ax.text(.0, .07, "φ: autoregressive coefficient   γ: input coefficient   δ: lagged input coefficient   ε: error", fontsize=5.3, color="#444444")
    ax.text(.0, -.02, "idiosyncratic variance = var(e); idiosyncratic autocorrelation = lag-1 autocorrelation of e", fontsize=5.3, color="#444444")
    ax = fig.add_axes([.37, .64, .61, .31])
    pf.panel_label(ax, "b", x=-.07)
    if Q is not None:
        for k, ds in enumerate(["sherlock", "filmfest"]):
            for i, (m, lab) in enumerate(MEAS):
                r = Q[(Q.dataset == ds) & (Q.arousal == AROUSAL[ds]) & (Q.part == "1 arousal -> M") & (Q.measure == m)
                      & (Q.network == "cortex")]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = i + (-.19 if k == 0 else .19)
                ax.bar(x, r.beta, width=.36, color=C[ds] if r.p < .05 else "white", edgecolor=C[ds], lw=.8)
                ax.errorbar(x, r.beta, yerr=1.96 * r.se, color="black", lw=.6, capsize=1.3)
                LOG.append(f"Figure 2\tb {ds} arousal -> {m} cortex (subj+event)\t{r.beta:.3f} se={r.se:.3f} p={r.p:.2g}")
        ax.axhline(0, color="black", lw=.6)
        ax.axvspan(.5, 3.5, color="#f2f2f2", zorder=-1)
        ax.text(2, ax.get_ylim()[1] * .92, "idiosyncratic activity", ha="center", fontsize=5.5, color="#444444")
        ax.set_xticks(range(len(MEAS))); ax.set_xticklabels([m[1] for m in MEAS], fontsize=5.5)
        ax.set_ylabel("Effect of arousal, β (95% CI)")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=C[d], edgecolor=C[d], label=NAME[d]) for d in ["sherlock", "filmfest"]] +
                  [Patch(facecolor="white", edgecolor="#666666", label="open: n.s.")],
                  frameon=False, fontsize=5.5, loc="lower right")
        ax.text(1, -.3, "filled: p < .05; participants and events as random effects; event length controlled",
                transform=ax.transAxes, fontsize=5, ha="right", color="#444444")
    fig.text(.0, .5, "c", fontsize=8, fontweight="bold")
    vmax = .2
    if Q is not None:
        for k, ds in enumerate(["sherlock", "filmfest"]):
            for j, (m, lab) in enumerate([("own_var", "Idiosyncratic variance"), ("self_persist", "Autoregressive coef.")]):
                rr = Q[(Q.dataset == ds) & (Q.arousal == AROUSAL[ds]) & (Q.part == "1 arousal -> M") & (Q.measure == m)
                       & (Q.network != "cortex")]
                vals = dict(zip(rr.network, rr.beta))
                sig = set(rr.network[rr.q_net < .05])
                im = pf.netbrain(vals, vmax=vmax, sig=sig, views=(("left", 180), ("left", 0)), vertical=True)
                x0 = .01 + (k * 2 + j) * .115
                pf.show_img(fig.add_axes([x0, .12, .1, .33]), im)
                fig.text(x0 + .05, .455, f"{lab}", fontsize=4.8, ha="center", color=C[ds], fontweight="bold")
            fig.text(.01 + k * .23 + .11, .485, NAME[ds], fontsize=5.8, ha="center", color=C[ds], fontweight="bold")
        pf.cbar(fig, [.08, .06, .3, .014], vmax, "arousal → measure, β (strong color: FDR q < .05)")
    fig.text(.49, .5, "d", fontsize=8, fontweight="bold")
    fig.text(.52, .5, "Idiosyncratic autocorrelation in each of 200 cortical regions", fontsize=5.8)
    vr = .4
    for k, ds in enumerate(["sherlock", "filmfest"]):
        R = region_effects(ds)
        if R is None:
            continue
        ims = roi_surface_images(R, vmax=vr)
        fig.text(.52, .43 - k * .19, NAME[ds], fontsize=5.8, color=C[ds], fontweight="bold")
        kk, nn, ps = R.attrs["sign"]
        fig.text(.68, .43 - k * .19, f"lower in {kk} of {nn} regions (sign test p = {ps:.0e})", fontsize=5.3, color="#444444")
        if ims is None:
            continue
        for i, im in enumerate(ims):
            pf.show_img(fig.add_axes([.52 + i * .118, .265 - k * .19, .112, .16]), im)
    pf.cbar(fig, [.6, .06, .3, .014], vr, "arousal → idiosyncratic autocorrelation, β (event level, unthresholded)")
    os.makedirs(OUT, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(OUT, f"Figure2_idiosyncratic.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  saved Figure2_idiosyncratic")


def row(D, ds, path, re="subj+event"):
    r = D[(D.dataset == ds) & (D.path == path) & (D.re == re)]
    return None if r.empty else r.iloc[0]


def indirect_rows(D, Q):
    out = {}
    for ds in ["sherlock", "filmfest"]:
        for M, tag in [("ISC_SalVentAttn", ""), ("ISC_cortex", " (windows)")]:
            if D is None:
                continue
            r = row(D, ds + tag, f"indirect via {M}")
            a_, b_ = row(D, ds, f"a: arousal -> {M}{tag}"), row(D, ds, f"b: {M}{tag} -> recall")
            if r is None or a_ is None or b_ is None:
                continue
            mc = np.random.default_rng(1).normal(a_.beta, a_.se, 20000) * np.random.default_rng(2).normal(b_.beta, b_.se, 20000)
            lo, hi = np.percentile(mc, [2.5, 97.5])
            out[(ds, M + tag)] = (r.beta, lo, hi, r.p)
        for m in ["own_ac1", "self_persist"]:
            if Q is None:
                continue
            rr = Q[(Q.dataset == ds) & (Q.arousal == AROUSAL[ds]) & (Q.part == "2 indirect a*b") & (Q.measure == m)]
            if not rr.empty:
                r = rr.iloc[0]
                out[(ds, m)] = (r.beta, r.lo, r.hi, r.p)
    for (ds, k), (b, lo, hi, p) in out.items():
        LOG.append(f"indirect\t{ds} via {k}\t{b:.4f} [{lo:.4f}, {hi:.4f}] p={p:.2g}")
    return out


def forest(ax, rows, fs=5.8):
    y = 0
    yt, yl = [], []
    for lab, ds, est in rows:
        if lab is None:
            y -= .6; continue
        b, lo, hi, p = est
        ax.plot([lo, hi], [y, y], color=C[ds], lw=1.1)
        ax.plot(b, y, "o", ms=4, mec=C[ds], mfc=C[ds] if p < .05 else "white", mew=1)
        yt.append(y); yl.append(lab); y -= 1
    ax.axvline(0, color="black", lw=.6)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=fs)
    for t, (lab, ds, _) in zip(ax.get_yticklabels(), [r_ for r_ in rows if r_[0] is not None]):
        t.set_color(C[ds])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y + .4, .6)


def path_rows(D, Q):
    out = {}
    for ds in ["sherlock", "filmfest"]:
        for M, tag in [("ISC_SalVentAttn", ""), ("ISC_cortex", " (windows)")]:
            if D is None:
                continue
            a_, b_ = row(D, ds, f"a: arousal -> {M}{tag}"), row(D, ds, f"b: {M}{tag} -> recall")
            if a_ is not None and b_ is not None:
                out[(ds, M + tag)] = ((a_.beta, a_.se), (b_.beta, b_.se))
        for m in ["own_ac1", "self_persist"]:
            if Q is None:
                continue
            q = Q[(Q.dataset == ds) & (Q.arousal == AROUSAL[ds]) & (Q.network == "cortex") & (Q.measure == m)]
            a_, b_ = q[q.part == "1 arousal -> M"], q[q.part == "2 M -> recall (b)"]
            if len(a_) and len(b_):
                out[(ds, m)] = ((a_.beta.iloc[0], a_.se.iloc[0]), (b_.beta.iloc[0], b_.se.iloc[0]))
    return out


def pooled(P, key, n=200000):
    from scipy.stats import chi2
    res = []
    for k in (0, 1):
        e = np.array([P[(ds, key)][k] for ds in ["sherlock", "filmfest"]])
        w = 1 / e[:, 1] ** 2
        m = (w * e[:, 0]).sum() / w.sum()
        res.append((m, w.sum() ** -.5, 1 - chi2.cdf((w * (e[:, 0] - m) ** 2).sum(), 1)))
    (a, sa, qa), (b, sb, qb) = res
    mc = np.random.default_rng(3).normal(a, sa, n) * np.random.default_rng(4).normal(b, sb, n)
    lo, hi = np.percentile(mc, [2.5, 97.5])
    p = 2 * min((mc <= 0).mean(), (mc >= 0).mean())
    LOG.append(f"pooled\t{key}\ta {a:.3f} (se {sa:.3f}, heterogeneity p {qa:.2f}); b {b:.3f} (se {sb:.3f}, heterogeneity p "
               f"{qb:.2f}); indirect {a * b:.4f} [{lo:.4f}, {hi:.4f}] p={p:.3g}")
    return a * b, lo, hi, p


def chain(fig, x, y, words, fs=6):
    """Draw a left-to-right chain of boxed words joined by arrows; x, y in figure coordinates."""
    r = fig.canvas.get_renderer()
    for i, w in enumerate(words):
        t = fig.text(x, y, w, fontsize=fs, ha="left", va="center",
                     bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#555555", lw=.6))
        bb = t.get_window_extent(renderer=r).transformed(fig.transFigure.inverted())
        x = bb.x1 + .012
        if i < len(words) - 1:
            fig.text(x, y, "→", fontsize=fs + 2, ha="left", va="center")
            x += .028


def figure4():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    D, Q = rd("crossed_re.tsv"), rd("idiosyncratic_crossed.tsv")
    R, P = indirect_rows(D, Q), path_rows(D, Q)
    fig = plt.figure(figsize=(183 * MM, 100 * MM))
    ax = fig.add_axes([.25, .1, .42, .72])
    pf.panel_label(ax, "a", x=-.55, y=1.2)
    chain(fig, .07, .945, ["Arousal", "ISC or idiosyncratic persistence", "Recall"])
    groups = [("Salience / ventral-attention\nnetwork, whole events", "ISC_SalVentAttn", "Two measures of ISC"),
              ("Whole cortex,\nequal-length windows", "ISC_cortex (windows)", None),
              ("Idiosyncratic\nautocorrelation", "own_ac1", "Two measures of idiosyncratic persistence"),
              ("Autoregressive\ncoefficient", "self_persist", None)]
    y, gy, heads = 0, [], []
    for g, (lab, key, head) in enumerate(groups):
        if head:
            heads.append((y + .35, head)); y -= .9
        top = y
        ys = []
        for ds in ["sherlock", "filmfest"]:
            if (ds, key) in R:
                b, lo, hi, p = R[(ds, key)]
                ax.plot([lo, hi], [y, y], color=C[ds], lw=1.1, zorder=2)
                ax.plot(b, y, "o", ms=3.8, mec=C[ds], mfc=C[ds] if p < .05 else "white", mew=1, zorder=3)
            ys.append(y); y -= 1
        if all((ds, key) in P for ds in ["sherlock", "filmfest"]):
            b, lo, hi, p = pooled(P, key)
            ax.plot([lo, hi], [y, y], color="black", lw=1.4, zorder=2)
            ax.add_patch(matplotlib.patches.Polygon([[b - .0018, y], [b, y + .32], [b + .0018, y], [b, y - .32]],
                                                    closed=True, fc="black" if p < .05 else "white", ec="black",
                                                    lw=1, zorder=3))
            ys.append(y); y -= 1
        if g == 2:
            top2 = top
        if g == 3:
            ax.axhspan(top2 + .5, y + .5, color="#f2f2f2", lw=0, zorder=0)
        gy.append((np.mean(ys), lab))
        y -= .45
    ax.axvline(0, color="black", lw=.6, zorder=1)
    ax.set_yticks([])
    for yy, lab in gy:
        ax.text(-.02, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6)
    for yy, lab in heads:
        ax.text(-.5, yy, lab, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.3,
                fontweight="bold")
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y + .45, .7)
    ax.set_xlabel("Indirect effect of arousal on recall through the measure (95% CI)", fontsize=6.3)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mec=C["sherlock"], mfc=C["sherlock"], ms=3.8, label="Sherlock"),
                       Line2D([], [], marker="o", ls="", mec=C["filmfest"], mfc=C["filmfest"], ms=3.8, label="Film Festival"),
                       Line2D([], [], marker="D", ls="", mec="black", mfc="black", ms=3.6, label="Both films (pooled)"),
                       Line2D([], [], marker="o", ls="", mec="black", mfc="white", ms=3.8, label="open: p ≥ .05")],
              frameon=False, fontsize=5.5, loc="lower right")
    ax = fig.add_axes([.8, .18, .19, .64])
    pf.panel_label(ax, "b", x=-.45, y=1.2)
    chain(fig, .755, .945, ["ISC", "Reinstatement", "Recall"])
    if D is not None:
        for k, ds in enumerate(["sherlock", "filmfest"]):
            for i, path in enumerate(["replay: ISC -> reinstatement", "replay: reinstatement -> recall"]):
                r = row(D, ds, path)
                if r is None:
                    continue
                x = i + (-.19 if k == 0 else .19)
                ax.bar(x, r.beta, width=.36, color=C[ds] if r.p < .05 else "white", edgecolor=C[ds], lw=.8)
                ax.errorbar(x, r.beta, yerr=1.96 * r.se, color="black", lw=.6, capsize=1.3)
                LOG.append(f"Figure 4\tb {ds} {path} (subj+event)\t{r.beta:.3f} se={r.se:.3f} p={r.p:.2g}")
        ax.axhline(0, color="black", lw=.6)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["ISC →\nreinstatement", "Reinstatement\n→ recall"], fontsize=5.6)
        ax.set_ylabel("β (95% CI)", fontsize=6.3)
        ax.legend(handles=[Patch(fc=C[d], ec=C[d], label=NAME[d].split(" (")[0]) for d in ["sherlock", "filmfest"]] +
                  [Patch(fc="white", ec="black", lw=.8, label="open: p ≥ .05")],
                  frameon=False, fontsize=5.3, loc="upper right")
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(OUT, f"Figure4_consequences.{ext}"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("  saved Figure4_consequences")


def figure_s8():
    from matplotlib.lines import Line2D
    R = indirect_rows(rd("crossed_re.tsv"), rd("idiosyncratic_crossed.tsv"))
    fig = plt.figure(figsize=(120 * MM, 80 * MM))
    ax = fig.add_axes([.38, .14, .58, .8])
    labs = {"ISC_SalVentAttn": "ISC, salience network, whole events", "ISC_cortex (windows)": "ISC, whole cortex, equal-length windows",
            "own_ac1": "Idiosyncratic autocorrelation", "self_persist": "Autoregressive coefficient"}
    rows = []
    for k in labs:
        for ds in ["sherlock", "filmfest"]:
            if (ds, k) in R:
                rows.append((f"{NAME[ds].split(' (')[0]}: {labs[k]}", ds, R[(ds, k)]))
        rows.append((None, None, None))
    forest(ax, rows[:-1], fs=5.6)
    ax.set_xlabel("Indirect effect of arousal on recall (95% CI)", fontsize=6)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mec="black", mfc="black", ms=4, label="p < .05"),
                       Line2D([], [], marker="o", ls="", mec="black", mfc="white", ms=4, label="p ≥ .05")],
              frameon=False, fontsize=5.5, loc="lower right")
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(OUT, f"FigureS8_mediation.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  saved FigureS8_mediation")


def main():
    want = [int(a) for a in sys.argv[1:]] or [2, 4]
    for n in want:
        print("Figure", n)
        try:
            {2: figure2, 4: figure4, 8: figure_s8}[n]()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  Figure {n} FAILED: {type(e).__name__}: {e}")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "idiosyncratic_figure_numbers.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
