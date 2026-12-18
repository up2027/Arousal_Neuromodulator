#!/usr/bin/env python3
# Figure 1 and Figures S1, S4, S5 and S6 (Fig. S3 is drawn by 77).
# Input:
#   output/*.tsv (03-32)
#   output/brain_icons (26)
# Output: output/figures/Figure1 (Fig. 1), Figure5 (Fig. S1), Figure4 (Fig. S4), Figure2 (Fig. S5), Figure8 (Fig. S6), figure_numbers.txt
# Run:    python3 51_figures.py [1 2 4 5 8]


import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

warnings.filterwarnings("ignore")
DIR = os.environ.get("RESULTS_DIR", "output")
OUT = os.path.join(DIR, "figures")
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
YEO = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
NET_LABEL = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention",
             "SalVentAttn": "Salience", "Limbic": "Limbic", "Cont": "Control", "Default": "Default",
             "cortex": "Whole cortex"}
MM = 1 / 25.4
C_SH, C_FF = "#0072B2", "#D55E00"
C_GREY, C_LIGHT, C_ACC = "#7F7F7F", "#D9D9D9", "#CC79A7"
LOG = []

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "lines.linewidth": 1.0})


def rd(name):
    p = os.path.join(DIR, name)
    if not os.path.exists(p):
        print(f"  note: {name} not found, the panel that needs it is skipped")
        return None
    return pd.read_csv(p, sep="\t")


def A_(x):
    return np.asarray(x, float)


def zs(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)


def loo(df, col, by="event"):
    s = df.groupby(by)[col].transform("sum")
    n = df.groupby(by)[col].transform("count")
    return (s - df[col]) / (n - 1)


def mixed(df, y, x, covs=("duration",), group="sub"):
    import statsmodels.formula.api as smf
    d = df[[y, x, group] + [c for c in covs if c != x]].dropna().copy()
    for c in [y, x] + [c for c in covs if c != x]:
        d[c] = zs(d[c])
    rhs = " + ".join([x] + [c for c in covs if c != x])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = smf.mixedlm(f"{y} ~ {rhs}", d, groups=d[group]).fit(reml=True)
        except (np.linalg.LinAlgError, ValueError):
            f = smf.ols(f"{y} ~ {rhs} + C({group})", d).fit()
    b, se = f.params[x], f.bse[x]
    return b, b - 1.96 * se, b + 1.96 * se, f.pvalues[x]


def cpm_events(ds):
    cp = rd(f"cpm_events_{ds}.tsv")
    if cp is None:
        return None
    for m in FAIR:
        cp[m] = cp.groupby("sub")[m].transform(zs)
    cp["fair3_ind"] = cp[FAIR].mean(1)
    cp["fair3_grp"] = loo(cp, "fair3_ind")
    return cp[["sub", "event", "fair3_ind", "fair3_grp"]]


def event_table(ds, mech_tag="", integ=None):
    ev, rc = rd(f"events_{ds}.tsv"), rd(f"recall_{ds}.tsv")
    if ev is None or rc is None:
        return None
    d = rc.merge(ev[["event", "duration_tr", "arousal_behav", "arousal_llm"]], on="event")
    mech = rd(f"mechanisms_{ds}{mech_tag}.tsv")
    if mech is not None:
        d = d.merge(mech.drop(columns=["n_tr"], errors="ignore"), on=["sub", "event"], how="left")
    cp = cpm_events(ds)
    if cp is not None:
        d = d.merge(cp, on=["sub", "event"], how="left")
    d["duration"] = d["duration_tr"]
    return d


def panel_label(ax, s, x=-0.18, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def stat_text(b, lo, hi, p=None, name="β"):
    s = f"{name} = {b:.3f} [{lo:.3f}, {hi:.3f}]"
    if p is not None:
        s += f"\np = {p:.2g}" if p >= .001 else "\np < .001"
    return s


def event_scatter(ax, d, x, y, color, xlabel, ylabel, b=None):
    g = d.groupby("event")[[x, y]].mean().dropna()
    ax.scatter(g[x], g[y], s=8, color=color, alpha=.75, linewidths=0)
    if len(g) > 2:
        k = np.polyfit(g[x], g[y], 1)
        xx = np.linspace(g[x].min(), g[x].max(), 50)
        ax.plot(xx, np.polyval(k, xx), color=color, lw=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if b is not None:
        put_stat(ax, b)


def put_stat(ax, b):
    bb, lo, hi, p = b
    ps = "p < .001" if p < .001 else f"p = {p:.2g}"
    ax.text(0, 1.02, f"\u03b2 = {bb:.3f} [{lo:.3f}, {hi:.3f}], {ps}", transform=ax.transAxes, fontsize=5.5,
            va="bottom", ha="left")


def forest(ax, labels, est, lo, hi, colors, xlabel, zero=True):
    y = np.arange(len(labels))[::-1]
    for yi, e, l, h, c in zip(y, est, lo, hi, colors):
        ax.plot([l, h], [yi, yi], color=c, lw=1)
        ax.plot(e, yi, "o", color=c, ms=3)
    if zero:
        ax.axvline(0, color=C_GREY, lw=.6, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


ICON_DIR = os.path.join(OUT, "brain_icons")


def icon(ax, name, rect):
    f = os.path.join(ICON_DIR, f"{name}.png")
    if not os.path.exists(f):
        return
    ia = ax.inset_axes(rect)
    ia.imshow(plt.imread(f), interpolation="lanczos")
    ia.set_anchor("C")
    ia.axis("off")


YEO_COL = {"Vis": "#781286", "SomMot": "#4682B4", "DorsAttn": "#00760E", "SalVentAttn": "#C43AFA",
           "Limbic": "#B5C96A", "Cont": "#E69422", "Default": "#CD3E4E"}
_SURF = {}


def _surf(hemi):
    if hemi not in _SURF:
        f = os.path.join(ICON_DIR, f"surf_{hemi}.npz")
        _SURF[hemi] = dict(np.load(f, allow_pickle=True)) if os.path.exists(f) else None
    return _SURF[hemi]


def _render(xyz, faces, rgb, azim):
    import io
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    light = np.array([np.cos(np.radians(azim)), np.sin(np.radians(azim)), .35])
    light /= np.linalg.norm(light)
    tri = xyz[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    shade = .6 + .4 * np.clip(nrm @ light, 0, 1)
    f = plt.figure(figsize=(3, 2.2))
    ax = f.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(tri, facecolors=np.c_[rgb * shade[:, None], np.ones(len(tri))],
                                         edgecolors="none", linewidths=0, antialiased=False))
    c, r = xyz.mean(0), (xyz.max(0) - xyz.min(0)).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=0, azim=azim)
    ax.axis("off")
    buf = io.BytesIO()
    f.savefig(buf, format="png", dpi=300, facecolor="white")
    plt.close(f)
    buf.seek(0)
    im = plt.imread(buf)[..., :3]
    keep = (im < .985).any(2)
    rows, cols = np.where(keep.any(1))[0], np.where(keep.any(0))[0]
    return np.dstack([im, keep.astype(float)])[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def netbrain(values, vmax=.15, sig=None, views=(("left", 180), ("left", 0)), vertical=False):
    ims = []
    cm = plt.get_cmap("RdBu_r")
    for hemi, az in views:
        S = _surf(hemi)
        if S is None:
            return None
        g = np.where(S["sulc"][S["faces"]].mean(1) > 0, .62, .84)
        rgb = np.repeat(g[:, None], 3, 1)
        for n, v in values.items():
            if v is None or not np.isfinite(v):
                continue
            c = np.array(cm(np.clip((v + vmax) / (2 * vmax), 0, 1))[:3])
            m = S["fnet"] == n
            if sig is not None and n not in sig:
                rgb[m] = .45 * c + .55 * rgb[m]
            else:
                rgb[m] = c
        ims.append(_render(S["xyz"], S["faces"], rgb, az))
    if vertical:
        w = max(v.shape[1] for v in ims)
        pad = [np.hstack([v, np.zeros((v.shape[0], w - v.shape[1], 4))]) for v in ims]
        gap = np.zeros((int(.08 * pad[0].shape[0]), w, 4))
        col = [pad[0]]
        for v in pad[1:]:
            col += [gap, v]
        return np.clip(np.vstack(col), 0, 1)
    h = max(v.shape[0] for v in ims)
    pad = [np.vstack([v, np.zeros((h - v.shape[0], v.shape[1], 4))]) for v in ims]
    gap = np.zeros((h, int(.05 * pad[0].shape[1]), 4))
    row = [pad[0]]
    for v in pad[1:]:
        row += [gap, v]
    return np.clip(np.hstack(row), 0, 1)


def show_img(ax, im):
    ax.axis("off")
    if im is not None:
        ax.imshow(im, interpolation="lanczos")


def cbar(fig, rect, vmax, label):
    import matplotlib.colorbar as mcb
    from matplotlib.colors import Normalize
    cax = fig.add_axes(rect)
    cb = mcb.ColorbarBase(cax, cmap=plt.get_cmap("RdBu_r"), norm=Normalize(-vmax, vmax), orientation="horizontal")
    cb.set_ticks([-vmax, 0, vmax])
    cb.ax.tick_params(labelsize=5, length=2)
    cb.set_label(label, fontsize=5.5, labelpad=1)


def fdr_q(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    r = p[o] * len(p) / np.arange(1, len(p) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty_like(p)
    q[o] = np.minimum(r, 1)
    return q


def save(fig, n):
    os.makedirs(OUT, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(OUT, f"Figure{n}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  saved Figure{n}.pdf / .png")


def log(fig, what, val):
    LOG.append(f"Figure {fig}\t{what}\t{val}")


def box(ax, x, y, w, h, text, fc="white", ec="black", lw=.6, ls="-", fs=6.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, ls="-", color="black"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=.6,
                                 ls=ls, color=color, shrinkA=0, shrinkB=0))


def figure1():
    fig = plt.figure(figsize=(183 * MM, 72 * MM))
    ax = fig.add_axes([0.0, 0.0, 0.45, 1.0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "a", x=0.0, y=0.95)
    box(ax, .5, .92, .5, .085, "Emotional arousal", bold=True)
    box(ax, .26, .76, .44, .1, "Shared arousal\n(evoked by events all viewers see)", ec=C_SH, lw=1, fs=5.8)
    box(ax, .76, .76, .40, .1, "Individual arousal\n(specific to one viewer)", ec=C_FF, lw=1, fs=5.8)
    box(ax, .26, .56, .40, .09, "Less idiosyncratic activity", fc="#E5F1F8", ec=C_SH, lw=1, fs=5.8)
    box(ax, .76, .56, .40, .11, "More idiosyncratic activity,\nless similar to other viewers", fc="#FBE9DF", ec=C_FF, lw=1, fs=5.8)
    arrow(ax, .42, .875, .30, .812); arrow(ax, .58, .875, .72, .812)
    arrow(ax, .26, .708, .26, .607); arrow(ax, .76, .708, .76, .617)
    xs = [.15, .5, .85]
    for x, t in zip(xs, ["Responses more\nsimilar across\nviewers (ISC)", "Stronger\nreinstatement\nat recall", "Events better\nrecalled"]):
        box(ax, x, .27, .26, .16, t, fs=5.6)
    arrow(ax, .26, .514, .15, .352)
    arrow(ax, xs[0] + .13, .27, xs[1] - .13, .27); arrow(ax, xs[1] + .13, .27, xs[2] - .13, .27)
    fig.text(.465, .93, "b", fontsize=8, fontweight="bold")
    fig.text(.485, .93, "216 brain regions", fontsize=6.5, fontweight="bold")
    fig.text(.485, .875, "200 cortical regions in 7 networks + 16 subcortical regions", fontsize=5.5, color="#444444", va="top")
    f = os.path.join(ICON_DIR, "networks_4view.png")
    show_img(fig.add_axes([.47, .6, .3, .22]), plt.imread(f) if os.path.exists(f) else None)
    names = [("Vis", "Visual"), ("SomMot", "Somatomotor"), ("DorsAttn", "Dorsal attention"), ("SalVentAttn", "Salience"),
             ("Limbic", "Limbic"), ("Cont", "Control"), ("Default", "Default mode")]
    for i, (n, nm) in enumerate(names):
        x, y = .485 + [0, .085, .17][i % 3], .53 - (i // 3) * .055
        fig.patches.append(matplotlib.patches.Rectangle((x, y), .011, .03, transform=fig.transFigure, color=YEO_COL[n]))
        fig.text(x + .015, y + .004, nm, fontsize=5.3)
    fig.text(.485, .33, "Salience / ventral-attention network\n(one of the two ISC measures, Fig. 4a)", fontsize=6, fontweight="bold",
             color=YEO_COL["SalVentAttn"])
    f = os.path.join(ICON_DIR, "SalVentAttn_4view.png")
    show_img(fig.add_axes([.47, .1, .3, .19]), plt.imread(f) if os.path.exists(f) else None)
    ax = fig.add_axes([0.85, 0.17, 0.14, 0.73])
    panel_label(ax, "c", x=-0.5)
    d = event_table("sherlock")
    if d is not None and "fair3_ind" in d:
        g = d.groupby("event")[["fair3_ind", "arousal_behav", "duration_tr"]].mean().dropna()
        r = np.corrcoef(g.fair3_ind, g.arousal_behav)[0, 1]
        ax.scatter(g.arousal_behav, g.fair3_ind, s=8, color=C_SH, linewidths=0, alpha=.8)
        k = np.polyfit(g.arousal_behav, g.fair3_ind, 1)
        xx = np.linspace(g.arousal_behav.min(), g.arousal_behav.max(), 20)
        ax.plot(xx, np.polyval(k, xx), color=C_SH)
        ax.text(.03, .97, f"r = {r:.2f}\n{len(g)} events", transform=ax.transAxes, va="top", fontsize=5.5)
        ax.set_xlabel("Rated arousal (Sherlock)", fontsize=6)
        ax.set_ylabel("Brain-decoded arousal (z)", fontsize=6)
        log(1, "c r(decoded, rated) Sherlock events", f"{r:.3f}")
    else:
        ax.axis("off")
    save(fig, 1)


def figure2():
    H_TOP, H_BOT = 72., 52.
    fig = plt.figure(figsize=(183 * MM, (H_TOP + H_BOT) * MM))

    def Y(y, h=None):
        """map a y position (or height) of the original 72-mm layout into the taller figure"""
        return (H_BOT + y * H_TOP) / (H_TOP + H_BOT) if h is None else h * H_TOP / (H_TOP + H_BOT)
    ax0 = fig.add_axes([.055, Y(.3), .2, Y(0, .58)]); ax1 = fig.add_axes([.34, Y(.3), .2, Y(0, .58)])
    sh, ff = event_table("sherlock"), event_table("filmfest")
    if sh is not None:
        b = mixed(sh, "recall_fidelity", "arousal_behav")
        event_scatter(ax0, sh, "arousal_behav", "recall_fidelity", C_SH, "Rated arousal", "Recall fidelity", b)
        ax0.set_title("Sherlock", color=C_SH, pad=12)
        log(2, "a Sherlock recall ~ rated arousal + length", "%.3f [%.3f, %.3f] p=%.2g" % b)
    panel_label(ax0, "a")
    if ff is not None and "fair3_grp" in ff:
        b = mixed(ff, "recall_fidelity", "fair3_grp")
        event_scatter(ax1, ff, "fair3_grp", "recall_fidelity", C_FF, "Decoded arousal (z)", "Recall fidelity", b)
        ax1.set_title("Film Festival", color=C_FF, pad=12)
        log(2, "b Film Festival recall ~ decoded arousal + length", "%.3f [%.3f, %.3f] p=%.2g" % b)
    panel_label(ax1, "b")
    # c, integration: whole-brain BT -> recall (bars), and the same per network on the brain (below each bar)
    ax = fig.add_axes([.66, Y(.47), .32, Y(0, .41)])
    conds = []
    for ds, A, col in [("sherlock", "arousal_behav", C_SH), ("filmfest", None, C_FF)]:
        base = event_table(ds)
        for tag, covs, nm in [("", (), "Whole\nevents"), ("_win", ("duration",), "Equal\nwindows")]:
            it = rd(f"integration_{ds}_thr015{tag}.tsv")
            if base is None or it is None:
                continue
            pcs = [c for c in it.columns if c.startswith("PC_") and c[3:] in YEO]
            d = base.merge(it[["sub", "event", "PC_avg"] + pcs], on=["sub", "event"])
            cov = tuple(list(covs) + ([A] if A else []))
            b = mixed(d, "recall_fidelity", "PC_avg", covs=cov)
            per = {c[3:]: mixed(d, "recall_fidelity", c, covs=cov) for c in pcs}
            q = dict(zip(per, fdr_q([v[3] for v in per.values()]))) if per else {}
            conds.append((nm, ds, b, per, q, col, tag == ""))
            log(2, f"c BT -> recall {ds} {nm.replace(chr(10), ' ')}", "%.3f [%.3f, %.3f] p=%.2g" % b)
            for n, v in per.items():
                log(2, f"c PC_{n} -> recall {ds} {nm.replace(chr(10), ' ')}", "%.3f [%.3f, %.3f] p=%.2g q=%.2g" % (v + (q[n],)))
    if conds:
        x = np.arange(len(conds))
        for i, (nm, ds, b, per, q, col, whole) in enumerate(conds):
            ax.bar(i, b[0], color="white" if whole else col, edgecolor=col, lw=1, width=.62)
            ax.errorbar(i, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color="black", lw=.8, capsize=2)
            ax.text(i, max(b[2], 0) + .006, ("p = %.2g" % b[3]) if b[3] >= .001 else "p < .001",
                    ha="center", va="bottom", fontsize=5)
        ax.axhline(0, color="black", lw=.6)
        ax.set_xticks(x); ax.set_xticklabels([c[0] for c in conds], fontsize=5.5)
        for ds, nm, col in [("sherlock", "Sherlock", C_SH), ("filmfest", "Film Festival", C_FF)]:
            ii = [i for i, c in enumerate(conds) if c[1] == ds]
            if ii:
                ax.text(np.mean(ii), 1.13, nm, color=col, ha="center", fontsize=6.5, transform=ax.get_xaxis_transform())
        ax.set_xlim(-.6, len(conds) - .4)
        ax.set_ylabel("Integration (BT) → recall, β")
        bb = ax.get_position()
        w = bb.width / len(conds)
        has_brain = False
        for i, (nm, ds, b, per, q, col, whole) in enumerate(conds):
            im = netbrain({n: v[0] for n, v in per.items()}, vmax=.15, sig={n for n in per if q[n] < .05}, vertical=True)
            if im is not None:
                has_brain = True
                show_img(fig.add_axes([bb.x0 + i * w + .004, Y(.1), w - .008, Y(0, .22)]), im)
        if has_brain:
            fig.text(bb.x0 - .055, Y(.21), "Per\nnetwork", fontsize=5.5, ha="center", va="center")
            cbar(fig, [bb.x0 + bb.width * .25, Y(.055), bb.width * .5, Y(0, .018)], .15, "")
            fig.text(bb.x0 + bb.width * .5, Y(0), "Network integration \u2192 recall, \u03b2 (strong color: FDR q < .05; pale: n.s.)",
                     fontsize=5.3, ha="center", va="top")
    panel_label(ax, "c", x=-0.32)
    # d, length-only null: integration of random segments of increasing length,
    #    unrelated to events, in real data and after phase randomization (keeps each region's spectrum, removes coupling)
    for k, (ds, col, nm) in enumerate([("sherlock", C_SH, "Sherlock"), ("filmfest", C_FF, "Film Festival")]):
        ax = fig.add_axes([.07 + k * .5, .08, .38, .26])
        N = rd(f"integration_length_null_{ds}.tsv")
        if N is not None:
            for kind, ls, lab in [("real", "-", "Real data"), ("phase_randomized", "--", "Phase-randomized")]:
                m = N[N.kind == kind].groupby(["sub", "L"])["BT"].mean().unstack()
                L = A_(m.columns)
                mu, se = A_(m.mean()), A_(m.std() / np.sqrt(len(m)))
                ax.fill_between(L, mu - se, mu + se, color=col, alpha=.2, lw=0)
                ax.plot(L, mu, ls, color=col, marker="o", ms=2, label=lab)
                rs = [np.corrcoef(np.log(A_(m.columns)), A_(row))[0, 1] for _, row in m.iterrows()]
                log(2, f"d {ds} {kind} BT by length (TRs " + ",".join(str(int(x)) for x in L) + ")",
                    ",".join(f"{v:.3f}" for v in mu) + f"; r(log L, BT) mean {np.mean(rs):.3f}, >0 in "
                    f"{sum(r > 0 for r in rs)}/{len(rs)}")
            ev = rd(f"events_{ds}.tsv")
            if ev is not None:
                lo_, hi_ = ev.duration_tr.quantile(.1), ev.duration_tr.quantile(.9)
                ax.axvspan(lo_, hi_, color=C_LIGHT, alpha=.5, lw=0, zorder=0, label="Event lengths (10-90%)")
            ax.set_xscale("log")
            ax.set_xticks([6, 10, 20, 45, 90]); ax.set_xticklabels(["6", "10", "20", "45", "90"])
            ax.minorticks_off()
            ax.set_xlabel("Segment length (time points)")
            ax.set_ylabel("Integration (BT)")
            ax.set_title(nm, color=col, pad=3)
            ax.legend(frameon=False, fontsize=5, loc="upper left", bbox_to_anchor=(0, 1.0), handlelength=2.2)
            ax.set_ylim(top=ax.get_ylim()[1] + .35 * (ax.get_ylim()[1] - ax.get_ylim()[0]))
        if k == 0:
            panel_label(ax, "d", x=-0.16)
    save(fig, 2)


def figure3():
    fig = plt.figure(figsize=(183 * MM, 62 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.3, 1.0], wspace=.85)
    ax = fig.add_subplot(gs[0])
    sh, ff = event_table("sherlock"), event_table("filmfest")
    nets = ["cortex"] + YEO
    y = np.arange(len(nets))[::-1]
    for d, A, col, off, nm in [(sh, "arousal_behav", C_SH, .15, "Sherlock"), (ff, "fair3_grp", C_FF, -.15, "Film Festival")]:
        if d is None or A not in d:
            continue
        for yi, n in zip(y, nets):
            c = f"ISC_{n}"
            if c not in d:
                continue
            b = mixed(d, c, A)
            ax.plot([b[1], b[2]], [yi + off] * 2, color=col, lw=1)
            ax.plot(b[0], yi + off, "o", color=col, ms=3, label=nm if n == "cortex" else None)
            log(3, f"a arousal -> {c} {nm}", "%.3f [%.3f, %.3f] p=%.2g" % b)
    ax.axvline(0, color=C_GREY, lw=.6, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([NET_LABEL[n] for n in nets])
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Arousal → ISC, β")
    y0_, y1_ = ax.get_ylim()
    for yi, n in zip(y, nets):
        yc = (yi - y0_) / (y1_ - y0_)
        icon(ax, "networks" if n == "cortex" else n, [1.03, yc - .055, .42, .11])
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=.2, columnspacing=.8)
    panel_label(ax, "a", x=-0.6)
    ax = fig.add_subplot(gs[1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    panel_label(ax, "b", x=-0.05, y=1.08)
    rb = rd("robustness_brms.tsv")
    for k, (ds, A, col, nm) in enumerate([("sherlock", "arousal_behav", C_SH, "Sherlock, rated arousal"),
                                           ("filmfest", "fair3_grp", C_FF, "Film Festival, decoded arousal")]):
        y0 = .82 - k * .55
        ax.text(0, y0 + .2, nm, color=col, fontweight="bold", fontsize=6.5)
        vals = {}
        if rb is not None:
            s = rb[(rb.variant == "main") & (rb.dataset == ds) & (rb.arousal == A) & (rb.mediator == "ISC_SalVentAttn")]
            for _, r in s.iterrows():
                vals[r.path] = (r.estimate, r.lower95, r.upper95, r.p_gt0)
        if not vals:
            d = sh if ds == "sherlock" else ff
            if d is not None and A in d:
                a = mixed(d, "ISC_SalVentAttn", A)
                b = mixed(d, "recall_fidelity", "ISC_SalVentAttn", covs=("duration", A))
                c = mixed(d, "recall_fidelity", A)
                vals = {"a": a, "b": b, "total c": c, "indirect": (a[0] * b[0], np.nan, np.nan, np.nan)}
        box(ax, .14, y0 - .03, .26, .09, "Arousal", fs=6)
        box(ax, .5, y0 + .12, .46, .09, "Salience ISC", fs=6)
        box(ax, .86, y0 - .03, .26, .09, "Recall", fs=6)
        arrow(ax, .14, y0 + .015, .27, y0 + .12); arrow(ax, .73, y0 + .12, .86, y0 + .015)
        arrow(ax, .27, y0 - .03, .73, y0 - .03)
        ax.text(.17, y0 + .085, "a", fontsize=6, ha="right", style="italic")
        ax.text(.83, y0 + .085, "b", fontsize=6, ha="left", style="italic")
        f = lambda v: f"{v[0]:.3f}" + ("" if np.isnan(v[1]) else f" [{v[1]:.3f}, {v[2]:.3f}]")
        if "a" in vals:
            ind = vals["indirect"]
            lines = [f"a = {f(vals['a'])}", f"b = {f(vals['b'])}",
                     f"indirect = {ind[0]:.4f}" + ("" if np.isnan(ind[1]) else f" [{ind[1]:.4f}, {ind[2]:.4f}]")]
            if not np.isnan(ind[1]):
                lines.append(f"P(indirect > 0) = {ind[3]:.3f}")
            for li, t in enumerate(lines):
                ax.text(0, y0 - .13 - li * .05, t, fontsize=5.5)
            for kk, v in vals.items():
                log(3, f"b {ds} salience {kk}", f(v))
    ax = fig.add_subplot(gs[2])
    tab = rd("robustness_brms.tsv")
    src = "brms"
    if tab is None:
        tab, src = rd("robustness_lme4.tsv"), "lme4"
    labels, est, lo, hi, colors = [], [], [], [], []
    VN = {"main": "main", "isc_win": "equal windows", "use": "USE recall", "s5": "5 mm smoothing", "s5_win": "5 mm, windows"}
    if tab is not None:
        for ds, A, col, short in [("sherlock", "arousal_behav", C_SH, "SH"), ("filmfest", "fair3_grp", C_FF, "FF")]:
            for M, mn in [("ISC_cortex", "cortex"), ("ISC_SalVentAttn", "salience")]:
                for v in VN:
                    if src == "brms":
                        r = tab[(tab.variant == v) & (tab.dataset == ds) & (tab.arousal == A) & (tab.mediator == M) & (tab.path == "indirect")]
                        if not len(r):
                            continue
                        e, l, h = r.estimate.iloc[0], r.lower95.iloc[0], r.upper95.iloc[0]
                    else:
                        r = tab[(tab.variant == v) & (tab.dataset == ds) & (tab.arousal == A) & (tab.mediator == M)]
                        if not len(r):
                            continue
                        s = r.indirect.iloc[0].replace("[", "").replace("]", "").replace(",", "").split()
                        e, l, h = map(float, s)
                    labels.append(f"{short} {mn}, {VN[v]}"); est.append(e); lo.append(l); hi.append(h); colors.append(col)
                    log(3, f"c indirect {ds} {M} {v} ({src})", f"{e:.4f} [{l:.4f}, {h:.4f}]")
        aud = rd("auditory_control_brms.tsv")
        if aud is not None:
            r = aud[(aud.ISC == "ISC_SalVentAttn") & (aud.control == "auditory") & (aud.path == "indirect")]
            if len(r):
                labels.append("SH salience, auditory control"); est.append(r.estimate.iloc[0])
                lo.append(r.lower95.iloc[0]); hi.append(r.upper95.iloc[0]); colors.append(C_GREY)
                log(3, "c indirect sherlock salience auditory control", f"{r.estimate.iloc[0]:.4f}")
        forest(ax, labels, est, lo, hi, colors, f"Indirect effect via ISC ({src})")
        ax.tick_params(axis="y", labelsize=5)
    panel_label(ax, "c", x=-1.25)
    save(fig, 3)


def qap(P, xcol, ycol, n_perm=5000, seed=1):
    subs = sorted(set(P.s1) | set(P.s2))
    idx = {s: k for k, s in enumerate(subs)}
    n = len(subs)
    M = np.full((n, n), np.nan)
    for _, r in P.iterrows():
        M[idx[r.s1], idx[r.s2]] = M[idx[r.s2], idx[r.s1]] = r[xcol]
    I, J = P.s1.map(idx).values, P.s2.map(idx).values
    yv = P[ycol].values
    ok = np.isfinite(yv)
    r_obs = np.corrcoef(M[I, J][ok], yv[ok])[0, 1]
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(n)
        x = M[p][:, p][I, J]
        null[k] = np.corrcoef(x[ok], yv[ok])[0, 1]
    return r_obs, (1 + np.sum(np.abs(null) >= abs(r_obs))) / (n_perm + 1), null


def figure4():
    fig = plt.figure(figsize=(183 * MM, 58 * MM))
    ax = fig.add_axes([0, 0, .33, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "a", x=0, y=.93)
    t = np.linspace(0, 6 * np.pi, 120)
    rng = np.random.default_rng(2)
    base = np.sin(t) + .5 * np.sin(2.3 * t)
    net = os.path.join(ICON_DIR, "networks.png")
    for k, (y0, nm) in enumerate([(.62, "Viewer 1"), (.22, "Viewer 2")]):
        ax.text(.02, y0 + .2, nm, fontsize=6, fontweight="bold")
        tr = base + .5 * rng.normal(size=len(t))
        ax.plot(.02 + .4 * t / t.max(), y0 + .07 + .035 * tr, color=C_ACC, lw=.8)
        ax.text(.02, y0 - .03, "arousal", fontsize=5, ha="left", va="top", color=C_ACC)
        ia = ax.inset_axes([.5, y0 - .02, .45, .2]); show_img(ia, plt.imread(net) if os.path.exists(net) else None)
        ax.text(.72, y0 - .05, "brain response", fontsize=5, ha="center", color="#444444")
    ax.annotate("", xy=(.22, .37), xytext=(.22, .6), arrowprops=dict(arrowstyle="<->", lw=.8, color=C_ACC))
    ax.annotate("", xy=(.72, .37), xytext=(.72, .58), arrowprops=dict(arrowstyle="<->", lw=.8, color="black"))
    ax.text(.25, .48, "arousal\nsynchrony", fontsize=5.3, color=C_ACC, va="center")
    ax.text(.69, .48, "brain\nsynchrony\n(pairwise ISC)", fontsize=5.3, va="center", ha="right")
    ax.text(.02, .02, "Every pair of viewers is one point:\n16 viewers = 120 pairs (Sherlock)",
            fontsize=5.3, color="#444444")
    res = {}
    for k, (ds, col, nm) in enumerate([("sherlock", C_SH, "Sherlock")]):
        ax = fig.add_axes([.45, .2, .2, .62])
        panel_label(ax, "b", x=-.3)
        P = rd(f"shared_pairs_{ds}.tsv")
        if P is None:
            continue
        r, p, null = qap(P, "arousal_sync", "isc_cortex")
        res[(ds, "cortex")] = (r, p, np.quantile(null, [.025, .975]))
        if "isc_sal" in P:
            r2, p2, null2 = qap(P, "arousal_sync", "isc_sal")
            res[(ds, "salience")] = (r2, p2, np.quantile(null2, [.025, .975]))
            log(4, f"{ds} r(arousal sync, pairwise ISC salience)", f"{r2:.3f}, QAP p={p2:.4f}, {len(P)} pairs")
        ax.scatter(P.arousal_sync, P.isc_cortex, s=3, color=col, alpha=.55, linewidths=0)
        kk = np.polyfit(P.arousal_sync, P.isc_cortex, 1)
        xx = np.linspace(P.arousal_sync.min(), P.arousal_sync.max(), 20)
        ax.plot(xx, np.polyval(kk, xx), color=col)
        ax.set_xlabel("Arousal synchrony (r)", fontsize=6)
        ax.set_ylabel("Brain synchrony, whole cortex\n(pairwise ISC, Fisher z)", fontsize=6)
        ax.set_title(f"{nm}, {len(P)} pairs", color=col, pad=11, fontsize=6.5)
        ax.text(0, 1.02, f"r = {r:.2f}, QAP p = {p:.2g}", transform=ax.transAxes, va="bottom", fontsize=5.5)
        log(4, f"{ds} r(arousal sync, pairwise ISC cortex)", f"{r:.3f}, QAP p={p:.4f}, {len(P)} pairs")
    ax = fig.add_axes([.86, .2, .12, .62])
    panel_label(ax, "c", x=-1.0)
    rows = [("cortex", "networks.png", "Whole\ncortex"), ("salience", "SalVentAttn.png", "Salience\nnetwork")]
    for k, (m, icon_f, lab) in enumerate(rows):
        y0 = 1 - k
        for j, (ds, col, nm) in enumerate([("sherlock", C_SH, "Sherlock")]):
            if (ds, m) not in res:
                continue
            r, p, nl = res[(ds, m)]
            y = y0
            ax.add_patch(matplotlib.patches.Rectangle((nl[0], y - .14), nl[1] - nl[0], .28, color=C_LIGHT, lw=0))
            ax.barh(y, r, height=.22, color=col, label=nm if k == 0 else None)
            ax.text(max(r, nl[1]) + .01, y, "p < .001" if p < .001 else f"p = {p:.2g}", va="center", fontsize=4.8)
            log(4, f"d {ds} {m} r, null 95%", f"{r:.3f}, null [{nl[0]:.3f}, {nl[1]:.3f}], p={p:.4f}")
        f_ = os.path.join(ICON_DIR, icon_f)
        ia = ax.inset_axes([-1.02, (y0 + .5) / 2 - .02, .62, .36])
        show_img(ia, plt.imread(f_) if os.path.exists(f_) else None)
        ax.text(-.71, (y0 + .5) / 2 - .05, lab, transform=ax.transAxes, ha="center", va="top", fontsize=5.3)
    ax.set_ylim(-.5, 1.5); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color="black", lw=.6)
    ax.set_xlabel("r (arousal sync, brain sync)", fontsize=6)
    ax.text(.2, 1.04, "Sherlock; grey = permutation null, 95%", transform=ax.transAxes, ha="center", fontsize=4.8, color="#444444")
    save(fig, 4)


def figure5():
    fig = plt.figure(figsize=(183 * MM, 112 * MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], height_ratios=[1, .95], wspace=.6, hspace=.75)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax = axs[0]
    bc = rd("bound_curve.tsv")
    if bc is not None:
        m = "fair3" if "fair3" in set(bc.measure) else sorted(set(bc.measure))[0]
        for ds, col, nm, tr in [("sherlock", C_SH, "Sherlock", 1.5)]:
            c = bc[(bc.dataset == ds) & (bc.measure == m)]
            if not len(c):
                continue
            t, mu, se = A_(c.lag * tr), A_(c["mean"]), A_(c.se)
            ax.fill_between(t, mu - se, mu + se, color=col, alpha=.2, lw=0)
            ax.plot(t, mu, color=col, label=nm)
        ax.axvline(0, color=C_GREY, lw=.6, ls="--")
        ax.set_xlabel("Time from event boundary (s)")
        ax.set_ylabel("Decoded arousal (z)")
        ax.legend(frameon=False, loc="upper left")
    panel_label(ax, "a")
    ax = axs[1]
    H = rd("h4_check_models.tsv")
    if H is not None:
        meas = [("sim_lag1", "All activity"), ("sim_lag1_shared", "Shared part"),
                ("sim_lag1_idio", "Idiosyncratic part"), ("persist", "Window to window")]
        for k, (ds, col, nm) in enumerate([("sherlock", C_SH, "Sherlock"), ("filmfest", C_FF, "Film Festival")]):
            for i, (m, lab_) in enumerate(meas):
                r_ = H[(H.dataset == ds) & (H.model == f"{m} ~ arousal + length") & (H.term == "A")]
                if not len(r_):
                    continue
                r_ = r_.iloc[0]
                x = i + (-.18 if k == 0 else .18)
                ax.bar(x, r_.beta, width=.34, color=col, label=nm if i == 0 else None)
                ax.errorbar(x, r_.beta, yerr=[[r_.beta - r_.lo], [r_.hi - r_.beta]], color="black", lw=.7, capsize=1.5)
                log(5, f"b {ds} {m} ~ arousal + length", "%.3f [%.3f, %.3f] p=%.2g" % (r_.beta, r_.lo, r_.hi, r_.p))
        ax.axhline(0, color="black", lw=.6)
        ax.set_xticks(range(len(meas)))
        ax.set_xticklabels([m[1] for m in meas], fontsize=5.5, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_ylabel("Effect of arousal on\npattern similarity over time, \u03b2")
        ax.legend(frameon=False, fontsize=5.5, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    E = rd("hmm_events_sherlock.tsv")
    if E is not None:
        E["duration"] = E["n_tr"]
        b = mixed(E, "rate", "arousal_behav")
        log(5, "text: HMM state-change rate ~ rated arousal + length (all events)", "%.3f [%.3f, %.3f] p=%.2g" % b)
    panel_label(ax, "b")
    ax = axs[2]; ax.axis("off")
    panel_label(ax, "c", x=-0.05)
    NS = rd("network_states_models.tsv")
    if NS is not None:
        rows_ = [("sherlock", "sim_lag1", "Sherlock: moment-to-moment pattern similarity"),
                 ("filmfest", "sim_lag1", "Film Festival: moment-to-moment pattern similarity")]
        rows_ = [r_ for r_ in rows_ if len(NS[(NS.dataset == r_[0]) & (NS.measure == r_[1])])]
        for k, (ds, m, title) in enumerate(rows_):
            S = NS[(NS.dataset == ds) & (NS.measure == m)].set_index("network")
            im = netbrain(S.beta.to_dict(), vmax=.15, sig=set(S.index[S.q < .05]),
                          views=(("left", 180), ("left", 0), ("right", 180), ("right", 0)))
            y = 1 - (k + 1) / len(rows_)
            ia = ax.inset_axes([0, y + .01, 1, 1 / len(rows_) - .08])
            show_img(ia, im)
            ax.text(0, y + 1 / len(rows_) - .07, title, transform=ax.transAxes, fontsize=5.5,
                    color=C_SH if ds == "sherlock" else C_FF, fontweight="bold")
            for n, r_ in S.iterrows():
                log(5, f"c {ds} {m} {n} ~ arousal + length", "%.3f [%.3f, %.3f] p=%.2g q=%.2g" % (r_.beta, r_.lo, r_.hi, r_.p, r_.q))
        bb = ax.get_position()
        cbar(fig, [bb.x0 + bb.width * .2, bb.y0 - .1, bb.width * .6, .03], .15, "Effect of arousal, β (strong color: FDR q < .05; pale: n.s.)")
    else:
        ax.text(0, .5, "Run 27_network_states.py for this panel", fontsize=6)
    ax = fig.add_subplot(gs[1, :2])
    panel_label(ax, "d", x=-0.08)
    G = rd("gain_models.tsv")
    meas = [("shared_var", "Shared\nvariance"), ("own_var", "Idiosyncratic\nvariance"), ("beta", "Coupling\n(\u03b2)"),
            ("self_persist", "Autoregressive\ncoefficient"), ("input_drive", "Input\ncoefficient"), ("own_ac1", "Idiosyncratic\nautocorrelation")]
    if G is not None:
        for k, (ds, A, col, nm) in enumerate([("sherlock", "arousal_behav", C_SH, "Sherlock (rated arousal)"),
                                              ("filmfest", "fair3_grp", C_FF, "Film Festival (decoded arousal)")]):
            for i, (m, lab_) in enumerate(meas):
                r_ = G[(G.dataset == ds) & (G.arousal == A) & (G.model == f"{m} ~ arousal + length")]
                if not len(r_):
                    continue
                r_ = r_.iloc[0]
                x = i + (-.18 if k == 0 else .18)
                ax.bar(x, r_.beta, width=.34, color=col, label=nm if i == 0 else None)
                ax.errorbar(x, r_.beta, yerr=[[r_.beta - r_.lo], [r_.hi - r_.beta]], color="black", lw=.7, capsize=1.5)
                log(5, f"d {ds} {m} ~ arousal + length", "%.3f [%.3f, %.3f] p=%.2g" % (r_.beta, r_.lo, r_.hi, r_.p))
        ax.axhline(0, color="black", lw=.6)
        ax.axvspan(-.5, 1.5, color=C_LIGHT, alpha=.35, lw=0, zorder=0)
        ax.axvspan(2.5, 5.5, color=C_LIGHT, alpha=.35, lw=0, zorder=0)
        for x0, t in [(.5, "Variance of each part"), (2, "Coupling"), (4, "Dynamics")]:
            ax.text(x0, 1.02, t, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.5,
                    color="#444444")
        ax.set_xlim(-.5, len(meas) - .5)
        ax.set_xticks(range(len(meas))); ax.set_xticklabels([m[1] for m in meas], fontsize=5.5)
        ax.set_ylabel("Effect of arousal, \u03b2")
        ax.legend(frameon=False, fontsize=5.5, loc="upper center", ncol=2, bbox_to_anchor=(.5, -.22))
        axb = fig.add_subplot(gs[1, 2]); axb.axis("off")
        rows_ = []
        for ds, A, nm in [("sherlock", "arousal_behav", "Sherlock"), ("filmfest", "fair3_grp", "Film Festival")]:
            S = G[(G.dataset == ds) & (G.arousal == A) & G.model.isin([f"self_persist_{n} ~ arousal + length" for n in YEO])]
            if len(S):
                S = S.assign(network=S.model.str.extract(r"self_persist_(\w+) ~")[0]).set_index("network")
                S["q"] = fdr_q(A_(S.p))
                rows_.append((ds, nm, S))
        for k, (ds, nm, S) in enumerate(rows_):
            im = netbrain(S.beta.to_dict(), vmax=.25, sig=set(S.index[S.q < .05]),
                          views=(("left", 180), ("left", 0), ("right", 180), ("right", 0)))
            y = 1 - (k + 1) / len(rows_)
            show_img(axb.inset_axes([0, y + .01, 1, 1 / len(rows_) - .1]), im)
            axb.text(0, y + 1 / len(rows_) - .08, f"{nm}: autoregressive coefficient", transform=axb.transAxes, fontsize=5.5,
                     color=C_SH if ds == "sherlock" else C_FF, fontweight="bold")
            for n, r_ in S.iterrows():
                log(5, f"d {ds} self_persist {n} ~ arousal + length", "%.3f [%.3f, %.3f] p=%.2g q=%.2g" % (r_.beta, r_.lo, r_.hi, r_.p, r_.q))
        if rows_:
            bb = axb.get_position()
            cbar(fig, [bb.x0 + bb.width * .2, bb.y0 - .06, bb.width * .6, .018], .25, "Effect of arousal, β (strong color: FDR q < .05)")
    save(fig, 5)


def reinst_row(M, model, term):
    r_ = M[(M.model == model) & (M.term == term)]
    return None if not len(r_) else r_.iloc[0]


def figure8():
    fig = plt.figure(figsize=(183 * MM, 100 * MM))
    ax = fig.add_axes([.0, .52, .3, .42]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "a", x=0.0, y=.98)
    rng = np.random.default_rng(8)
    base = rng.normal(0, 1, (4, 6))
    cm = plt.get_cmap("RdBu_r")
    for r, (yy, lab) in enumerate([(.72, "Watching"), (.30, "Recalling")]):
        ax.text(.0, yy + .07, lab, fontsize=6, fontweight="bold")
        for e in range(4):
            pat = base[e] + (0 if r == 0 else rng.normal(0, .9, 6))
            for j, v in enumerate(pat):
                ax.add_patch(matplotlib.patches.Rectangle((.02 + e * .245 + j * .035, yy - .06), .033, .1,
                                                          color=cm(np.clip((v + 2.5) / 5, 0, 1)), lw=0))
            ax.text(.02 + e * .245 + .105, yy - .1, f"event {e + 1}", fontsize=5, ha="center", va="top")
    ax.add_patch(FancyArrowPatch((.125, .42), (.125, .58), arrowstyle="<|-|>", mutation_scale=6, lw=1, color=C_SH))
    ax.add_patch(FancyArrowPatch((.17, .42), (.37, .58), arrowstyle="<|-|>", mutation_scale=6, lw=.6, color=C_GREY, ls="--"))
    ax.text(.14, .5, "same\nevent", fontsize=5, color=C_SH, va="center")
    ax.text(.4, .5, "other events", fontsize=5, color=C_GREY, va="center")
    ax.text(.0, .02, "Reinstatement = similarity to the same event\nminus similarity to other events", fontsize=5.5)
    ax = fig.add_axes([.38, .56, .6, .36])
    panel_label(ax, "b", x=-0.07)
    nets = ["cortex"] + YEO
    per = {}
    for k, (ds, col, nm) in enumerate([("sherlock", C_SH, "Sherlock"), ("filmfest", C_FF, "Film Festival")]):
        M = rd(f"reinstatement_models_{ds}.tsv")
        if M is None:
            continue
        rows_ = {n: reinst_row(M, f"recall_fidelity ~ ers_{n} + arousal + length + recall_len", f"ers_{n}") for n in nets}
        rows_ = {n: r_ for n, r_ in rows_.items() if r_ is not None}
        q = dict(zip([n for n in rows_ if n != "cortex"], fdr_q([rows_[n].p for n in rows_ if n != "cortex"])))
        per[ds] = (rows_, q, nm)
        for i, n in enumerate(nets):
            if n not in rows_:
                continue
            r_ = rows_[n]
            x = i + (-.18 if k == 0 else .18)
            ax.bar(x, r_.beta, width=.34, color=col if (n == "cortex" or q.get(n, 1) < .05) else "white",
                   edgecolor=col, lw=.8, label=nm if i == 0 else None)
            ax.errorbar(x, r_.beta, yerr=[[r_.beta - r_.lo], [r_.hi - r_.beta]], color="black", lw=.7, capsize=1.5)
            log(8, f"b {ds} recall ~ ers_{n} + arousal + length + recall_len",
                "%.3f [%.3f, %.3f] p=%.2g" % (r_.beta, r_.lo, r_.hi, r_.p) + ("" if n == "cortex" else " q=%.2g" % q[n]))
    ax.axhline(0, color="black", lw=.6)
    ax.set_xticks(range(len(nets))); ax.set_xticklabels([NET_LABEL[n].replace(" ", "\n") for n in nets], fontsize=5.5)
    ax.set_ylabel("Reinstatement → recall, β")
    ax.legend(frameon=False, fontsize=5.5, loc="upper left", ncol=2, bbox_to_anchor=(0, -.22))
    ax.text(1, -.32, "filled: whole cortex, or network FDR q < .05; open: n.s.", transform=ax.transAxes,
            fontsize=5, ha="right", color="#444444")
    for k, ds in enumerate([d for d in ["sherlock", "filmfest"] if d in per]):
        rows_, q, nm = per[ds]
        im = netbrain({n: rows_[n].beta for n in YEO if n in rows_}, vmax=.12, sig={n for n in q if q[n] < .05},
                      views=(("left", 180), ("left", 0)))
        x0 = .40 + k * .3
        show_img(fig.add_axes([x0, .07, .22, .2]), im)
        fig.text(x0, .29, f"{nm}: reinstatement → recall", fontsize=5.5, fontweight="bold",
                 color=C_SH if ds == "sherlock" else C_FF)
    if per:
        cbar(fig, [.55, .035, .2, .015], .12, "β (strong color: FDR q < .05)")
    ax = fig.add_axes([.0, .02, .36, .44]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "c", x=0.0, y=.98)
    for k, (ds, col, nm) in enumerate([("sherlock", C_SH, "Sherlock"), ("filmfest", C_FF, "Film Festival")]):
        M, D = rd(f"reinstatement_models_{ds}.tsv"), rd(f"reinstatement_{ds}.tsv")
        if M is None or D is None:
            continue
        yy = .74 - k * .44
        ax.text(0, yy + .17, nm, color=col, fontsize=6, fontweight="bold")
        D["duration"] = D["duration_tr"]
        a = mixed(D.dropna(subset=["ers_cortex"]), "ISC_cortex", "A")
        b = reinst_row(M, "ers_cortex ~ ISC_cortex + arousal + length + recall_len", "ISC_cortex")
        c = reinst_row(M, "recall_fidelity ~ ers_cortex + arousal + length + recall_len", "ers_cortex")
        ind = reinst_row(M, "arousal -> ISC_cortex -> ers_cortex", "ISC_cortex")
        xs = [.1, .37, .64, .9]
        for x, t in zip(xs, ["Arousal", "ISC\n(watching)", "Reinstatement\n(recall)", "Recall\nfidelity"]):
            box(ax, x, yy, .17 if x < .85 else .15, .14, t, fs=5.3, ec=col)
        for (x0, x1), est in zip([(xs[0], xs[1]), (xs[1], xs[2]), (xs[2], xs[3])], [a, b, c]):
            if est is None:
                continue
            bb, lo, hi, p = (est if isinstance(est, tuple) else (est.beta, est.lo, est.hi, est.p))
            arrow(ax, x0 + .085, yy, x1 - (.075 if x1 > .85 else .085), yy, ls="-" if p < .05 else "--",
                  color="black" if p < .05 else C_GREY)
            ax.text((x0 + x1) / 2, yy + .085, f"{bb:.2f}" + ("*" if p < .05 else ""), ha="center", fontsize=5.5)
        if ind is not None:
            ax.text(.37, yy - .13, f"indirect arousal → ISC → reinstatement = {ind.indirect:.4f}, "
                    f"P(>0) = {ind.ind_p_gt0:.2f}", fontsize=5.2, ha="center", color="#444444")
            log(8, f"c {ds} indirect arousal->ISC->ers_cortex", f"{ind.indirect:.4f} [{ind.ind_lo:.4f}, {ind.ind_hi:.4f}] P>0={ind.ind_p_gt0}")
        log(8, f"c {ds} a ISC_cortex ~ arousal + length (recalled events)", "%.3f [%.3f, %.3f] p=%.2g" % a)
    ax.text(0, -.02, "β, z-scored; * p < .05; dashed: n.s. Event length (and recall length) controlled.", fontsize=5,
            color="#444444")
    save(fig, 8)


def main():
    want = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4, 5, 8]
    funcs = {1: figure1, 3: figure3, 4: figure4, 5: figure5, 8: figure8}
    for n in want:
        print(f"Figure {n}")
        try:
            funcs[n]()
        except Exception as e:
            print(f"  Figure {n} FAILED: {type(e).__name__}: {e}")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "figure_numbers.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    print("\n".join(LOG))
    print("Figures in", OUT)


if __name__ == "__main__":
    main()
