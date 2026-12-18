#!/usr/bin/env python3
# Figure S3: arousal and ISC per network (a), mediation through salience-network ISC (b) and the indirect
# effect in each robustness variant (c).
# Input:
#   model estimates written by 09, 21 and 32 (values entered below)
#   output/figures/brain_icons/ (26)
# Output: output/figures/FigureS3.png, .pdf
# Run:    python3 77_figure_s3.py

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import norm

OUT = os.path.join("output", "figures")
ICON_DIR = os.path.join(OUT, "brain_icons")
MM = 1 / 25.4
C_SH, C_FF, C_G = "#0072B2", "#D55E00", "#808080"
COL = {"SH": C_SH, "FF": C_FF}
FILM = {"SH": "Sherlock", "FF": "Film Festival"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6,
                     "axes.spines.top": False, "axes.spines.right": False})

ORDER = ["cortex", "SomMot", "SalVentAttn", "Cont", "Default", "Limbic", "DorsAttn", "Vis"]
LAB = {"cortex": "Whole cortex", "Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention",
       "SalVentAttn": "Salience", "Limbic": "Limbic", "Cont": "Control", "Default": "Default"}

# panel a: arousal -> ISC, beta [95% CI] and p, per network
A = {"SH": {"cortex": (.099, .034, .165), "Vis": (.104, .036, .172), "SomMot": (.049, -.020, .117),
            "DorsAttn": (.179, .113, .245), "SalVentAttn": (.138, .070, .206), "Limbic": (.018, -.055, .090),
            "Cont": (.105, .036, .173), "Default": (-.053, -.121, .014)},
     "FF": {"cortex": (.060, .023, .097), "Vis": (-.059, -.096, -.021), "SomMot": (.083, .045, .121),
            "DorsAttn": (.038, .000, .076), "SalVentAttn": (.124, .087, .161), "Limbic": (-.020, -.058, .018),
            "Cont": (.083, .045, .120), "Default": (.017, -.021, .054)}}
P_A = {"SH": {"cortex": .0028, "Vis": .0026, "SomMot": .17, "DorsAttn": 1.1e-7, "SalVentAttn": 7e-5,
              "Limbic": .63, "Cont": .0027, "Default": .12},
       "FF": {"cortex": .0014, "Vis": .0021, "SomMot": 1.5e-5, "DorsAttn": .049, "SalVentAttn": 7.8e-11,
              "Limbic": .29, "Cont": 1.5e-5, "Default": .38}}

# panel b: arousal -> salience ISC (a), salience ISC -> recall fidelity (b), indirect effect and P(>0)
MED = {"SH": dict(a=(.138, .070, .206), b=(.096, .023, .164), ind=(.0132, .0020, .0254), pgt=.995),
       "FF": dict(a=(.124, .086, .161), b=(.050, .015, .087), ind=(.0062, .0013, .0111), pgt=.996)}

# panel c: indirect effect in the main analysis and four robustness variants
VS = ["Main", "Windows", "USE", "5 mm", "5 mm + win"]
IND = {("SH", "cortex"): [(.0111, .0015, .0217), (.0194, .0023, .0389), (.0084, .0001, .0181),
                          (.0107, .0012, .0214), (.0189, .0011, .0369)],
       ("SH", "salience"): [(.0132, .0020, .0254), (.0125, .0002, .0273), (.0100, .0001, .0218),
                            (.0118, .0012, .0234), (.0118, -.0003, .0254)],
       ("FF", "cortex"): [(.0055, .0017, .0097), (.0042, .0008, .0078), (.0053, .0016, .0093),
                          (.0055, .0019, .0098), (.0042, .0008, .0078)],
       ("FF", "salience"): [(.0062, .0013, .0111), (.0015, -.0033, .0067), (.0063, .0015, .0114),
                            (.0056, .0008, .0106), (.0012, -.0039, .0062)]}
POS = dict(a=[.115, .16, .17, .70], b=[.415, .10, .21, .80], c=[.72, .20, .26, .66])


def stars_p(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def p_ci(e, lo, hi):
    return 2 * norm.sf(abs(e / ((hi - lo) / 3.92)))


def lab(ax, s, x=-.08, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def icon(ax, name, y, x0=1.02, w=.42):
    f = os.path.join(ICON_DIR, f"{'networks' if name == 'cortex' else name}.png")
    if not os.path.exists(f):
        return
    yl = ax.get_ylim()
    ia = ax.inset_axes([x0, (y - yl[0]) / (yl[1] - yl[0]) - .06, w, .12])
    ia.imshow(plt.imread(f), interpolation="lanczos")
    ia.axis("off")


def panel_a(ax):
    y = np.arange(len(ORDER))[::-1]
    for f, off in (("SH", .16), ("FF", -.16)):
        for yi, n in zip(y, ORDER):
            e, lo, hi = A[f][n]
            ax.plot([lo, hi], [yi + off] * 2, color=COL[f], lw=1)
            ax.plot(e, yi + off, "o", color=COL[f], ms=3.2, mfc=COL[f] if P_A[f][n] < .05 else "white", mew=.9,
                    label=FILM[f] if n == "cortex" else None)
    ax.axvline(0, color=C_G, lw=.6, ls="--")
    ax.axhline(y[0] - .5, color="#cccccc", lw=.5)
    ax.set_yticks(y)
    ax.set_yticklabels([LAB[n] for n in ORDER])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Arousal \u2192 ISC (\u03b2)")
    ax.set_ylim(-.6, len(ORDER) - .4)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=.2, columnspacing=.8)
    for yi, n in zip(y, ORDER):
        icon(ax, n, yi)


def box(ax, x, y, w, h, t):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc="white", ec="black", lw=.7, clip_on=False))
    ax.text(x, y, t, ha="center", va="center", fontsize=5.6)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.7, color="black", mutation_scale=6))


def panel_b(ax):
    ax.axis("off")
    ax.set_xlim(-.03, 1.03)
    ax.set_ylim(0, 1)
    for k, f in enumerate(("SH", "FF")):
        y0 = .66 - k * .5
        m = MED[f]
        ax.text(0, y0 + .27, FILM[f], color=COL[f], fontweight="bold", fontsize=6.5)
        box(ax, .14, y0, .28, .12, "Arousal")
        box(ax, .5, y0 + .19, .44, .11, "Salience ISC")
        box(ax, .86, y0, .28, .15, "Recall\nfidelity")
        arrow(ax, .18, y0 + .06, .3, y0 + .14)
        arrow(ax, .7, y0 + .14, .82, y0 + .075)
        arrow(ax, .28, y0, .72, y0)
        ax.text(.2, y0 + .13, f"{m['a'][0]:.2f}{stars_p(p_ci(*m['a']))}", ha="right", fontsize=6)
        ax.text(.8, y0 + .13, f"{m['b'][0]:.2f}{stars_p(p_ci(*m['b']))}", ha="left", fontsize=6)
        ax.text(.5, y0 - .14, f"indirect {m['ind'][0]:.3f}{stars_p(2 * (1 - m['pgt']))}", ha="center", fontsize=6)


def panel_c(ax):
    x = np.arange(len(VS))
    offs = {("SH", "cortex"): -.27, ("SH", "salience"): -.09, ("FF", "cortex"): .09, ("FF", "salience"): .27}
    for k, o in offs.items():
        for xi, (e, lo, hi) in zip(x, IND[k]):
            c = COL[k[0]]
            ax.plot([xi + o] * 2, [lo, hi], color=c, lw=.9)
            ax.plot(xi + o, e, "o" if k[1] == "cortex" else "s", color=c, ms=2.8,
                    mfc=c if lo > 0 else "white", mew=.8, label=f"{FILM[k[0]]}, {k[1]}" if xi == 0 else None)
    ax.axhline(0, color=C_G, lw=.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(VS, rotation=30, ha="right")
    ax.set_ylabel("Indirect effect via ISC")
    ax.legend(frameon=False, fontsize=5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)


def main():
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(183 * MM, 80 * MM))
    axa = fig.add_axes(POS["a"])
    panel_a(axa)
    lab(axa, "a", x=-.62, y=1.06)
    axb = fig.add_axes(POS["b"])
    panel_b(axb)
    lab(axb, "b", x=-.02, y=1.0)
    axc = fig.add_axes(POS["c"])
    panel_c(axc)
    lab(axc, "c", x=-.3, y=1.06)
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"FigureS3.{ext}")
        fig.savefig(p, dpi=600)
        print("saved", p)


if __name__ == "__main__":
    main()
