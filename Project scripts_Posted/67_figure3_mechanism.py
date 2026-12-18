#!/usr/bin/env python3
# Figure 5: effect of shared arousal on the variance of the shared and the viewer-specific input: (a) pooled over the
# six datasets (random-effects meta-analysis), (b) film arousal and (c) shared bodily arousal per dataset, (d) propofol.
# Input:  model estimates written by 58, 63, 64 and 66 (values entered in the script)
# Output: output/figures/Figure3_mechanism.png, .pdf
# Run:    python3 67_figure3_mechanism.py


import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
OUT = os.path.join("output", "figures")
C_SH, C_VS, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.linewidth": 0.6, "axes.edgecolor": MUTED,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "pdf.fonttype": 42})
DATA = [
    ("Sherlock\nrated film arousal", (.049, .006, .100), (-.046, -.077, -.011), "film"),
    ("Film Festival\ndecoded film arousal", (.0005, -.061, .078), (-.030, -.046, -.012), "film"),
    ("HCP 7T\ndecoded film arousal", (-.010, -.120, .156), (-.031, -.062, .002), "film"),
    ("NNDb-Teens\nshared pupil size", (.022, -.020, .067), (-.010, -.026, .007), "body"),
    ("HCP 7T\nshared pupil size", (-.051, -.104, -.003), (-.013, -.023, -.0004), "body"),
    ("Emo-FilM\nshared skin conductance", (.044, .008, .084), (-.006, -.021, .012), "body"),
]
def pool(ests):
    y = np.array([e[0] for e in ests]); se = np.array([(e[2] - e[1]) / 3.92 for e in ests]); w = 1 / se ** 2
    fe = (w * y).sum() / w.sum(); q = (w * (y - fe) ** 2).sum(); k = len(y)
    tau2 = max(0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); ws = 1 / (se ** 2 + tau2)
    m = (ws * y).sum() / ws.sum(); s = np.sqrt(1 / ws.sum())
    i2 = max(0, (q - (k - 1)) / q) * 100 if q > 0 else 0
    print(f"pooled {m:+.4f} [{m - 1.96 * s:+.4f}, {m + 1.96 * s:+.4f}] p {2 * stats.norm.sf(abs(m / s)):.4f} I2 {i2:.0f}%")
    return (m, m - 1.96 * s, m + 1.96 * s)


POOL = ("Six datasets in b and c", pool([d[1] for d in DATA]), pool([d[2] for d in DATA]))
SED = ((.0250, .0159, .0341), (-.2925, -.5686, -.0164))
sig = lambda v: v[1] > 0 or v[2] < 0


def bars(ax, sh, vs, ylim, emph=False):
    for i, (v, c) in enumerate([(sh, C_SH), (vs, C_VS)]):
        s = sig(v)
        ax.bar(i, v[0], width=0.62, color=c if s else "white", ec=c, lw=1.0 if s else 0.9,
               alpha=1 if s else 0.75, zorder=2)
        ax.plot([i, i], [v[1], v[2]], color=INK if s else "#8a8a8a", lw=0.9 if emph else 0.8, zorder=3)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(*ylim)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Shared", "Viewer-\nspecific"], fontsize=6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", labelsize=5.8)


fig = plt.figure(figsize=(7.1, 4.9))
W, H, X0, DX = 0.17, 0.25, 0.075, 0.235
YL = (-.13, .165)
pos = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]
r, c = pos[0]
ax = fig.add_axes([X0 + c * DX, 0.585 - r * 0.47, W, H])
ax.set_facecolor("#eef4fc")
bars(ax, POOL[1], POOL[2], YL, emph=True)
ax.set_ylabel("Effect of shared arousal\n(log variance per SD)", fontsize=6.2)
ax.set_title(POOL[0], fontsize=6.6, fontweight="bold", pad=3)
ax.text(0, .135, "+.014\np = .39", ha="center", va="top", fontsize=5.6, color=MUTED)
ax.text(1, .135, "−.018\np < .001", ha="center", va="top", fontsize=5.6, color=INK, fontweight="bold")
for k, (nm, sh, vs, kind) in enumerate(DATA):
    r, c = pos[k + 1]
    ax = fig.add_axes([X0 + c * DX, 0.585 - r * 0.47, W, H])
    bars(ax, sh, vs, YL)
    ax.set_title(nm, fontsize=6.4, pad=3)
    if c == 0:
        ax.set_ylabel("Effect of shared arousal\n(log variance per SD)", fontsize=6.2)
    elif not (r == 0 and c == 1):
        ax.set_yticklabels([])
r, c = pos[7]
ax = fig.add_axes([X0 + c * DX, 0.585 - r * 0.47, W, H])
bars(ax, SED[0], SED[1], (-.65, .1))
ax.set_yticks([-.6, -.3, 0])
ax.set_ylabel("Variance, awake \u2212 deep", fontsize=6.2, labelpad=1)
ax.set_title("Awake vs deep sedation\n92% of change viewer-specific", fontsize=6.4, pad=3)
fig.text(0.012, 0.96, "a", fontsize=10, fontweight="bold")
fig.text(0.04, 0.96, "Pooled estimate", fontsize=7.5)
fig.text(X0 + DX - 0.035, 0.96, "b", fontsize=10, fontweight="bold")
fig.text(X0 + DX - 0.007, 0.96, "Film arousal, each dataset", fontsize=7.5)
fig.text(0.012, 0.455, "c", fontsize=10, fontweight="bold")
fig.text(0.04, 0.455, "Shared bodily arousal, each dataset", fontsize=7.5)
fig.text(X0 + 3 * DX - 0.035, 0.455, "d", fontsize=10, fontweight="bold")
fig.text(X0 + 3 * DX - 0.007, 0.455, "Propofol sedation", fontsize=7.5)
h = [Patch(fc=C_SH, ec=C_SH, label="Shared input"), Patch(fc=C_VS, ec=C_VS, label="Viewer-specific input"),
     Patch(fc="white", ec=MUTED, label="open: 95% CI includes 0")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "Figure3_mechanism.png"), dpi=600, facecolor="white")
fig.savefig(os.path.join(OUT, "Figure3_mechanism.pdf"), facecolor="white")
print("DONE: output/figures/Figure3_mechanism.png")
