#!/usr/bin/env python3
# Figure 3 (shared and individual bodily arousal).
# Input:
#   output/measured_arousal/ (36, 37)
# Output: output/figures/Figure9 (Fig. 3), figure9_numbers.txt
# Run:    python3 53_figure_bodily_arousal.py --in output/measured_arousal --out output/figures


import importlib
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pf = importlib.import_module("51_figures")
import matplotlib.pyplot as plt

MM = pf.MM
C_TEEN, C_EMO = "#E69F00", "#56B4E9"
ROWS = [("nndbteens", "pupil", "Pupil size\n(NNDb-Teens)", C_TEEN),
        ("emofilm", "scr_count", "Skin conductance\nresponses (Emo-FilM)", C_EMO),
        ("emofilm", "rated_intensity", "Rated intensity\n(Emo-FilM)", "#0072B2")]
MEAS = [("isc", "ISC"), ("own_var", "Idiosyncratic variance"), ("input_drive", "Input coefficient")]
LOG = []


TW = None


def get(M, ds, ar, model, meas, net="cortex"):
    if TW is not None:
        x = ar + "_others" if (model == "M3_shared" and ar != "rated_intensity") else ar
        y = meas if net == "cortex" else f"{meas}_{net}"
        t = TW[(TW.dataset == ds) & (TW.arousal == x) & (TW.model == model[:2]) & (TW.measure == y)]
        if not t.empty:
            t = t.iloc[0]
            return pd.Series(dict(beta=t.beta, se=t.se_twoway, p=t.p_twoway, n_sub=t.n_sub,
                                  q_fdr=t.q_net if np.isfinite(t.q_net) else t.p_twoway))
    r = M[ds]
    r = r[(r.arousal == ar) & (r.model == model) & (r.measure == meas) & (r.network == net)]
    return None if r.empty else r.iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(pf.DIR, "measured_arousal"))
    ap.add_argument("--out", default=pf.OUT)
    a = ap.parse_args()
    global TW
    ft = os.path.join(a.inp, "measured_robustness_twoway.tsv")
    TW = pd.read_csv(ft, sep="\t") if os.path.exists(ft) else None
    print("two-way clustered table:", "found" if TW is not None else "MISSING - falling back to by-viewer SEs")
    M = {ds: pd.read_csv(os.path.join(a.inp, f"models_measured_{ds}.tsv"), sep="\t") for ds in ["nndbteens", "emofilm"]}
    C = {}
    for ds in ["nndbteens", "emofilm"]:
        f = os.path.join(a.inp, f"cpm_physio_summary_{ds}.tsv")
        C[ds] = pd.read_csv(f, sep="\t") if os.path.exists(f) else None

    fig = plt.figure(figsize=(183 * MM, 115 * MM))

    ax = fig.add_axes([.0, .55, .30, .40]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    pf.panel_label(ax, "a", x=0, y=1.0)
    t = np.linspace(0, 1, 200)
    rng = np.random.default_rng(3)
    film = .5 * np.sin(2 * np.pi * 2.2 * t) + .3 * np.sin(2 * np.pi * 5 * t + 1)
    own = [np.convolve(rng.normal(0, 1, 260), np.ones(30) / 30, "valid")[:200] * 1.2 for _ in range(3)]
    for k in range(3):
        y = .86 - k * .1
        ax.plot(.05 + .55 * t, y + .035 * (film + own[k]), color=pf.C_GREY, lw=.6)
        ax.text(.62, y, f"viewer {k + 1}", fontsize=5, va="center", color=pf.C_GREY)
    ax.plot(.05 + .55 * t, .5 + .035 * film, color="#0072B2", lw=1.2)
    ax.text(.62, .5, "shared = mean of\nthe other viewers", fontsize=5, va="center", color="#0072B2")
    ax.plot(.05 + .55 * t, .34 + .035 * own[0], color=pf.C_FF, lw=1.0)
    ax.text(.62, .34, "individual = viewer 1\nminus what is typical\nfor that moment", fontsize=5, va="center", color=pf.C_FF)
    pf.box(ax, .48, .20, .92, .08, "shared arousal → ISC ↑", fs=5, ec="#0072B2")
    pf.box(ax, .48, .07, .92, .08, "individual arousal → ISC ↓, idiosyncratic variance ↑", fs=5, ec=pf.C_FF)

    w0, ww = .38, .155
    for j, (meas, lab) in enumerate(MEAS):
        ax = fig.add_axes([w0 + j * (ww + .075), .62, ww, .32])
        if j == 0:
            pf.panel_label(ax, "b", x=-.32)
        for i, (ds, ar, nm, col) in enumerate(ROWS):
            for k, (model, off, fill) in enumerate([("M3_shared", -.18, True), ("M2_idiosyncratic", .18, False)]):
                r = get(M, ds, ar, model, meas)
                if r is None:
                    continue
                ax.bar(i + off, r.beta, width=.34, color=col if fill else "white", edgecolor=col, lw=.8)
                ax.errorbar(i + off, r.beta, yerr=1.96 * r.se, color="black", lw=.6, capsize=1.3)
                if r.p < .05:
                    ax.text(i + off, r.beta + np.sign(r.beta) * (1.96 * r.se + .004), "*", ha="center",
                            va="bottom" if r.beta > 0 else "top", fontsize=6)
                LOG.append(f"Figure 9\tb {ds} {ar} {model} {meas} cortex\t{r.beta:.3f} se={r.se:.3f} p={r.p:.2g} n_sub={r.n_sub}")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - .1 * (hi - lo), hi + .06 * (hi - lo))
        ax.axhline(0, color="black", lw=.6)
        ax.set_xticks(range(len(ROWS)))
        ax.set_xticklabels(["Pupil", "SCR", "Rated"], fontsize=5.5)
        ax.set_title(lab, fontsize=6.5)
        if j == 0:
            ax.set_ylabel("Effect of arousal, β (95% CI)")
    fig.text(w0, .515, "filled: shared arousal (other viewers); open: individual arousal; * p < .05; "
             + ("SEs clustered by viewer and by window" if TW is not None else "SEs clustered by viewer")
             + "\nabove 0: the measure is higher when arousal is higher", fontsize=5, color="#444444")

    fig.text(.0, .47, "c", fontsize=8, fontweight="bold")
    vmax = .08
    CROWS = [("nndbteens", "pupil", "M2_idiosyncratic", "INDIVIDUAL arousal\npupil size (NNDb-Teens)", C_TEEN),
             ("emofilm", "scr_count", "M2_idiosyncratic", "INDIVIDUAL arousal\nskin conductance (Emo-FilM)", C_EMO),
             ("emofilm", "rated_intensity", "M3_shared", "SHARED arousal\nrated intensity (Emo-FilM)", "#0072B2")]
    for i, (ds, ar, model, nm, col) in enumerate(CROWS):
        vals, sig = {}, set()
        for n in pf.YEO:
            r = get(M, ds, ar, model, "isc", n)
            if r is None:
                continue
            vals[n] = r.beta
            if r.q_fdr < .05:
                sig.add(n)
            LOG.append(f"Figure 9\tc {ds} {ar} {model} isc {n}\t{r.beta:.3f} q={r.q_fdr:.2g}")
        im = pf.netbrain(vals, vmax=vmax, sig=sig, views=(("left", 180), ("left", 0)), vertical=True)
        x0 = .02 + i * .19
        pf.show_img(fig.add_axes([x0, .08, .16, .33]), im)
        fig.text(x0 + .08, .43, nm, fontsize=5.3, ha="center", fontweight="bold", color=col)
    pf.cbar(fig, [.15, .035, .3, .015], vmax, "arousal → ISC, β (strong color: FDR q < .05)")

    ax = fig.add_axes([.70, .12, .28, .3])
    pf.panel_label(ax, "d", x=-.25)
    items = [("nndbteens", "pupil", "Pupil\n(NNDb-Teens)", C_TEEN), ("emofilm", "scr_count", "SCR\n(Emo-FilM)", C_EMO)]
    for i, (ds, ph, nm, col) in enumerate(items):
        S = C[ds]
        if S is None:
            continue
        for k, (meas, off, fill) in enumerate([("r", -.18, True), ("r_idio", .18, False)]):
            r = S[(S.physio == ph) & (S.cpm == "fair3") & (S.measure == meas)]
            if r.empty:
                continue
            r = r.iloc[0]
            se = abs(r.mean_z / r.t) if r.t else np.nan
            ax.bar(i + off, r.mean_z, width=.34, color="#cfcfcf" if fill else "white", edgecolor="#8a8a8a" if fill else col, lw=.8)
            ax.errorbar(i + off, r.mean_z, yerr=1.96 * se, color="black", lw=.6, capsize=1.3)
            if r.p_perm < .05:
                ax.text(i + off, r.mean_z + 1.96 * se + .003, "*", ha="center", fontsize=6)
            LOG.append(f"Figure 9\td {ds} {ph} fair3 {meas}\tz={r.mean_z:.3f} t={r.t:.2f} p_perm={r.p_perm:.3g} n_sub={r.n_sub}")
    ax.axhline(0, color="black", lw=.6)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([x[2] for x in items], fontsize=5.5)
    ax.set_ylabel("Decoded arousal vs body, r (Fisher z)")
    ax.text(0, -.36, "gray: as measured; open: individual part (as in a and b)\n* sign-flip permutation p < .05",
            transform=ax.transAxes, fontsize=5, color="#444444")

    os.makedirs(a.out, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.out, f"Figure9.{ext}"), bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(a.out, "figure9_numbers.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    print("\n".join(LOG))
    print("saved Figure9.pdf / .png and figure9_numbers.txt in", a.out)


if __name__ == "__main__":
    main()
