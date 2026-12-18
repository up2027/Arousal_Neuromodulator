#!/usr/bin/env python3
# Random-effects meta-analysis (DerSimonian-Laird) of the associations of individual and shared arousal with
# idiosyncratic variance and ISC across the five datasets, with window- and event-level datasets also pooled
# separately, and a forest plot (Fig. S7).
# Input:  standardized coefficients and standard errors reported in the main text, Note S11, Tables S3-S5 and
#         output/meta_analysis/effect_sizes.tsv (55); Human Connectome Project individual estimates from
#         output/gaze_control/gaze_models.tsv (50). SE = |beta| / z(p) where only p was reported.
# Output: output/meta_analysis/meta_analysis.tsv, output/meta_analysis/FigS7_meta_analysis.png/.pdf
# Run:    python3 56_meta_analysis.py



import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "output/meta_analysis"


def se_p(b, p):
    return abs(b) / stats.norm.isf(p / 2)


def se_ci(lo, hi):
    return (hi - lo) / (2 * 1.959964)


E = pd.read_csv(os.path.join(OUT, "effect_sizes.tsv"), sep="\t")


def es(ds, y, spec):
    r = E[(E.dataset == ds) & (E.part == "shared") & (E.outcome == y) & (E.spec == spec)].iloc[0]
    return r.estimate, se_ci(r.ci_low, r.ci_high)


# (dataset, level, estimate, SE, participants)
IND = {
    "idiosyncratic variance": [
        ("NNDb-Teens, pupil size", "window", 0.06607, 0.01664, 37),
        ("Emo-FilM, skin conductance responses", "window", 0.09334, 0.01956, 30),
        ("Human Connectome Project, pupil size", "window", 0.10234, 0.01425, 142)],
    "ISC": [
        ("NNDb-Teens, pupil size", "window", -0.05460, 0.01369, 37),
        ("Emo-FilM, skin conductance responses", "window", -0.04065, 0.01144, 30),
        ("Human Connectome Project, pupil size", "window", -0.07834, 0.01205, 142)]}
SHARED = {
    "idiosyncratic variance": [
        ("Sherlock, rated arousal", "event", -0.161, 0.061, 16),
        ("Film Festival, decoded arousal", "event", -0.077, 0.030, 15),
        ("NNDb-Teens, pupil size", "window", *es("nndbteens", "own_var", "base"), 37),
        ("Emo-FilM, skin conductance responses", "window", *es("emofilm", "own_var", "base"), 30),
        ("Human Connectome Project, pupil size", "window", -0.044, se_p(0.044, 0.021), 152)],
    "ISC": [
        ("Sherlock, rated arousal", "event", 0.099, se_ci(0.034, 0.165), 16),
        ("Film Festival, decoded arousal", "event", 0.060, se_ci(0.023, 0.097), 15),
        ("NNDb-Teens, pupil size", "window", *es("nndbteens", "isc", "base"), 37),
        ("Emo-FilM, skin conductance responses", "window", *es("emofilm", "isc", "base"), 30),
        ("Human Connectome Project, pupil size", "window", -0.017, se_p(0.017, 0.567), 152)]}


def dl(S):
    b = np.array([s[2] for s in S]); s = np.array([s[3] for s in S]); k = len(b)
    w = 1 / s ** 2; bf = np.sum(w * b) / np.sum(w); Q = np.sum(w * (b - bf) ** 2)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    wr = 1 / (s ** 2 + tau2); br = np.sum(wr * b) / np.sum(wr); se = np.sqrt(1 / np.sum(wr))
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return dict(k=k, participants=sum(x[4] for x in S), beta=br, ci_low=br - 1.96 * se, ci_high=br + 1.96 * se,
                p=2 * stats.norm.sf(abs(br / se)), tau2=tau2, I2=I2, Q_p=stats.chi2.sf(Q, k - 1) if k > 1 else np.nan)


def main():
    rows = []

    def add(pred, version, S):
        rows.append(dict(prediction=pred, version=version, datasets="; ".join(x[0] for x in S), **dl(S)))

    for y in ["idiosyncratic variance", "ISC"]:
        add("Individual arousal -> " + y, "primary", IND[y])
        add("Shared arousal -> " + y, "primary (five datasets)", SHARED[y])
        add("Shared arousal -> " + y, "window-level datasets only", [x for x in SHARED[y] if x[1] == "window"])
        add("Shared arousal -> " + y, "event-level datasets only", [x for x in SHARED[y] if x[1] == "event"])
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "meta_analysis.tsv"), sep="\t", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(T.drop(columns="datasets").round(4).to_string(index=False))

    # forest plot: primary versions
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=False)
    panels = [("a", "Individual arousal", "idiosyncratic variance", IND), ("b", "Individual arousal", "ISC", IND),
              ("c", "Shared arousal", "idiosyncratic variance", SHARED), ("d", "Shared arousal", "ISC", SHARED)]
    for ax, (lab, src, y, D) in zip(axes.ravel(), panels):
        S = D[y]; r = dl(S); n = len(S)
        for i, s in enumerate(S):
            yy = n - i
            ax.errorbar(s[2], yy, xerr=1.96 * s[3], fmt="s" if s[1] == "window" else "o", color="#333333",
                        ms=5, capsize=2, lw=1)
        ax.errorbar(r["beta"], 0, xerr=[[r["beta"] - r["ci_low"]], [r["ci_high"] - r["beta"]]], fmt="D",
                    color="#c2185b", ms=7, capsize=3, lw=1.5)
        ax.axvline(0, color="#999999", lw=0.8, ls="--")
        ax.set_yticks(list(range(n, 0, -1)) + [0])
        ax.set_yticklabels([s[0] for s in S] + ["Pooled (I² = %.0f%%)" % (100 * r["I2"])], fontsize=8)
        ax.set_title("%s  %s and %s" % (lab, src, y), loc="left", fontsize=9)
        ax.set_xlabel("Standardized coefficient (95% CI)", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(OUT, "FigS7_meta_analysis." + ext), dpi=300)


if __name__ == "__main__":
    main()
