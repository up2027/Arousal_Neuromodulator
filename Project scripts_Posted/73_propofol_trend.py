#!/usr/bin/env python3
"""
Within-participant dose-response test of the model-free measures under propofol: the ordering
awake < light < deep within participants.

Input: output/propofol/propofol_windows.tsv (60; one row per
participant x state x 20 s window; own_var = log idiosyncratic variance, isc = Fisher-z ISC, fd = mean FD).
Participants with all three levels (awake, light, deep); recovery not used. Measures: own_var, isc (cortex) and fd.
Tests, each within participant:
  1. Page's L trend test on participant means (predicted order: own_var awake < light < deep; isc awake > light > deep);
  2. sign-flip test of each participant's slope on sedation level (awake 0, light 1, deep 2), 10,000 flips;
  3. window-level linear mixed model: measure ~ level (+ fd_z) + (1 + level | participant) (statsmodels MixedLM, REML);
     for own_var also with FD as covariate, because deep sedation moved more.
Run:    python3 73_propofol_trend.py   [path/to/propofol_windows.tsv]
Output: output/propofol/propofol_trend.txt
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import page_trend_test
import statsmodels.formula.api as smf
warnings.simplefilter("ignore")

INP = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("output/propofol/propofol_windows.tsv")
LEVEL = {"awake": 0, "light": 1, "deep": 2}
rng = np.random.default_rng(84)
W = pd.read_csv(INP, sep="\t")
W = W[W.state.isin(LEVEL)].copy()
W["level"] = W.state.map(LEVEL)
full = W.groupby("sub").state.nunique()
W = W[W["sub"].isin(full[full == 3].index)]
W["fd_z"] = (W.fd - W.fd.mean()) / W.fd.std()
V = W.groupby(["sub", "level"])[["own_var", "isc", "fd"]].mean().reset_index()
out = [f"Propofol within-participant trend; input {INP}; participants with all three levels: {W['sub'].nunique()}; "
       f"windows: {len(W)}"]
out.append("Participant means (mean over participants): \n" + V.groupby("level")[["own_var", "isc", "fd"]].mean().round(4).to_string())
for m, up in (("own_var", True), ("isc", False), ("fd", True)):
    P = V.pivot(index="sub", columns="level", values=m)[[0, 1, 2]]
    data = P.values if up else -P.values               # Page: columns in predicted increasing order
    pg = page_trend_test(data)
    sl = np.array([np.polyfit([0, 1, 2], r, 1)[0] for r in P.values])
    null = np.array([(sl * rng.choice([-1, 1], len(sl))).mean() for _ in range(10000)])
    p_sf = (1 + np.sum(np.abs(null) >= abs(sl.mean()))) / 10001
    steps = ((np.diff(P.values, axis=1) > 0) if up else (np.diff(P.values, axis=1) < 0)).all(1).mean()
    out.append(f"\n{m}: Page L = {pg.statistic:.1f}, p = {pg.pvalue:.4f} (predicted order {'awake<light<deep' if up else 'awake>light>deep'}); "
               f"slope per level {sl.mean():.4f} (SE {sl.std(ddof=1) / np.sqrt(len(sl)):.4f}), sign-flip p = {p_sf:.4f}; "
               f"participants with the predicted order at both steps: {steps * len(sl):.0f} of {len(sl)}")
    for f in (["level"] if m == "fd" else ["level", "level + fd_z"]):
        try:
            r = smf.mixedlm(f"{m} ~ {f}", W, groups=W["sub"], re_formula="~level").fit(reml=True)
            ci = r.conf_int().loc["level"]
            out.append(f"  mixed model {m} ~ {f} + (1 + level | participant): level {r.params['level']:.4f} "
                       f"[{ci[0]:.4f}, {ci[1]:.4f}], p = {r.pvalues['level']:.4f}" + (" (converged)" if r.converged else " (NOT converged)"))
        except Exception as e:
            out.append(f"  mixed model {m} ~ {f}: failed ({e})")
txt = "\n".join(out)
print(txt)
if len(sys.argv) < 3:
    open(os.path.join(os.path.dirname(INP), "propofol_trend.txt"), "w").write(txt + "\n")
