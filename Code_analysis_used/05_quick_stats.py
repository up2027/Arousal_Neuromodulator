#!/usr/bin/env python3
# Quick mixed models: integration, arousal and recall.
# Input:
#   output/events_, recall_, integration_<dataset>.tsv (03, 04)
# Output: output/quick_stats_<dataset>.tsv
# Run:    python3 05_quick_stats.py sherlock|filmfest

import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
DIR = "output"


def z(x):
    return (x - x.mean()) / x.std()


def fit(formula, d):
    m = smf.mixedlm(formula, d, groups=d["sub"]).fit(reml=True, method="lbfgs")
    return m


def show(name, m, terms):
    for t in terms:
        b, se, p = m.params[t], m.bse[t], m.pvalues[t]
        print(f"  {name:38s} {t:12s} b = {b:6.3f}  95% CI [{b - 1.96 * se:6.3f}, {b + 1.96 * se:6.3f}]  p = {p:.4f}")
    return {t: (m.params[t], m.bse[t]) for t in terms}


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "filmfest"
    integ = pd.read_csv(os.path.join(DIR, f"integration_{ds}_thr015.tsv"), sep="\t")
    ev = pd.read_csv(os.path.join(DIR, f"events_{ds}.tsv"), sep="\t")
    rc = pd.read_csv(os.path.join(DIR, f"recall_{ds}.tsv"), sep="\t")
    d = integ.merge(rc, on=["sub", "event"]).merge(
        ev[["event", "duration_tr", "arousal_llm", "arousal_behav"]], on="event")
    print(f"{ds}: {d['sub'].nunique()} subjects, {d.event.nunique()} events, {len(d)} subject-events")
    print(f"  recalled: {d.recalled.mean():.2f}   mean fidelity: {d.recall_fidelity.mean():.3f}")
    d["recall"] = z(d.recall_fidelity)
    d["duration"] = z(d.duration_tr)
    has_arousal = d.arousal_llm.notna().any()
    if has_arousal:
        d["arousal"] = z(d.arousal_llm)
    rows = []
    for meas in ["PC_avg", "Eg", "PC_yeo_avg"]:
        d["M"] = z(d[meas])
        print(f"\n== {meas} ==")
        r = show("recall ~ M", fit("recall ~ M", d), ["M"])
        rows.append((meas, "recall~M", "M", *r["M"]))
        r = show("recall ~ M + duration", fit("recall ~ M + duration", d), ["M"])
        rows.append((meas, "recall~M+duration", "M", *r["M"]))
        if has_arousal:
            ra = show("M ~ arousal", fit("M ~ arousal", d), ["arousal"])
            show("recall ~ arousal", fit("recall ~ arousal", d), ["arousal"])
            rb = show("recall ~ arousal + M", fit("recall ~ arousal + M", d), ["arousal", "M"])
            (a, sa), (b, sb) = ra["arousal"], rb["M"]
            rng = np.random.default_rng(1)
            ab = rng.normal(a, sa, 2000) * rng.normal(b, sb, 2000)
            lo, hi = np.percentile(ab, [2.5, 97.5])
            print(f"  {'indirect effect a*b':38s} {'':12s} = {a * b:6.3f}  95% CI [{lo:6.3f}, {hi:6.3f}]")
            rows.append((meas, "indirect", "a*b", a * b, np.nan))
    out = os.path.join(DIR, f"quick_stats_{ds}.tsv")
    pd.DataFrame(rows, columns=["measure", "model", "term", "estimate", "se"]).to_csv(out, sep="\t", index=False)
    print("\nSaved", out)


if __name__ == "__main__":
    main()
