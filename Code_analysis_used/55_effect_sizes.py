#!/usr/bin/env python3
# Associations of individual and shared bodily arousal with idiosyncratic variance and ISC in raw units, and
# shared-arousal estimates with visual-network ISC as a covariate.
# Input:  output/measured_arousal/windows_nndbteens.tsv, output/measured_arousal/windows_emofilm.tsv (36)
# Output: output/meta_analysis/effect_sizes.tsv
# Run:    python3 55_effect_sizes.py


import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

IN = "output/measured_arousal/windows_%s.tsv"
OUT = "output/meta_analysis"
COV = dict(nndbteens=["gaze_x", "gaze_y", "blink_frac", "fd"], emofilm=[])
AROUSAL = dict(nndbteens="pupil", emofilm="scr_count")
NONVIS = ["isc_SomMot", "isc_DorsAttn", "isc_SalVentAttn", "isc_Limbic", "isc_Cont", "isc_Default"]


def fit(W, y, x, cov, groups, standardize):
    cols = [y, x] + cov
    d = W[cols + ["sub", "subrun", "win_id"]].dropna()
    X = d[cols].astype(float)
    for _ in range(10 if len(groups) > 1 else 1):
        for g in groups:
            X = X - X.groupby(d[g]).transform("mean")
    sd_x = X[x].std()
    if standardize:
        X = (X - X.mean()) / X.std()
    G = np.column_stack([pd.factorize(d[c])[0] for c in ["sub", "win_id"]])
    m = sm.OLS(X[y].values, sm.add_constant(X[[x] + cov].values)).fit(cov_type="cluster", cov_kwds={"groups": G})
    return m.params[1], m.bse[1], m.pvalues[1], sd_x, len(d), d[y].mean()


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds in ["nndbteens", "emofilm"]:
        W = pd.read_csv(IN % ds, sep="\t")
        W["subrun"] = W["sub"].astype(str) + "_" + W["run"].astype(str)
        W["isc_nonvis"] = W[NONVIS].mean(axis=1)
        a, cov = AROUSAL[ds], COV[ds]
        # individual arousal: centred within viewer x run and within window; raw units per SD of arousal
        for y in ["own_var", "isc"]:
            b, se, p, sd, n, ybar = fit(W, y, a, cov, ["subrun", "win_id"], False)
            per_sd, lo, hi = b * sd, (b - 1.96 * se) * sd, (b + 1.96 * se) * sd
            if y == "own_var":
                eff = [100 * (np.exp(v) - 1) for v in (per_sd, lo, hi)]
                unit = "% change in idiosyncratic variance per SD"
            else:
                eff = [100 * v / ybar for v in (per_sd, lo, hi)]
                unit = "change in ISC per SD, % of mean ISC"
            rows.append(dict(dataset=ds, part="individual", outcome=y, spec="raw", estimate=eff[0], ci_low=eff[1],
                             ci_high=eff[2], p=p, n=n, unit=unit))
        # shared arousal (other viewers' mean), standardized, with and without visual-network ISC
        for y, yy in [("own_var", "own_var"), ("isc", "isc_nonvis")]:
            for spec, extra, out in [("base", [], y), ("visual ISC covariate", ["isc_Vis"], yy)]:
                b, se, p, sd, n, _ = fit(W, out, a + "_others", cov + extra, ["subrun"], True)
                rows.append(dict(dataset=ds, part="shared", outcome=y, spec=spec, estimate=b, ci_low=b - 1.96 * se,
                                 ci_high=b + 1.96 * se, p=p, n=n, unit="standardized beta"))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "effect_sizes.tsv"), sep="\t", index=False, float_format="%.4g")
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
