#!/usr/bin/env python3
# Pupil effects with gaze position and gaze dispersion as covariates.
# Input:
#   output/measured_arousal/windows_nndbteens.tsv (36)
#   output/hcp7t/windows_hcp7t.tsv (44)
# Output: output/gaze_control/gaze_models.tsv
# Run:    python3 50_gaze_control.py


import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

WT = dict(nndbteens="output/measured_arousal/windows_nndbteens.tsv",
          hcp7t="output/hcp7t/windows_hcp7t.tsv")
COV = dict(nndbteens=["gaze_x", "gaze_y", "blink_frac", "fd"], hcp7t=["gaze_x", "gaze_y", "fd", "pupil_invalid"])
YS = ["own_var", "isc", "own_ac1", "self_persist"]
OUT = "output/gaze_control"


def demean(d, cols, groups, iters=10):
    x = d[cols].astype(float).copy()
    for _ in range(iters if len(groups) > 1 else 1):
        for g in groups:
            x = x - x.groupby(d[g]).transform("mean")
    return x


def ols(d, y, xs, groups, clusters):
    cols = [y] + xs
    d = d[cols + ["sub", "subrun", "win_id"] + [c for c in clusters if c not in ("sub", "win_id")]].dropna()
    if len(d) < 200:
        return None
    x = demean(d, cols, groups) if groups else d[cols].astype(float)
    x = (x - x.mean()) / x.std().replace(0, 1)
    g = np.column_stack([pd.factorize(d[c])[0] for c in clusters])
    m = sm.OLS(x[y].values, sm.add_constant(x[xs].values)).fit(cov_type="cluster", cov_kwds={"groups": g})
    return dict(beta=m.params[1], se=m.bse[1], p=m.pvalues[1], n=len(d), n_sub=d["sub"].nunique())


def prepare(W, ds):
    W = W.copy()
    W["sub"] = W["sub"].astype(str)
    W["subrun"] = W["sub"] + "_" + W["run"].astype(str)
    for c in ["gaze_x", "gaze_y"]:
        s = W.groupby("win_id")[c].transform("sum")
        n = W.groupby("win_id")[c].transform("count")
        W[c + "_others"] = (s - W[c].fillna(0)) / (n - W[c].notna())
    W["gaze_dist"] = np.sqrt((W.gaze_x - W.gaze_x_others) ** 2 + (W.gaze_y - W.gaze_y_others) ** 2)
    W["gaze_dist"] = (W.gaze_dist - W.gaze_dist.mean()) / W.gaze_dist.std()
    W["gaze_dist2"] = W.gaze_dist ** 2
    med = W.groupby("subrun")["gaze_dist"].transform("median")
    W["close"] = W.gaze_dist <= med
    return W


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds, f in WT.items():
        if not os.path.exists(f):
            print("missing", f); continue
        W = prepare(pd.read_csv(f, sep="\t"), ds)
        cov = [c for c in COV[ds] if c in W]
        print("\n=== %s: %d viewer-windows, %d viewers; gaze_dist valid %.2f; r(gaze_dist, |pupil - others|) = %.3f"
              % (ds, len(W), W["sub"].nunique(), W.gaze_dist.notna().mean(),
                 W[["gaze_dist"]].assign(a=(W.pupil - W.pupil_others).abs()).corr().iloc[0, 1]), flush=True)
        for y in YS:
            if y not in W:
                continue
            for label, xs, sub in [("base", ["pupil"] + cov, W),
                                   ("+gaze_dist", ["pupil"] + cov + ["gaze_dist", "gaze_dist2"], W),
                                   ("close_gaze_only", ["pupil"] + cov, W[W.close])]:
                r = ols(sub, y, xs, ["subrun", "win_id"], ["sub", "win_id"])
                if r:
                    rows.append(dict(dataset=ds, part="A individual pupil", outcome=y, model=label, term="pupil", **r))
                    print("  A %-13s %-16s pupil b=%7.3f se=%.3f p=%.3g n=%d" % (y, label, r["beta"], r["se"], r["p"], r["n"]))
        cv = [c for c in cov if c not in ("gaze_x", "gaze_y")]
        r = ols(W, "gaze_dist", ["pupil"] + cv, ["subrun", "win_id"], ["sub", "win_id"])
        if r:
            rows.append(dict(dataset=ds, part="B1 gaze divergence", outcome="gaze_dist", model="M2", term="pupil", **r))
            print("  B1 gaze_dist ~ individual pupil: b=%.3f se=%.3f p=%.3g" % (r["beta"], r["se"], r["p"]))
        agg = {"gaze_dist": "mean", "pupil": "mean", "run": "first"}
        if "isc_Vis" in W:
            agg["isc_Vis"] = "mean"
        G = W.groupby("win_id").agg(agg).reset_index().rename(columns={"gaze_dist": "dispersion", "pupil": "shared_pupil"})
        G["sub"] = G["run"].astype(str); G["subrun"] = G["sub"]
        for label, xs in [("shared pupil", ["shared_pupil"]), ("shared pupil + visual ISC",
                                                                  ["shared_pupil"] + (["isc_Vis"] if "isc_Vis" in G else []))]:
            r = ols(G, "dispersion", xs, ["subrun"], ["sub"]) if len(G) >= 200 else None
            if r is None and len(G) >= 30:
                d = G[["dispersion"] + xs + ["run"]].dropna()
                X = pd.get_dummies(d["run"].astype(str), drop_first=True).astype(float)
                Z = d[xs].apply(lambda v: (v - v.mean()) / v.std())
                m = sm.OLS((d.dispersion - d.dispersion.mean()) / d.dispersion.std(),
                           sm.add_constant(pd.concat([Z, X], axis=1))).fit(cov_type="HC3")
                r = dict(beta=m.params[xs[0]], se=m.bse[xs[0]], p=m.pvalues[xs[0]], n=len(d), n_sub=d.run.nunique())
            if r:
                rows.append(dict(dataset=ds, part="B2 gaze dispersion", outcome="dispersion", model=label, term="shared_pupil", **r))
                print("  B2 dispersion ~ %-26s b=%.3f se=%.3f p=%.3g windows=%d" % (label, r["beta"], r["se"], r["p"], r["n"]))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "gaze_models.tsv"), sep="\t", index=False, float_format="%.5g")
    print("\ndone:", os.path.join(OUT, "gaze_models.tsv"))


if __name__ == "__main__":
    main()
