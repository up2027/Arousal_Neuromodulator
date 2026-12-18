#!/usr/bin/env python3
# Timing of pupil and brain changes, and differences between viewers.
# Input:
#   output/measured_arousal/windows_nndbteens.tsv (36)
#   output/hcp7t/windows_hcp7t.tsv (44)
#   data/hcp7t/resources/unrestricted_behavioral.csv (HCP)
# Output: output/pupil_timing/
# Run:    python3 47_pupil_timing.py timing|individual


import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
WT = dict(nndbteens="output/measured_arousal/windows_nndbteens.tsv",
          hcp7t="output/hcp7t/windows_hcp7t.tsv")
COV = dict(nndbteens=["gaze_x", "gaze_y", "fd"], hcp7t=["gaze_x", "gaze_y", "fd", "pupil_invalid"])
TRAITS = "data/hcp7t/resources/unrestricted_behavioral.csv"
OUT = "output/pupil_timing"
YS = ["isc", "own_var", "own_ac1"]


def demean(d, cols, groups, iters=10):
    x = d[cols].copy()
    for _ in range(iters if len(groups) > 1 else 1):
        for g in groups:
            x = x - x.groupby(d[g]).transform("mean")
    return x


def fit(d, y, xs, groups):
    import statsmodels.api as sm
    cols = [y] + xs
    d = d[cols + ["sub", "subrun", "win_next"]].dropna()
    if len(d) < 100:
        return None
    x = demean(d, cols, groups)
    x = (x - x.mean()) / x.std().replace(0, 1)
    g = np.column_stack([pd.factorize(d["sub"])[0], pd.factorize(d["win_next"])[0]])
    m = sm.OLS(x[y].values, sm.add_constant(x[xs].values)).fit(cov_type="cluster", cov_kwds={"groups": g})
    return dict(beta=m.params[1], se=m.bse[1], p=m.pvalues[1], n=len(d), n_sub=d["sub"].nunique())


def lagged(W, ds):
    W = W.copy()
    W["subrun"] = W["sub"].astype(str) + "_" + W["run"].astype(str)
    W["pupil_z"] = W.groupby("subrun")["pupil"].transform(lambda v: (v - v.mean()) / (v.std() or 1))
    W["others_z"] = W.groupby("subrun")["pupil_others"].transform(lambda v: (v - v.mean()) / (v.std() or 1))
    W["deviation"] = W["pupil_z"] - W["others_z"]
    W["closeness"] = -W["deviation"].abs()
    W = W.sort_values(["subrun", "window"])
    g = W.groupby("subrun")
    for c in ["closeness", "deviation"] + YS:
        W[c + "_prev"] = g[c].shift(1)
        W[c + "_next"] = g[c].shift(-1)
    W["gap_prev"] = W["window"] - g["window"].shift(1)
    W["gap_next"] = g["window"].shift(-1) - W["window"]
    W["win_next"] = g["win_id"].shift(-1)
    for c in COV[ds]:
        W[c + "_next"] = g[c].shift(-1)
    W.loc[W.gap_next != 1, [c for c in W if c.endswith("_next")]] = np.nan
    W.loc[W.gap_prev != 1, [c for c in W if c.endswith("_prev")]] = np.nan
    return W


def timing():
    rows = []
    for ds, f in WT.items():
        if not os.path.exists(f):
            print("missing", f); continue
        W = lagged(pd.read_csv(f, sep="\t"), ds)
        cv = [c + "_next" for c in COV[ds] if c in W]
        for x in ["closeness", "deviation"]:
            for y in YS:
                W["dy"] = W[y + "_next"] - W[y]
                W["dx_prev"] = W[x] - W[x + "_prev"]
                W["dx"] = W[x + "_next"] - W[x]
                W["dy_prev"] = W[y] - W[y + "_prev"]
                specs = [("forward", y + "_next", [x, y]), ("reverse", x + "_next", [y, x]),
                         ("change_forward", "dy", ["dx_prev"]), ("change_reverse", "dx", ["dy_prev"])]
                for name, yy, xs in specs:
                    for cen, grp in [("within_person", ["subrun"]), ("two_way", ["subrun", "win_next"])]:
                        r = fit(W, yy, xs + cv, grp)
                        if r:
                            rows.append(dict(dataset=ds, pupil=x, measure=y, model=name, centring=cen,
                                             predictor=xs[0], **r))
    T = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(os.path.join(OUT, "timing_models.tsv"), sep="\t", index=False, float_format="%.5g")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(T.round(4).to_string(index=False))
    print("done:", OUT)


def viewer_table(W, ds):
    W = W.copy()
    W["subrun"] = W["sub"].astype(str) + "_" + W["run"].astype(str)
    for c in ["pupil", "pupil_others"]:
        W[c + "_c"] = W[c] - W.groupby("subrun")[c].transform("mean")
    rows = []
    meas = ["own_var", "isc", "own_ac1", "shared_var"]
    dev = W[meas] - W.groupby("win_id")[meas].transform("mean")
    for s, d in W.groupby("sub"):
        ok = d[["pupil_c", "pupil_others_c"]].dropna()
        r = np.corrcoef(ok.pupil_c, ok.pupil_others_c)[0, 1] if len(ok) >= 20 else np.nan
        row = dict(sub=s, pupil_coupling=np.arctanh(np.clip(r, -.999, .999)), n_windows=len(d), n_pupil=len(ok),
                   fd=d["fd"].mean() if "fd" in d else np.nan,
                   pupil_invalid=d["pupil_invalid"].mean() if "pupil_invalid" in d else np.nan,
                   version=str(d["run"].iloc[0])[-2:] if ds == "hcp7t" else "NA")
        for m in meas:
            row["idio_" + m] = dev.loc[d.index, m].mean()
        rows.append(row)
    V = pd.DataFrame(rows)
    return V[V.n_pupil >= 20]


def individual():
    import statsmodels.api as sm
    from scipy import stats
    os.makedirs(OUT, exist_ok=True)
    out, tr = [], []
    for ds, f in WT.items():
        if not os.path.exists(f):
            continue
        V = viewer_table(pd.read_csv(f, sep="\t"), ds)
        V.to_csv(os.path.join(OUT, f"individual_viewers_{ds}.tsv"), sep="\t", index=False, float_format="%.5g")
        for m in ["idio_own_var", "idio_isc", "idio_own_ac1", "idio_shared_var"]:
            cv = [c for c in ["fd", "pupil_invalid"] if V[c].notna().all()]
            X = V[["pupil_coupling"] + cv].copy()
            if ds == "hcp7t" and V.version.nunique() > 1:
                X["v2"] = (V.version == "V2").astype(float)
            Z = (X - X.mean()) / X.std().replace(0, 1)
            y = (V[m] - V[m].mean()) / V[m].std()
            fitm = sm.OLS(y.values, sm.add_constant(Z.values)).fit(cov_type="HC3")
            rho, prho = stats.spearmanr(V.pupil_coupling, V[m])
            out.append(dict(dataset=ds, outcome=m, beta=fitm.params[1], se=fitm.bse[1], p=fitm.pvalues[1],
                            spearman=rho, p_spearman=prho, n=len(V)))
        if ds == "hcp7t" and os.path.exists(TRAITS):
            B = pd.read_csv(TRAITS)
            B["sub"] = B["Subject"].astype(str)
            D = V.assign(sub=V["sub"].astype(str)).merge(B, on="sub", how="inner")
            for t in ["NEOFAC_N", "NEOFAC_E", "NEOFAC_O", "NEOFAC_A", "NEOFAC_C", "PSQI_Score"]:
                if t not in D:
                    continue
                for m in ["pupil_coupling", "idio_own_var"]:
                    ok = D[[t, m]].dropna()
                    rho, p = stats.spearmanr(ok[t], ok[m])
                    tr.append(dict(trait=t, measure=m, spearman=rho, p=p, n=len(ok)))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(OUT, "individual_models.tsv"), sep="\t", index=False, float_format="%.5g")
    with pd.option_context("display.width", 200):
        print(O.round(4).to_string(index=False))
        if tr:
            T = pd.DataFrame(tr)
            p = T.p.values; o = np.argsort(p); q = np.empty_like(p)
            q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
            T["q_fdr"] = np.minimum(q, 1)
            T.to_csv(os.path.join(OUT, "individual_traits.tsv"), sep="\t", index=False, float_format="%.5g")
            print(T.round(4).to_string(index=False))
        else:
            print("traits: no HCP behavioural table at", TRAITS)
    print("done:", OUT)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "timing"
    timing() if cmd == "timing" else individual()
