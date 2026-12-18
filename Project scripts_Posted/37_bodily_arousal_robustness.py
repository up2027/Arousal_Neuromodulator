#!/usr/bin/env python3
# Robustness of the bodily arousal results: two-way clustering, time-shift null.
# Input:
#   output/measured_arousal/windows_<dataset>.tsv (36)
# Output: output/measured_arousal/measured_robustness.tsv, measured_robustness_twoway.tsv
# Run:    python3 37_bodily_arousal_robustness.py --in output/measured_arousal --out output/measured_arousal


import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
TEEN_COV = ["gaze_x", "gaze_y", "blink_frac", "fd"]
SPECS = [("nndbteens", "pupil_others", "pupil", TEEN_COV),
         ("emofilm", "scr_count_others", "scr_count", []),
         ("emofilm", "rated_intensity", None, [])]
MEAS = ["isc", "own_var", "input_drive"]


def demean(d, cols, g):
    return d[cols] - d.groupby(g)[cols].transform("mean")


def fit(d, y, x, covs):
    cols = [y, x] + covs
    d = d[cols + ["sub", "subrun"]].dropna()
    dm = demean(d, cols, "subrun")
    sd = dm.std()
    cv = [c for c in covs if sd[c] > 0]
    dm = (dm - dm.mean()) / sd.replace(0, 1)
    m = sm.OLS(dm[y].values, sm.add_constant(dm[[x] + cv].values, has_constant="add")).fit(
        cov_type="cluster", cov_kwds={"groups": d["sub"].values})
    return float(m.params[1]), float(m.bse[1]), float(m.pvalues[1]), len(d), d["sub"].nunique()


def shift_null(W, y, x, covs, nperm=2000, seed=33):
    cols = [y, x] + covs
    d = W[cols + ["sub", "subrun", "run", "window"]].dropna().copy()
    rng = np.random.default_rng(seed)
    dm = demean(d, cols, "subrun")
    dm = (dm - dm.mean()) / dm.std().replace(0, 1)
    Y = dm[y].values
    C = np.c_[np.ones(len(dm)), dm[covs].values] if covs else np.ones((len(dm), 1))
    P = np.eye(len(C)) if False else None
    beta_c = np.linalg.lstsq(C, Y, rcond=None)[0]
    Yr = Y - C @ beta_c

    def partial_b(xv):
        xr = xv - C @ np.linalg.lstsq(C, xv, rcond=None)[0]
        return (xr @ Yr) / (xr @ xr)

    obs = partial_b(dm[x].values)
    d["_i"] = np.arange(len(d))
    nwin = d.groupby("run")["window"].max() + 1
    key = {(s, r, w): v for s, r, w, v in zip(d["sub"], d["run"], d["window"], d[x].values)}
    null = np.empty(nperm)
    runs = list(nwin.index)
    for k in range(nperm):
        sh = {r: rng.integers(1, int(nwin[r])) for r in runs}
        xs = np.array([key.get((s, r, (w + sh[r]) % int(nwin[r])), np.nan)
                       for s, r, w in zip(d["sub"], d["run"], d["window"])])
        ok = np.isfinite(xs)
        xs[~ok] = np.nanmean(xs)
        xd = pd.Series(xs).groupby(d["subrun"].values).transform(lambda v: v - v.mean()).values
        xd = (xd - xd.mean()) / (xd.std() or 1)
        null[k] = partial_b(xd)
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (nperm + 1)
    return obs, float(np.mean(null)), float(np.std(null)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nperm", type=int, default=2000)
    ap.add_argument("--twoway-only", action="store_true")
    a = ap.parse_args()
    if a.twoway_only:
        os.makedirs(a.out, exist_ok=True)
        twoway(a.inp, a.out)
        return
    rows = []
    cache = {}
    for ds, x, own, covs in SPECS:
        if ds not in cache:
            W = pd.read_csv(os.path.join(a.inp, f"windows_{ds}.tsv"), sep="\t")
            W["run"] = W["run"].astype(str)
            W["subrun"] = W["sub"] + "_" + W["run"]
            W["isc_nonvis"] = W[[f"isc_{n}" for n in NETS if n != "Vis"]].mean(axis=1)
            g = W.groupby("win_id")["own_var"]
            W["others_own_var"] = (g.transform("sum") - W["own_var"]) / (g.transform("count") - 1)
            cache[ds] = W
        W = cache[ds]
        covs = [c for c in covs if c in W]
        for meas in MEAS:
            checks = [("R0_reproduce", meas, covs)]
            if own:
                checks.append(("R1_plus_own_arousal", meas, covs + [own]))
            checks.append(("R2_plus_others_own_var", meas, covs + ["others_own_var"]))
            checks.append(("R3_plus_visual_isc", "isc_nonvis" if meas == "isc" else meas, covs + ["isc_Vis"]))
            for name, y, cv in checks:
                b, se, p, n, ns = fit(W, y, x, cv)
                rows.append(dict(dataset=ds, arousal=x, check=name, measure=y, beta=b, se=se, p=p, n=n, n_sub=ns))
                print(f"{ds:9s} {x:17s} {name:24s} {y:12s} b={b:+.3f} se={se:.3f} p={p:.2g} n={n} subs={ns}", flush=True)
            obs, mn, sdv, p = shift_null(W, meas, x, covs, a.nperm)
            rows.append(dict(dataset=ds, arousal=x, check="R4_time_shift_null", measure=meas, beta=obs, se=sdv, p=p,
                             n=np.nan, n_sub=np.nan, null_mean=mn))
            print(f"{ds:9s} {x:17s} {'R4_time_shift_null':24s} {meas:12s} b={obs:+.3f} null mean={mn:+.3f} sd={sdv:.3f} p={p:.2g}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "measured_robustness.tsv"), sep="\t", index=False, float_format="%.5g")
    print("saved", os.path.join(a.out, "measured_robustness.tsv"))
    twoway(a.inp, a.out)


TW_SPECS = {"nndbteens": [("pupil_others", "M3", TEEN_COV), ("pupil", "M2", TEEN_COV), ("hr_others", "M3", ["fd"]), ("hr", "M2", ["fd"])],
            "emofilm": [("scr_count_others", "M3", []), ("rated_intensity", "M3", []), ("eda_phasic_others", "M3", []),
                        ("scr_count", "M2", []), ("eda_tonic", "M2", []), ("eda_phasic", "M2", []), ("hr_others", "M3", []), ("hr", "M2", [])]}


def dem_iter(d, cols, groups, iters):
    x = d[cols].copy()
    for _ in range(iters):
        for g in groups:
            x = x - x.groupby(d[g]).transform("mean")
    return x


def twoway(inp, out):
    rows = []
    for ds, specs in TW_SPECS.items():
        W = pd.read_csv(os.path.join(inp, f"windows_{ds}.tsv"), sep="\t")
        W["run"] = W["run"].astype(str)
        W["subrun"] = W["sub"] + "_" + W["run"]
        W["isc_nonvis"] = W[[f"isc_{n}" for n in NETS if n != "Vis"]].mean(axis=1)
        W["wid"] = pd.factorize(W["win_id"])[0]
        W["sid"] = pd.factorize(W["sub"])[0]
        for x, mod, covs in specs:
            ys = [("isc", []), ("own_var", []), ("input_drive", []), ("isc_nonvis", ["isc_Vis"])] + \
                 [(f"isc_{n}", []) for n in NETS]
            for y, extra in ys:
                cv = [c for c in covs + extra if c in W]
                cols = [y, x] + cv
                d = W[cols + ["sub", "subrun", "win_id", "wid", "sid"]].dropna()
                dm = dem_iter(d, cols, ["subrun", "win_id"] if mod == "M2" else ["subrun"], 10 if mod == "M2" else 1)
                sd = dm.std()
                cv2 = [c for c in cv if sd[c] > 0]
                dm = (dm - dm.mean()) / sd.replace(0, 1)
                X = sm.add_constant(dm[[x] + cv2].values, has_constant="add")
                m1 = sm.OLS(dm[y].values, X).fit(cov_type="cluster", cov_kwds={"groups": d["sid"].values})
                m2 = sm.OLS(dm[y].values, X).fit(cov_type="cluster", cov_kwds={"groups": np.c_[d["sid"].values, d["wid"].values]})
                r = dict(dataset=ds, arousal=x, model=mod, measure=y + ("+visISC" if extra else ""), beta=m1.params[1],
                         se_sub=m1.bse[1], p_sub=m1.pvalues[1], se_twoway=m2.bse[1], p_twoway=m2.pvalues[1],
                         n=len(d), n_sub=d["sub"].nunique(), n_win=d["win_id"].nunique())
                rows.append(r)
                print("%-9s %-18s %s %-18s b=%+.3f p_sub=%.2g se_2way=%.3f p_2way=%.2g n_win=%d" %
                      (ds, x, mod, r["measure"], r["beta"], r["p_sub"], r["se_twoway"], r["p_twoway"], r["n_win"]), flush=True)
    T = pd.DataFrame(rows)
    T["q_net"] = np.nan
    isnet = T["measure"].str.match(r"isc_(Vis|SomMot|DorsAttn|SalVentAttn|Limbic|Cont|Default)$")
    for _, g in T[isnet].groupby(["dataset", "arousal"]):
        p = g["p_twoway"].values
        o = np.argsort(p)
        q = np.empty_like(p)
        q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        T.loc[g.index, "q_net"] = np.minimum(q, 1)
    T.to_csv(os.path.join(out, "measured_robustness_twoway.tsv"), sep="\t", index=False, float_format="%.5g")
    print("saved", os.path.join(out, "measured_robustness_twoway.tsv"))


if __name__ == "__main__":
    main()
