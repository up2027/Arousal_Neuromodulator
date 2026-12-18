#!/usr/bin/env python3
# HCP 7T: pupil arousal and the window measures.
# Input:
#   output/parcel_ts/hcp7t (43)
# Output: output/hcp7t/windows_hcp7t.tsv, models_hcp7t.tsv, models_hcp7t_twoway.tsv, main_tests_hcp7t.tsv
# Run:    python3 44_hcp7t_tests.py [--subjects ...]


import importlib
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
mat = importlib.import_module("36_bodily_arousal_tests")

PDIR = "output/parcel_ts/hcp7t"
OUT = "output/hcp7t"
RUNS = ["MOVIE1_7T_AP", "MOVIE2_7T_PA", "MOVIE3_7T_PA", "MOVIE4_7T_AP"]
SHIFT, WIN = 5, 15
FD_MAX = 0.5
EXCL = []
mat.CONF["hcp7t"] = dict(name="hcp7t", tr=1.0, shift=SHIFT, win=WIN, arousal=["pupil", "lc_resid"],
                         cov={"pupil": ["gaze_x", "gaze_y", "fd", "pupil_invalid"], "lc_resid": ["fd"]})
mat.NO_FD = False
mat.OUT = OUT


def load(subs):
    data = {}
    for run in RUNS:
        for f in sorted(glob.glob(os.path.join(PDIR, "*", f"*_{run}_extra.tsv"))):
            s = os.path.basename(f).split("_")[0]
            if subs and s not in subs:
                continue
            pf = f.replace("_extra.tsv", "_parcels216.tsv")
            if not os.path.exists(pf):
                continue
            E = pd.read_csv(f, sep="\t")
            B = pd.read_csv(pf, sep="\t").values.astype(float)
            n = min(len(E), len(B))
            E, B = E.iloc[:n].reset_index(drop=True), B[:n]
            B = mat.shift_up(mat.zs(B), SHIFT)
            lc = mat.shift_up(E[["lc", "pons"]].values.astype(float), SHIFT)
            ok = np.isfinite(lc).all(1)
            res = np.full(n, np.nan)
            if ok.sum() > 50:
                X = np.column_stack([np.ones(ok.sum()), lc[ok, 1]])
                res[ok] = lc[ok, 0] - X @ np.linalg.lstsq(X, lc[ok, 0], rcond=None)[0]
            clip = E["clip"].values
            if np.nanmean(E.fd.values[clip > 0]) > FD_MAX:
                EXCL.append((s, run, "mean FD > 0.5 mm")); continue
            if np.mean(E.pupil_valid.values[clip > 0] >= 0.5) < 0.5:
                E["pupil"] = np.nan; EXCL.append((s, run, "pupil valid in < 50% of clip TRs (pupil only)"))
            B[clip == 0] = np.nan
            ph = pd.DataFrame(dict(pupil=E.pupil, pupil_valid=E.pupil_valid, gaze_x=E.gaze_x, gaze_y=E.gaze_y,
                                   fd=E.fd, pupil_invalid=1 - E.pupil_valid, lc_resid=res))
            ph.loc[clip == 0, :] = np.nan
            key = f"{run}_{E.version.iloc[0]}"
            data.setdefault(key, {})[s] = (B, None, ph)
    nrun = {}
    for D in data.values():
        for s_ in D:
            nrun[s_] = nrun.get(s_, 0) + 1
    few = {s_ for s_, k in nrun.items() if k < 2}
    for k in list(data):
        data[k] = {s_: v for s_, v in data[k].items() if s_ not in few}
        if len(data[k]) < 5:
            del data[k]
    EXCL.extend((s_, "all", "fewer than 2 usable runs") for s_ in sorted(few))
    for k, D in data.items():
        print(f"  {k}: {len(D)} viewers", flush=True)
    return data


def twoway(Wt, rows):
    import statsmodels.api as sm
    Wt = Wt.copy()
    Wt["subrun"] = Wt["sub"] + "_" + Wt["run"].astype(str)
    out = []
    for x, model, covs in rows:
        base = x.replace("_others", "")
        for meas in mat.MEAS:
            cols = [meas, x] + covs
            d = Wt[cols + ["sub", "subrun", "win_id"]].dropna()
            if len(d) < 50:
                continue
            dm = mat.demean(d, cols, ["subrun", "win_id"], iters=10) if model == "M2_idiosyncratic" \
                else mat.demean(d, cols, ["subrun"])
            dm = (dm - dm.mean()) / dm.std().replace(0, 1)
            g = np.column_stack([pd.factorize(d["sub"])[0], pd.factorize(d["win_id"])[0]])
            m = sm.OLS(dm[meas].values, sm.add_constant(dm[[x] + covs].values)).fit(
                cov_type="cluster", cov_kwds={"groups": g})
            out.append(dict(arousal=base, model=model, covariates="+".join(covs), measure=meas,
                            beta=m.params[1], se=m.bse[1], p=m.pvalues[1], n=len(d), n_sub=d["sub"].nunique()))
    return pd.DataFrame(out)


def main_tests(Wt):
    import statsmodels.api as sm
    cov = mat.CONF["hcp7t"]["cov"]["pupil"]
    Wt = Wt.copy()
    Wt["subrun"] = Wt["sub"] + "_" + Wt["run"].astype(str)
    Wt["pupil_rel"] = Wt["pupil"] - Wt["pupil_others"]
    tests = [("H1a", "M2", "own_var", "+"), ("H1b", "M2", "isc", "-"), ("H2a", "M3v", "own_ac1", "-"),
             ("H2b", "M3v", "self_persist", "-"), ("H2c", "M3v", "own_var", "-"), ("H3", "joint", "own_var", "<")]
    out = []
    for h, mdl, y, sign in tests:
        if mdl == "M2":
            xs, cv, grp = ["pupil"], cov, ["subrun", "win_id"]
        elif mdl == "M3v":
            xs, cv, grp = ["pupil_others"], cov + ["isc_Vis"], ["subrun"]
        else:
            xs, cv, grp = ["pupil_others", "pupil_rel"], cov, ["subrun"]
        cols = [y] + xs + cv
        d = Wt[cols + ["sub", "subrun", "win_id"]].dropna()
        dm = mat.demean(d, cols, grp, iters=10 if len(grp) > 1 else 1)
        dm = (dm - dm.mean()) / dm.std().replace(0, 1)
        g = np.column_stack([pd.factorize(d["sub"])[0], pd.factorize(d["win_id"])[0]])
        m = sm.OLS(dm[y].values, sm.add_constant(dm[xs + cv].values)).fit(cov_type="cluster", cov_kwds={"groups": g})
        if mdl == "joint":
            L = np.zeros(len(m.params)); L[1], L[2] = 1, -1
            w = m.t_test(L)
            b, se, p = float(np.squeeze(w.effect)), float(np.squeeze(w.sd)), float(np.squeeze(w.pvalue))
        else:
            b, se, p = m.params[1], m.bse[1], m.pvalues[1]
        out.append(dict(hypothesis=h, model=mdl, outcome=y, predicted=sign, estimate=b, se=se, p=p,
                        lo=b - 1.96 * se, hi=b + 1.96 * se, n=len(d), n_sub=d["sub"].nunique()))
    R = pd.DataFrame(out)
    o = np.argsort(R.p.values); k = len(R); adj = np.empty(k); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (k - i) * R.p.values[j])); adj[j] = run
    R["p_holm"] = adj
    R["supported"] = [(r.p_holm < .05) and ((r.estimate > 0) if r.predicted == "+" else (r.estimate < 0))
                      for r in R.itertuples()]
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="*", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print("Loading HCP 7T ...", flush=True)
    data = load(a.subjects)
    Wt = mat.window_table("hcp7t", data)
    Wt["version"] = Wt["run"].str[-2:]
    Wt.to_csv(os.path.join(OUT, "windows_hcp7t.tsv"), sep="\t", index=False, float_format="%.5f")
    print(f"  windows: {len(Wt)} rows, {Wt['sub'].nunique()} viewers, {Wt['win_id'].nunique()} film windows", flush=True)
    M = mat.models("hcp7t", Wt)
    M.to_csv(os.path.join(OUT, "models_hcp7t.tsv"), sep="\t", index=False, float_format="%.5g")
    cv = mat.CONF["hcp7t"]["cov"]
    spec = [("pupil", "M1_within_person", cv["pupil"]), ("pupil", "M2_idiosyncratic", cv["pupil"]),
            ("pupil_others", "M3_shared", cv["pupil"]), ("pupil_others", "M3_shared", cv["pupil"] + ["isc_Vis"]),
            ("lc_resid", "M2_idiosyncratic", ["fd"]), ("lc_resid_others", "M3_shared", ["fd"])]
    T2 = twoway(Wt, spec)
    T2.to_csv(os.path.join(OUT, "models_hcp7t_twoway.tsv"), sep="\t", index=False, float_format="%.5g")
    C = main_tests(Wt)
    C.to_csv(os.path.join(OUT, "main_tests_hcp7t.tsv"), sep="\t", index=False, float_format="%.5g")
    pd.DataFrame(EXCL, columns=["sub", "run", "reason"]).to_csv(os.path.join(OUT, "exclusions_hcp7t.tsv"),
                                                                sep="\t", index=False)
    print(f"  exclusions: {len(EXCL)} (see exclusions_hcp7t.tsv)")
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print("\nCortex, SEs clustered by viewer:")
        print(M[M.network == "cortex"][["arousal", "model", "measure", "beta", "p", "n_sub"]].round(4).to_string(index=False))
        print("\nCortex, two-way clustered (viewer, window):")
        print(T2[["arousal", "model", "covariates", "measure", "beta", "p", "n_sub"]].round(4).to_string(index=False))
        print("\nMAIN TESTS (two-way clustered, Holm over 6):")
        print(C.round(4).to_string(index=False))
    print("done:", OUT)


if __name__ == "__main__":
    sys.exit(main())
