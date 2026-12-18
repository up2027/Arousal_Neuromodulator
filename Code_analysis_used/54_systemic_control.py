#!/usr/bin/env python3
# Systemic-signal control for individual arousal: the viewer's own global-signal amplitude as a covariate, and
# "local" measures computed after the mean across cortical regions is removed at each time point (Note S6).
# Input:
#   output/parcel_ts/ (34, 43), output/physio/ (35), the HCP 7T files of 43; optional output/parcel_ts_physctl/ (46)
# Output: output/systemic_control/<variant>/<dataset>/, output/systemic_control/systemic_control_summary.tsv
# Run:    python3 54_systemic_control.py teens|emofilm|hcp7t [--variant none|gsr|physio|both] [--test]
#         python3 54_systemic_control.py summary


import importlib
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CTL = os.path.join("output", "parcel_ts_physctl")
OUT = os.path.join("output", "systemic_control")
EPS = 1e-6
NEW = ["gs_amp", "own_var_global", "own_var_local", "isc_local", "own_ac1_local", "own_var_chk"]
OUTCOMES = ["own_var", "isc", "own_ac1", "shared_var", "gs_amp", "own_var_global", "own_var_local", "isc_local",
            "own_ac1_local"]
WITH_GS = ["own_var", "isc", "own_ac1", "own_var_local", "isc_local"]


def fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def window_extra(X, G):
    def resid(X, G):
        Xc, Gc = X - X.mean(0), G - G.mean(0)
        beta = (Xc * Gc).mean(0) / np.maximum((Gc ** 2).mean(0), EPS)
        return Xc - beta * Gc, Xc, Gc
    E, Xc, Gc = resid(X, G)
    gs = X.mean(1)
    eg = E.mean(1)
    Xl, Gl = X - X.mean(1, keepdims=True), G - G.mean(1, keepdims=True)
    El, Xlc, Glc = resid(Xl, Gl)
    e0, e1 = El[:-1], El[1:]
    ac = fz((e0 * e1).sum(0) / np.maximum(np.sqrt((e0 ** 2).sum(0) * (e1 ** 2).sum(0)), EPS))
    r = (Xlc * Glc).sum(0) / np.sqrt((Xlc ** 2).sum(0) * (Glc ** 2).sum(0) + EPS)
    return dict(gs_amp=np.log(np.var(gs) + EPS), own_var_global=np.log(np.var(eg) + EPS),
                own_var_local=np.nanmean(np.log((El ** 2).mean(0) + EPS)), isc_local=np.nanmean(fz(r)),
                own_ac1_local=np.nanmean(ac), own_var_chk=np.nanmean(np.log((E ** 2).mean(0) + EPS)))


def extra_table(mat, ds, data, max_runs=None):
    cf = mat.CONF[ds]
    lab = pd.read_csv(os.path.join(mat.PARCEL, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    cortex = np.where(lab["network"].values != "Subcortex")[0]
    W = cf["win"]
    rows = []
    for k, (run, D) in enumerate(data.items()):
        if max_runs and k >= max_runs:
            break
        subs = sorted(D)
        T = min(len(D[s][0]) for s in subs)
        for w0 in range(0, T - W + 1, W):
            sl = slice(w0, w0 + W)
            Xs = {s: D[s][0][sl][:, cortex] for s in subs}
            full = [s for s in subs if np.isfinite(Xs[s]).all()]
            if len(full) < 5:
                continue
            tot = sum(Xs[s] for s in full)
            for s in full:
                G = (tot - Xs[s]) / (len(full) - 1)
                rows.append(dict(run=run, window=w0 // W, sub=s, **window_extra(Xs[s], G)))
    return pd.DataFrame(rows)


def twoway(mat, Wt, specs):
    import statsmodels.api as sm
    Wt = Wt.copy()
    Wt["subrun"] = Wt["sub"] + "_" + Wt["run"].astype(str)
    out = []
    for x, model, covs, covset, outcomes in specs:
        for meas in outcomes:
            cv = [c for c in covs if c != meas]
            cols = [meas, x] + cv
            if any(c not in Wt for c in cols):
                continue
            d = Wt[cols + ["sub", "subrun", "win_id"]].dropna()
            if len(d) < 50 or d["sub"].nunique() < 5:
                continue
            dm = mat.demean(d, cols, ["subrun", "win_id"], iters=10) if model == "M2_individual" \
                else mat.demean(d, cols, ["subrun"])
            sd = dm.std()
            if sd[meas] == 0 or sd[x] == 0:
                continue
            cv = [c for c in cv if sd[c] > 0]
            dm = (dm - dm.mean()) / sd.replace(0, 1)
            g = np.column_stack([pd.factorize(d["sub"])[0], pd.factorize(d["win_id"])[0]])
            m = sm.OLS(dm[meas].values, sm.add_constant(dm[[x] + cv].values)).fit(
                cov_type="cluster", cov_kwds={"groups": g})
            out.append(dict(arousal=x.replace("_others", ""), model=model, covset=covset, measure=meas,
                            beta=m.params[1], se=m.bse[1], p=m.pvalues[1], n=len(d), n_sub=d["sub"].nunique()))
    return pd.DataFrame(out)


def set_qc(mat, ds):
    name = mat.CONF[ds]["name"]
    sf = os.path.join(mat.PHYS, name, "physio_summary.tsv")
    if not os.path.exists(sf):
        print("  NOTE: no physio_summary.tsv, physiology QC not applied:", sf)
        return
    for _, r in pd.read_csv(sf, sep="\t").iterrows():
        q = {k: float(r[k]) for k in ["physio_s", "n_tr", "hr_beats_ok", "hr_mean"] if k in r and pd.notna(r[k])}
        if ds == "teens":
            q.pop("physio_s", None)
        if "physio_s" not in q:
            q["physio_s"] = q.get("n_tr", 0) * mat.CONF[ds]["tr"]
        mat.QC[(r["sub"], str(r["run"]))] = q


def run(ds, variant, test):
    mat = importlib.import_module("36_bodily_arousal_tests")
    hcp = importlib.import_module("44_hcp7t_tests")
    if variant != "none":
        mat.PARCEL = os.path.join(CTL, variant)
        hcp.PDIR = os.path.join(CTL, variant, "hcp7t")
        if not os.path.isdir(mat.PARCEL):
            sys.exit(f"{mat.PARCEL} not found: run 46_physiological_noise.py clean {ds} first")
    name = mat.CONF[ds]["name"]
    if ds == "hcp7t":
        data = hcp.load(None)
    else:
        set_qc(mat, ds)
        data, _ = (mat.load_teens if ds == "teens" else mat.load_emo)(None)
    if test:
        data = dict(list(data.items())[:3])
    print(f"\n{ds} / {variant}: building windows ...", flush=True)
    Wt = mat.window_table(ds, data)
    print("  adding systemic-control measures ...", flush=True)
    X = extra_table(mat, ds, data)
    Wt = Wt.merge(X, on=["run", "window", "sub"], how="left")
    ok = Wt[["own_var", "own_var_chk"]].dropna()
    r = np.corrcoef(ok.own_var, ok.own_var_chk)[0, 1] if len(ok) > 10 else np.nan
    print(f"  {len(Wt)} windows, {Wt['sub'].nunique()} viewers; check r(own_var, own_var_chk) = {r:.4f} (should be ~1)")
    cfa, cov = mat.CONF[ds]["arousal"], mat.CONF[ds]["cov"]
    specs = []
    for a in cfa:
        if a not in Wt or a == "lc_resid":
            continue
        c = [x for x in cov.get(a, []) if x in Wt]
        for x, mdl in [(a, "M2_individual"), (a + "_others", "M3_shared")]:
            specs.append((x, mdl, c, "base", OUTCOMES))
            specs.append((x, mdl, c + ["gs_amp"], "base+gs_amp", WITH_GS))
    M = twoway(mat, Wt, specs)
    M["dataset"], M["variant"] = name, variant
    show = M[M.arousal.isin([a for a in cfa if a != "lc_resid"])]
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(show[["arousal", "model", "covset", "measure", "beta", "se", "p", "n_sub"]].round(4).to_string(index=False))
    if test:
        print("TEST ONLY: nothing written")
        return
    od = os.path.join(OUT, variant, ds)
    os.makedirs(od, exist_ok=True)
    Wt[["run", "window", "win_id", "sub"] + [c for c in NEW if c in Wt]].to_csv(
        os.path.join(od, f"windows_extra_{name}.tsv"), sep="\t", index=False, float_format="%.5f")
    M.to_csv(os.path.join(od, f"models_systemic_{name}.tsv"), sep="\t", index=False, float_format="%.5g")
    print(f"done: {ds} {variant} -> {od}")


def summary():
    F = glob.glob(os.path.join(OUT, "*", "*", "models_systemic_*.tsv"))
    if not F:
        print("no outputs yet"); return
    T = pd.concat([pd.read_csv(f, sep="\t") for f in F])
    T.to_csv(os.path.join(OUT, "systemic_control_summary.tsv"), sep="\t", index=False, float_format="%.5g")
    key = T[T.measure.isin(["own_var", "own_var_local", "own_var_global", "isc", "isc_local", "gs_amp"])]
    P = key.pivot_table(index=["dataset", "variant", "arousal", "model", "measure"], columns="covset",
                        values=["beta", "p"])
    P.columns = [f"{a}_{b}" for a, b in P.columns]
    with pd.option_context("display.width", 220, "display.max_rows", 1000):
        print(P.round(4).to_string())
    print("summary:", os.path.join(OUT, "systemic_control_summary.tsv"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["teens", "emofilm", "hcp7t", "summary"])
    ap.add_argument("--variant", default="none", choices=["none", "gsr", "physio", "both"])
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.cmd == "summary":
        summary()
    else:
        run(a.cmd, a.variant, a.test)


if __name__ == "__main__":
    sys.exit(main())
