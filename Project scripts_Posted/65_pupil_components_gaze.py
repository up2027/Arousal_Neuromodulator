#!/usr/bin/env python3
# Phasic and tonic pupil size, and eye-movement synchrony as a marker of attention, in the window analyses
# of NNDb-Teens and the HCP 7T data (Note S7).
# Input:  output/measured_arousal/windows_nndbteens.tsv (36), output/hcp7t/windows_hcp7t.tsv (44), and the
#         region and physiology files read by 36 and 44 (34, 35, 43)
# Output: output/pupil_attention/pupil_gaze_windows_<dataset>.tsv, pupil_attention_models.tsv,
#         pupil_attention_summary.txt
# Run:    python3 65_pupil_components_gaze.py simulate   (recovery check on simulated data)
#         python3 65_pupil_components_gaze.py run


import argparse
import importlib
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "output/pupil_attention"
WT = dict(nndbteens="output/measured_arousal/windows_nndbteens.tsv",
          hcp7t="output/hcp7t/windows_hcp7t.tsv")
CONF = dict(nndbteens=dict(tr=1.5, win=10, cov=["gaze_x", "gaze_y", "blink_frac", "fd"]),
            hcp7t=dict(tr=1.0, win=15, cov=["gaze_x", "gaze_y", "fd", "pupil_invalid"]))
TONIC_SD_S = 10.0
YS = ["own_var", "isc", "own_ac1", "self_persist", "shared_var"]
MIN_TR = 5


def fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def nan_gauss(x, sd_tr):
    k = int(np.ceil(3 * sd_tr))
    t = np.arange(-k, k + 1)
    w = np.exp(-0.5 * (t / sd_tr) ** 2)
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0.0), w, "same")
    den = np.convolve(ok.astype(float), w, "same")
    out = num / np.where(den > 0, den, np.nan)
    out[den < 0.3 * w.sum()] = np.nan
    return out


def components(ph, tr):
    n = len(ph)
    if "pupil" not in ph:
        return np.full(n, np.nan), np.full(n, np.nan)
    p = ph["pupil"].values.astype(float).copy()
    if "pupil_valid" in ph:
        v = ph["pupil_valid"].values.astype(float)
        p[~(v >= 0.5)] = np.nan
    if np.isfinite(p).sum() < 20:
        return np.full(n, np.nan), np.full(n, np.nan)
    p = (p - np.nanmean(p)) / (np.nanstd(p) or 1.0)
    ton = nan_gauss(p, TONIC_SD_S / tr)
    d = np.diff(p - ton, prepend=np.nan)
    pha = np.where(np.isfinite(d), np.maximum(d, 0.0), np.nan)
    return ton, pha


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_TR:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def window_rows(data, ds):
    W, tr = CONF[ds]["win"], CONF[ds]["tr"]
    rows = []
    for run, D in data.items():
        subs = sorted(D)
        T = min(len(D[s][0]) for s in subs)
        sig = {}
        for s in subs:
            ph = D[s][2].iloc[:T].reset_index(drop=True)
            ton, pha = components(ph, tr)
            gx = ph["gaze_x"].values.astype(float) if "gaze_x" in ph else np.full(T, np.nan)
            gy = ph["gaze_y"].values.astype(float) if "gaze_y" in ph else np.full(T, np.nan)
            sig[s] = (ton, pha, gx, gy)
        for w0 in range(0, T - W + 1, W):
            sl = slice(w0, w0 + W)
            gok = [s for s in subs if np.isfinite(sig[s][2][sl]).sum() >= MIN_TR]
            GX = {s: sig[s][2][sl] for s in gok}
            GY = {s: sig[s][3][sl] for s in gok}
            for s in subs:
                ton, pha = sig[s][0][sl], sig[s][1][sl]
                row = dict(run=run, win_id="%s_%d" % (run, w0 // W), sub=str(s),
                           pup_tonic=np.nanmean(ton) if np.isfinite(ton).mean() >= 0.5 else np.nan,
                           pup_phasic=np.nanmean(pha) if np.isfinite(pha).mean() >= 0.5 else np.nan,
                           gaze_isc=np.nan)
                oth = [o for o in gok if o != s]
                if s in gok and len(oth) >= 3:
                    mx = np.nanmean(np.vstack([GX[o] for o in oth]), 0)
                    my = np.nanmean(np.vstack([GY[o] for o in oth]), 0)
                    row["gaze_isc"] = np.nanmean([fz(corr(GX[s], mx)), fz(corr(GY[s], my))])
                rows.append(row)
    return pd.DataFrame(rows)


def loo(W, c):
    g = W.groupby("win_id")[c]
    sm_, n = g.transform("sum"), g.transform("count")
    return (sm_ - W[c].fillna(0)) / (n - W[c].notna().astype(int))


def prepare(Wt, R):
    Wt = Wt.copy()
    Wt["sub"] = Wt["sub"].astype(str)
    R = R.copy()
    R["sub"] = R["sub"].astype(str)
    W = Wt.merge(R[["sub", "win_id", "pup_tonic", "pup_phasic", "gaze_isc"]], on=["sub", "win_id"], how="left")
    W["subrun"] = W["sub"] + "_" + W["run"].astype(str)
    for c in ["pup_tonic", "pup_phasic", "gaze_isc"]:
        W[c + "_others"] = loo(W, c)
    for c in ["gaze_x", "gaze_y"]:
        if c in W:
            W[c + "_o"] = loo(W, c)
    if "gaze_x" in W:
        W["gaze_dist"] = np.sqrt((W.gaze_x - W.gaze_x_o) ** 2 + (W.gaze_y - W.gaze_y_o) ** 2)
        W["gaze_dist"] = (W.gaze_dist - W.gaze_dist.mean()) / W.gaze_dist.std()
    return W


def demean(d, cols, groups, iters=10):
    x = d[cols].astype(float).copy()
    for _ in range(iters if len(groups) > 1 else 1):
        for g in groups:
            x = x - x.groupby(d[g]).transform("mean")
    return x


def fit(W, y, xs, groups, terms):
    import statsmodels.api as sm
    cols = [y] + xs
    d = W[cols + ["sub", "subrun", "win_id"]].dropna()
    if len(d) < 200 or d["sub"].nunique() < 5:
        return None
    x = demean(d, cols, groups)
    x = (x - x.mean()) / x.std().replace(0, 1)
    keep = [c for c in xs if np.isfinite(x[c]).all() and x[c].std() > 0]
    g = np.column_stack([pd.factorize(d["sub"])[0], pd.factorize(d["win_id"])[0]])
    m = sm.OLS(x[y].values, sm.add_constant(x[keep].values)).fit(cov_type="cluster", cov_kwds={"groups": g})
    out = {}
    for t in terms:
        if t in keep:
            i = keep.index(t) + 1
            out[t] = (m.params[i], m.bse[i], m.pvalues[i])
    return out, len(d), d["sub"].nunique()


def run_models(W, ds):
    cov = [c for c in CONF[ds]["cov"] if c in W and W[c].notna().mean() > 0.5]
    rows = []

    def add(part, y, model, xs, groups, terms):
        r = fit(W, y, xs, groups, terms)
        if r is None:
            return
        res, n, ns = r
        for t, (b, se, p) in res.items():
            rows.append(dict(dataset=ds, part=part, outcome=y, model=model, term=t, beta=b, se=se, p=p,
                             lo=b - 1.96 * se, hi=b + 1.96 * se, n=n, n_sub=ns))

    S, I = ["subrun"], ["subrun", "win_id"]
    vis = ["isc_Vis"] if "isc_Vis" in W else []
    gz = [c for c in ["gaze_isc", "gaze_dist"] if c in W]
    for y in [c for c in YS if c in W]:
        add("C1 shared phasic/tonic", y, "both", ["pup_tonic_others", "pup_phasic_others"] + cov, S,
            ["pup_tonic_others", "pup_phasic_others"])
        add("C1 shared phasic/tonic", y, "both+isc_Vis", ["pup_tonic_others", "pup_phasic_others"] + cov + vis, S,
            ["pup_tonic_others", "pup_phasic_others"])
        add("C2 individual phasic/tonic", y, "both", ["pup_tonic", "pup_phasic"] + cov, I, ["pup_tonic", "pup_phasic"])
        add("A1 shared pupil", y, "base+isc_Vis", ["pupil_others"] + cov + vis, S, ["pupil_others"])
        add("A1 shared pupil", y, "+gaze", ["pupil_others", "gaze_isc_others"] + gz + cov + vis, S,
            ["pupil_others", "gaze_isc_others", "gaze_isc"])
        add("A2 individual pupil", y, "base", ["pupil"] + cov, I, ["pupil"])
        add("A2 individual pupil", y, "+gaze", ["pupil"] + gz + cov, I, ["pupil", "gaze_isc"])
    cv = [c for c in cov if c not in ("gaze_x", "gaze_y")]
    add("A3 gaze behaviour", "gaze_isc", "shared+isc_Vis", ["pupil_others"] + cv + vis, S, ["pupil_others"])
    add("A3 gaze behaviour", "gaze_isc", "individual", ["pupil"] + cv, I, ["pupil"])
    return pd.DataFrame(rows)


def summary_lines(M, W, ds):
    L = ["", "=== %s: %d viewer-windows, %d viewers, %d windows" % (ds, len(W), W["sub"].nunique(), W.win_id.nunique()),
         "valid: pup_tonic %.2f, pup_phasic %.2f, gaze_isc %.2f" % (W.pup_tonic.notna().mean(),
                                                                   W.pup_phasic.notna().mean(), W.gaze_isc.notna().mean())]
    c = W[["pupil", "pup_tonic", "pup_phasic", "gaze_isc"]].corr().round(2)
    L.append("correlations (viewer-windows):\n" + c.to_string())
    L.append("mean gaze_isc (Fisher z) %.3f" % W.gaze_isc.mean())
    if len(M):
        k = M[M.dataset == ds][["part", "outcome", "model", "term", "beta", "p", "n_sub"]].copy()
        k["beta"], k["p"] = k.beta.round(4), k.p.map(lambda v: "%.3g" % v)
        L.append(k.to_string(index=False))
    return L


def load(ds, subs):
    if ds == "nndbteens":
        mat = importlib.import_module("36_bodily_arousal_tests")
        data, _ = mat.load_teens(subs)
    else:
        ht = importlib.import_module("44_hcp7t_tests")
        data = ht.load(subs)
    return data


def do_run(a):
    os.makedirs(OUT, exist_ok=True)
    allM, lines = [], []
    for ds in a.datasets:
        if not os.path.exists(WT[ds]):
            print("missing", WT[ds]); continue
        print("Loading %s ..." % ds, flush=True)
        R = window_rows(load(ds, a.subjects), ds)
        Wt = pd.read_csv(WT[ds], sep="\t")
        if a.subjects:
            Wt = Wt[Wt["sub"].astype(str).isin(a.subjects)]
        W = prepare(Wt, R)
        print("  merged: %d of %d viewer-windows have pupil components" % (W.pup_tonic.notna().sum(), len(W)), flush=True)
        W.to_csv(os.path.join(OUT, "pupil_gaze_windows_%s.tsv" % ds), sep="\t", index=False, float_format="%.5f")
        M = run_models(W, ds)
        allM.append(M)
        lines += summary_lines(M, W, ds)
        print("\n".join(summary_lines(M, W, ds)), flush=True)
    if allM:
        M = pd.concat(allM)
        M.to_csv(os.path.join(OUT, "pupil_attention_models.tsv"), sep="\t", index=False, float_format="%.5g")
        open(os.path.join(OUT, "pupil_attention_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("DONE:", OUT)


def do_simulate():
    rng = np.random.default_rng(70)
    ds, tr, Wn = "nndbteens", 1.5, 10
    nsub, T = 30, 600
    t = np.arange(T)
    shared_ev = (rng.random(T) < 0.04).astype(float)
    kern = np.exp(-np.arange(8) / 2.0)
    shared_ph = np.convolve(shared_ev, kern)[:T]
    gx_film = np.cumsum(rng.normal(0, 1, T)) * 0.1
    data, brain_rows = {"run-1": {}}, []
    ind_tonic = {}
    for s in range(nsub):
        sid = "sub-%02d" % s
        slow = nan_gauss(rng.normal(0, 1, T), 20 / tr) * 4
        ind_tonic[sid] = slow
        p = 0.8 * shared_ph + slow + rng.normal(0, 0.2, T)
        valid = np.where(rng.random(T) < 0.05, 0.2, 1.0)
        gx = gx_film + rng.normal(0, 0.5, T)
        gy = 0.5 * gx_film + rng.normal(0, 0.5, T)
        ph = pd.DataFrame(dict(pupil=p, pupil_valid=valid, gaze_x=gx, gaze_y=gy,
                               blink_frac=rng.random(T) * 0.1, fd=rng.random(T) * 0.2))
        data["run-1"][sid] = (np.zeros((T, 3)), None, ph)
    rows = []
    for w0 in range(0, T - Wn + 1, Wn):
        sl = slice(w0, w0 + Wn)
        sh = shared_ph[sl].mean()
        for s in range(nsub):
            sid = "sub-%02d" % s
            ph = data["run-1"][sid][2].iloc[sl]
            own = -0.6 * np.mean(np.maximum(np.diff(shared_ph[w0:w0 + Wn + 1]), 0)) * 10 \
                + 0.5 * ind_tonic[sid][sl].mean() + rng.normal(0, 0.3)
            rows.append(dict(run="run-1", window=w0 // Wn, win_id="run-1_%d" % (w0 // Wn), sub=sid,
                             own_var=own, isc=-own + rng.normal(0, 0.3), own_ac1=rng.normal(), self_persist=rng.normal(),
                             shared_var=rng.normal(), isc_Vis=0.3 * sh + rng.normal(0, 1),
                             pupil=ph.pupil.mean(), gaze_x=ph.gaze_x.mean(), gaze_y=ph.gaze_y.mean(),
                             blink_frac=ph.blink_frac.mean(), fd=ph.fd.mean()))
    Wt = pd.DataFrame(rows)
    Wt["pupil"] = Wt.groupby("sub").pupil.transform(lambda v: (v - v.mean()) / v.std())
    Wt["pupil_others"] = loo(Wt, "pupil")
    R = window_rows(data, ds)
    W = prepare(Wt, R)
    M = run_models(W, ds)
    k = M[(M.outcome == "own_var") | (M.part.str.startswith("A3"))]
    print(k[["part", "outcome", "model", "term", "beta", "p"]].round(4).to_string(index=False))
    get = lambda part, model, term: float(M[(M.outcome == "own_var") & (M.part == part) & (M.model == model)
                                            & (M.term == term)].beta.iloc[0])
    ok = (get("C1 shared phasic/tonic", "both", "pup_phasic_others") < -0.05
          and get("C2 individual phasic/tonic", "both", "pup_tonic") > 0.1
          and abs(get("C2 individual phasic/tonic", "both", "pup_phasic")) < get("C2 individual phasic/tonic", "both", "pup_tonic")
          and W.gaze_isc.mean() > 0.1)
    print("SIMULATION", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "simulate"])
    ap.add_argument("--datasets", nargs="*", default=["nndbteens", "hcp7t"])
    ap.add_argument("--subjects", nargs="*", default=None)
    a = ap.parse_args()
    if a.mode == "simulate":
        sys.exit(0 if do_simulate() else 1)
    do_run(a)


if __name__ == "__main__":
    main()
