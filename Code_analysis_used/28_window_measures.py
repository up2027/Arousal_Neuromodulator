#!/usr/bin/env python3
# Window measures (15 s): shared and idiosyncratic variance, idiosyncratic autocorrelation, autoregressive and input coefficients.
# Input:
#   output/parcel_ts/ (02)
#   output/events_, recall_<dataset>.tsv (03)
#   output/cpm_events_filmfest.tsv (14)
# Output: output/gain_<dataset>.tsv, gain_models.tsv, gain_roi_ac1_<dataset>.npz
# Run:    python3 28_window_measures.py [sherlock|filmfest]


import os
import sys
import warnings

import numpy as np
import pandas as pd

PARCEL_DIR = os.environ.get("PARCEL_DIR", "output/parcel_ts")
OUT_DIR = os.environ.get("RESULTS_DIR", "output")
SHIFT_TR = 3
TR = 1.5
WIN = {"sherlock": 10, "filmfest": 6}
FILMFEST_15 = ["sub-%02d" % i for i in [1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]]
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
BASE = ["shared_var", "own_var", "snr", "beta", "group_var", "self_persist", "input_drive", "own_ac1"]
EPS = 1e-6


def fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def load_runs(ds, sub, runs):
    out = {}
    tag = "_crop" if ds == "sherlock" else ""
    for run in runs:
        f = os.path.join(PARCEL_DIR, ds, sub, f"{sub}_{run}{tag}_parcels216.tsv")
        if os.path.exists(f):
            ts = pd.read_csv(f, sep="\t").values.astype(float)
            out[run] = (ts - np.nanmean(ts, 0)) / np.nanstd(ts, 0)
    return out


def window_measures(X, G):
    Xc = X - X.mean(0)
    Gc = G - G.mean(0)
    gv = (Gc ** 2).mean(0)
    beta = (Xc * Gc).mean(0) / np.maximum(gv, EPS)
    fit = beta * Gc
    E = Xc - fit
    sv = (fit ** 2).mean(0)
    ov = (E ** 2).mean(0)
    e0, e1 = E[:-1], E[1:]
    num = (e0 * e1).sum(0)
    den = np.sqrt((e0 ** 2).sum(0) * (e1 ** 2).sum(0))
    ac1 = fz(num / np.maximum(den, EPS))
    return dict(shared_var=np.log(sv + EPS), own_var=np.log(ov + EPS), snr=np.log(sv + EPS) - np.log(ov + EPS),
                beta=beta, group_var=np.log(gv + EPS), own_ac1=ac1)


def dynamics(X, G):
    Xc = X - X.mean(0)
    Gc = G - G.mean(0)
    y = Xc[1:].ravel()
    D = np.column_stack([Xc[:-1].ravel(), Gc[1:].ravel(), Gc[:-1].ravel()])
    if len(y) < 8:
        return np.nan, np.nan
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    return coef[0], coef[1]


def run_timescale(I):
    T, R = I.shape
    out = np.full(R, np.nan)
    maxlag = min(40, T // 4)
    Ic = I - I.mean(0)
    var = (Ic ** 2).sum(0)
    for r in range(R):
        if var[r] <= 0:
            continue
        acf = [(Ic[:-k, r] * Ic[k:, r]).sum() / var[r] for k in range(1, maxlag)]
        s = 0.0
        for v in acf:
            if v <= 0:
                break
            s += v
        out[r] = s * TR
    return out


def measures(ds):
    N = WIN[ds]
    ev = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    lab = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    cortex = np.where(lab["network"].values != "Subcortex")[0]
    net = lab["network"].values[cortex]
    subs = sorted(d for d in os.listdir(os.path.join(PARCEL_DIR, ds)) if d.startswith("sub-"))
    if ds == "filmfest":
        subs = [s for s in subs if s in FILMFEST_15]
    runs = list(dict.fromkeys(ev.run))
    data = {s: load_runs(ds, s, runs) for s in subs}
    print(f"{ds}: {len(subs)} subjects, {len(ev)} events, window {N} TRs", flush=True)

    ts_all = []
    for run in runs:
        have = [s for s in subs if run in data[s]]
        if len(have) < 3:
            continue
        T = min(len(data[s][run]) for s in have)
        M = {s: np.nan_to_num(data[s][run][:T][:, cortex]) for s in have}
        tot = sum(M.values())
        for s in have:
            G = (tot - M[s]) / (len(have) - 1)
            beta = (M[s] * G).sum(0) / np.maximum((G ** 2).sum(0), EPS)
            ts_all.append(run_timescale(M[s] - beta * G))
    roi_ts = np.nanmean(np.array(ts_all), 0)

    rows, roi_ac1 = [], []
    for _, e in ev.iterrows():
        a, b = int(e.start_tr) + SHIFT_TR, int(e.end_tr) + SHIFT_TR + 1
        have = [s for s in subs if e.run in data[s]]
        if len(have) < 3:
            continue
        T = min(len(data[s][e.run]) for s in have)
        if b > T or b - a < max(5, N):
            continue
        blocks = [(i, i + N) for i in range(0, b - a - N + 1, N)]
        seg = {s: np.nan_to_num(data[s][e.run][a:b][:, cortex]) for s in have}
        total = sum(seg.values())
        for s in have:
            X = seg[s]
            G = (total - X) / (len(have) - 1)
            per = {k: [] for k in ["shared_var", "own_var", "snr", "beta", "group_var", "own_ac1"]}
            dyn = {n: [] for n in ["all"] + NETS}
            for i, j in blocks:
                wm = window_measures(X[i:j], G[i:j])
                for k in per:
                    per[k].append(wm[k])
                dyn["all"].append(dynamics(X[i:j], G[i:j]))
                for n in NETS:
                    m = net == n
                    dyn[n].append(dynamics(X[i:j][:, m], G[i:j][:, m]))
            r = {"sub": s, "event": e.event, "n_tr": b - a, "n_windows": len(blocks)}
            for k, v in per.items():
                roi = np.nanmean(np.array(v), 0)
                r[k] = np.nanmean(roi)
                for n in NETS:
                    r[f"{k}_{n}"] = np.nanmean(roi[net == n])
                if k == "own_ac1":
                    roi_ac1.append(roi)
            for n in ["all"] + NETS:
                A = np.array(dyn[n])
                suf = "" if n == "all" else f"_{n}"
                r[f"self_persist{suf}"] = np.nanmean(A[:, 0])
                r[f"input_drive{suf}"] = np.nanmean(A[:, 1])
            rows.append(r)
    D = pd.DataFrame(rows)
    D, A = add_arousal(ds, D, ev)
    keep = D["A"].notna().values
    np.savez_compressed(os.path.join(OUT_DIR, f"gain_roi_ac1_{ds}.npz"), ac1=np.array(roi_ac1)[keep],
                        sub=D["sub"].values[keep], event=D["event"].values[keep], roi=cortex, roi_timescale=roi_ts)
    D = D[keep].reset_index(drop=True)
    D.to_csv(os.path.join(OUT_DIR, f"gain_{ds}.tsv"), sep="\t", index=False, float_format="%.5f")
    print(f"  saved gain_{ds}.tsv {D.shape}", flush=True)
    return D, np.array(roi_ac1)[keep], roi_ts, lab.iloc[cortex].reset_index(drop=True)


def add_arousal(ds, D, ev):
    rc = pd.read_csv(os.path.join(OUT_DIR, f"recall_{ds}.tsv"), sep="\t")
    D = D.merge(rc[["sub", "event", "recall_fidelity"]], on=["sub", "event"], how="left")
    if ds == "sherlock":
        D = D.merge(ev[["event", "arousal_behav", "arousal_llm"]], on="event")
        D["A"] = D["arousal_behav"]
    else:
        cp = pd.read_csv(os.path.join(OUT_DIR, "cpm_events_filmfest.tsv"), sep="\t")
        for m in FAIR:
            cp[m] = cp.groupby("sub")[m].transform(lambda v: (v - v.mean()) / v.std())
        cp["ind"] = cp[FAIR].mean(1)
        s, n = cp.groupby("event")["ind"].transform("sum"), cp.groupby("event")["ind"].transform("count")
        cp["fair3_grp"] = (s - cp["ind"]) / (n - 1)
        D = D.merge(cp[["sub", "event", "fair3_grp"]], on=["sub", "event"], how="left")
        D["A"] = D["fair3_grp"]
    return D, "A"


def mixed(d, y, xs):
    import statsmodels.formula.api as smf
    d = d[[y] + xs + ["sub"]].dropna().copy()
    for c in [y] + xs:
        sd = d[c].std()
        d[c] = (d[c] - d[c].mean()) / (sd if sd > 0 else 1)
    form = f"{y} ~ " + " + ".join(xs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = smf.mixedlm(form, d, groups=d["sub"]).fit(reml=True)
        except (np.linalg.LinAlgError, ValueError):
            f = smf.ols(form + " + C(sub)", d).fit()
    return {x: (f.params[x], f.bse[x], f.pvalues[x]) for x in xs}, len(d)


def within_slope(y, x, length, sub):
    df = pd.DataFrame({"y": y, "x": x, "L": length, "s": sub}).dropna()
    for c in ["y", "x", "L"]:
        df[c] = (df[c] - df[c].mean()) / df[c].std()
        df[c] = df[c] - df.groupby("s")[c].transform("mean")
    Xm = df[["x", "L"]].values
    coef, *_ = np.linalg.lstsq(Xm, df["y"].values, rcond=None)
    return coef[0]


def main():
    dsets = sys.argv[1:] or ["sherlock", "filmfest"]
    out = []
    rng = np.random.default_rng(23)

    def add(ds, arousal, model, term, res, n, extra=None):
        b, se, p = res[term]
        row = dict(dataset=ds, arousal=arousal, model=model, term=term, beta=round(b, 4),
                   lo=round(b - 1.96 * se, 4), hi=round(b + 1.96 * se, 4), p=float(f"{p:.2g}"), n=n)
        if extra:
            row.update(extra)
        out.append(row)

    for ds in dsets:
        D, AC1, roi_ts, lab = measures(ds)
        D["length"] = D["n_tr"]
        arousals = [("A", "arousal_behav" if ds == "sherlock" else "fair3_grp")]
        if ds == "sherlock":
            arousals.append(("arousal_llm", "arousal_llm"))
        print(f"\n  {ds}: correlations between whole-cortex measures and ISC-like snr:")
        print(D[BASE].corr().round(2).to_string(), flush=True)
        for col, name in arousals:
            for m in BASE + [f"{k}_{n}" for k in BASE for n in NETS]:
                res, n = mixed(D, m, [col, "length"])
                add(ds, name, f"{m} ~ arousal + length", col, res, n)
            if name == "arousal_llm":
                continue
            for m in BASE:
                ra, _ = mixed(D, m, [col, "length"])
                rb, n = mixed(D, "recall_fidelity", [col, m, "length"])
                a_, sa = ra[col][0], ra[col][1]
                b_, sb = rb[m][0], rb[m][1]
                ab = rng.normal(a_, sa, 20000) * rng.normal(b_, sb, 20000)
                add(ds, name, f"recall ~ arousal + {m} + length", m, rb, n,
                    dict(indirect=round(float(np.median(ab)), 4), ind_lo=round(float(np.percentile(ab, 2.5)), 4),
                         ind_hi=round(float(np.percentile(ab, 97.5)), 4),
                         ind_p_gt0=round(float((ab > 0).mean()), 3)))
        eff = np.array([within_slope(AC1[:, r], D["A"].values, D["length"].values, D["sub"].values)
                        for r in range(AC1.shape[1])])
        T = pd.DataFrame({"roi": lab["name"] if "name" in lab else np.arange(len(eff)),
                          "network": lab["network"], "timescale_s": roi_ts, "arousal_effect_ac1": eff})
        T.to_csv(os.path.join(OUT_DIR, f"gain_timescale_{ds}.tsv"), sep="\t", index=False, float_format="%.5f")
        ok = np.isfinite(T.timescale_s) & np.isfinite(T.arousal_effect_ac1)
        r_obs = np.corrcoef(T.timescale_s[ok], T.arousal_effect_ac1[ok])[0, 1]
        null = [np.corrcoef(rng.permutation(T.timescale_s[ok].values), T.arousal_effect_ac1[ok])[0, 1]
                for _ in range(5000)]
        p_perm = (1 + np.sum(np.abs(null) >= abs(r_obs))) / 5001
        out.append(dict(dataset=ds, arousal="A", model="ROI arousal effect on own_ac1 vs whole-run timescale",
                        term="r (ROIs)", beta=round(r_obs, 4), p=round(p_perm, 4), n=int(ok.sum())))
        print(f"\n  {ds}: timescale per network (s) and mean arousal effect on own_ac1:")
        print(T.groupby("network")[["timescale_s", "arousal_effect_ac1"]].mean().round(3).to_string())
        print(f"  r(timescale, arousal effect) over ROIs = {r_obs:.3f}, permutation p = {p_perm:.4f}"
              " (ROIs are not independent; a spin test would be stricter)", flush=True)

    R = pd.DataFrame(out)
    R.to_csv(os.path.join(OUT_DIR, "gain_models.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    show = R[~R.model.str.contains("_Vis|_SomMot|_DorsAttn|_SalVentAttn|_Limbic|_Cont|_Default")]
    print("\nMixed models, whole cortex (z-scored, random intercept per subject, event length controlled):")
    print(show.to_string(index=False))
    print("\nNetwork-level models are in gain_models.tsv. Saved gain_models.tsv")


if __name__ == "__main__":
    sys.exit(main())
