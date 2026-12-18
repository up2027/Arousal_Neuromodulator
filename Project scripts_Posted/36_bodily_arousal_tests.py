#!/usr/bin/env python3
# Shared and individual bodily arousal and the window measures.
# Input:
#   output/parcel_ts/nndbteens, emofilm (34)
#   output/physio/ (35)
#   data/openneuro/ds004872_emofilm_annot (33)
# Output: output/measured_arousal/windows_<dataset>.tsv, models_measured_<dataset>.tsv, cpm_physio_*.tsv
# Run:    python3 36_bodily_arousal_tests.py teens|emofilm


import importlib
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pg = importlib.import_module("28_window_measures")
pc = importlib.import_module("14_decoded_arousal")

ROOT = "data"
PARCEL = os.path.join("output", "parcel_ts")
PHYS = os.path.join("output", "physio")
OUT = os.path.join("output", "measured_arousal")
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
MEAS = ["isc", "shared_var", "own_var", "snr", "beta", "own_ac1", "self_persist", "input_drive"]
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
CONF = {
    "teens": dict(name="nndbteens", tr=1.5, shift=3, win=10,
                  arousal=["pupil", "hr"], cov={"pupil": ["gaze_x", "gaze_y", "blink_frac", "fd"], "hr": ["fd"]}),
    "emofilm": dict(name="emofilm", tr=1.3, shift=3, win=12,
                    arousal=["eda_phasic", "scr_count", "eda_tonic", "hr"], cov={}),
}
EDA_MIN_SD, EDA_MIN_SCR = 0.02, 2
EDA_DROPPED = []
QC, QC_DROPPED = {}, []
PHYS_LEN_TOL = 30.0
HR_MIN_OK, HR_RANGE = 0.8, (40.0, 120.0)
NO_FD = False
ANNOT = os.path.join(ROOT, "openneuro", "ds004872_emofilm_annot", "derivatives")


def zs(x):
    sd = np.nanstd(x, 0)
    return (x - np.nanmean(x, 0)) / np.where(sd > 0, sd, 1)


def shift_up(x, k):
    return np.vstack([x[k:], np.full((k,) + x.shape[1:], np.nan)]) if k > 0 else x


def load_teens(subs):
    cf = CONF["teens"]
    pdir, hdir = os.path.join(PARCEL, "nndbteens"), os.path.join(PHYS, "nndbteens")
    subs = subs or sorted(d for d in os.listdir(pdir) if d.startswith("sub-"))
    raw = {}
    for s in subs:
        rf = os.path.join(pdir, s, f"{s}_runs.tsv")
        if not os.path.exists(rf):
            continue
        rt = pd.read_csv(rf, sep="\t")
        dup = rt["run"].value_counts()
        for _, r in rt.iterrows():
            if int(r["acq_part"]) != 0:
                continue
            tag = r["run"]
            if dup[tag] > 1:
                print(f"  {s} {tag}: split by a pause, left out")
                continue
            b = os.path.join(pdir, s, f"{s}_{tag}_parcels216.tsv")
            g = os.path.join(pdir, s, f"{s}_{tag}_ga208.tsv")
            h = os.path.join(hdir, s, f"{s}_{tag}_physio_tr.tsv")
            if not (os.path.exists(b) and os.path.exists(h)):
                continue
            ph = pd.read_csv(h, sep="\t")
            ff = os.path.join(pdir, s, f"{s}_{tag}_fd.tsv")
            if os.path.exists(ff):
                fdv = pd.read_csv(ff, sep="\t")["fd"].values.astype(float)
                if len(fdv) == len(ph):
                    ph["fd"] = shift_up(fdv[:, None], cf["shift"])[:, 0]
            raw.setdefault(tag, {})[s] = dict(brain=pd.read_csv(b, sep="\t").values.astype(float),
                                              ga=pd.read_csv(g, sep="\t").values.astype(float) if os.path.exists(g) else None,
                                              phys=ph, drop=int(r["dropped_trs"]))
    out, align = {}, []
    for tag, D in raw.items():
        slopes, v0 = [], []
        for s, d in D.items():
            f = d["phys"].get("movie_frame")
            if f is None or f.notna().sum() < 100:
                continue
            ok = f.notna().values
            a, b0 = np.polyfit(d["phys"]["tr"].values[ok] + 0.5, f.values[ok], 1)
            slopes.append(a)
            v0.append(d["drop"] - b0 / a)
        if not slopes:
            print(f"  {tag}: no movie frames in any viewer, cannot align; skipped")
            continue
        fpt, V0 = np.median(slopes), np.median(v0)
        grid = {}
        for s, d in D.items():
            n = len(d["brain"])
            f = d["phys"]["movie_frame"].values if "movie_frame" in d["phys"] else np.full(n, np.nan)
            if np.isfinite(f).sum() >= 100:
                m = np.round(f / fpt - 0.5)
                src = "frames"
            else:
                m = np.arange(n) + d["drop"] - np.round(V0)
                src = "median start"
            grid[s] = (m, d)
            align.append(dict(run=tag, sub=s, source=src, first_movie_tr=np.nanmin(m)))
        M = int(np.nanmax([np.nanmax(m) for m, _ in grid.values()])) + 1
        out[tag] = {}
        for s, (m, d) in grid.items():
            B = shift_up(zs(d["brain"]), cf["shift"])
            Gm = shift_up(d["ga"], cf["shift"]) if d["ga"] is not None else None
            ok = np.isfinite(m) & (m >= 0)
            mi = m[ok].astype(int)
            _, first = np.unique(mi, return_index=True)
            idx, mi = np.where(ok)[0][first], mi[first]
            b = np.full((M, B.shape[1]), np.nan)
            b[mi] = B[idx]
            gg = None
            if Gm is not None:
                gg = np.full((M, Gm.shape[1]), np.nan)
                gg[mi] = Gm[idx]
            ph = pd.DataFrame(np.nan, index=np.arange(M), columns=d["phys"].columns)
            ph.iloc[mi] = d["phys"].iloc[idx].values
            out[tag][s] = (b, gg, ph)
        print(f"  {tag}: {len(grid)} viewers, {M} movie TRs, {fpt:.2f} frames/TR, movie start volume {V0:.1f}")
    return out, pd.DataFrame(align)


def load_emo(subs):
    cf = CONF["emofilm"]
    pdir, hdir = os.path.join(PARCEL, "emofilm"), os.path.join(PHYS, "emofilm")
    subs = subs or sorted(d for d in os.listdir(pdir) if d.startswith("sub-S"))
    raw = {}
    for s in subs:
        rf = os.path.join(pdir, s, f"{s}_runs.tsv")
        if not os.path.exists(rf):
            continue
        for _, r in pd.read_csv(rf, sep="\t").iterrows():
            film = r["run"]
            b = os.path.join(pdir, s, f"{s}_{film}_parcels216.tsv")
            g = os.path.join(pdir, s, f"{s}_{film}_ga208.tsv")
            h = os.path.join(hdir, s, f"{s}_{film}_physio_tr.tsv")
            if not (os.path.exists(b) and os.path.exists(h)) or int(r["film_first_tr"]) < 0:
                continue
            raw.setdefault(film, {})[s] = (pd.read_csv(b, sep="\t").values.astype(float),
                                           pd.read_csv(g, sep="\t").values.astype(float) if os.path.exists(g) else None,
                                           pd.read_csv(h, sep="\t"), int(r["film_first_tr"]), int(r["film_n_tr"]))
    out = {}
    for film, D in raw.items():
        L = min(min(v[4] for v in D.values()),
                min(len(v[0]) - v[3] - cf["shift"] for v in D.values()))
        out[film] = {}
        for s, (B, G, ph, f0, fn) in D.items():
            B = shift_up(zs(B), cf["shift"])[f0:f0 + L]
            G = shift_up(G, cf["shift"])[f0:f0 + L] if G is not None else None
            out[film][s] = (B, G, ph.iloc[f0:f0 + L].reset_index(drop=True))
        print(f"  {film}: {len(D)} viewers, {L} film TRs")
    return out, None


def rated_intensity(film, L, tr):
    f = os.path.join(ANNOT, f"Annot_{film}_stim.tsv.gz")
    if not os.path.exists(f):
        return None
    js = pd.read_json(f.replace(".tsv.gz", ".json"), typ="series")
    a = pd.read_csv(f, sep="\t", header=None, compression="gzip")
    a.columns = list(js["Columns"])[:a.shape[1]]
    if "IntenseEmotion" not in a:
        return None
    t = np.arange(len(a)) / float(js["SamplingFrequency"])
    return np.interp(np.arange(L) * tr + tr / 2, t, a["IntenseEmotion"].values, left=np.nan, right=np.nan)


def window_table(ds, data):
    cf = CONF[ds]
    lab = pd.read_csv(os.path.join(PARCEL, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    cortex = np.where(lab["network"].values != "Subcortex")[0]
    net = lab["network"].values[cortex]
    W = cf["win"]
    rows = []
    for run, D in data.items():
        subs = sorted(D)
        T = min(len(D[s][0]) for s in subs)
        Z = {}
        for s in subs:
            ph = D[s][2].iloc[:T].copy()
            q = QC.get((s, str(run)))
            if q is not None:
                bad_len = abs(q["physio_s"] - q["n_tr"] * cf["tr"]) > PHYS_LEN_TOL
                bad_hr = not (q.get("hr_beats_ok", 1) >= HR_MIN_OK and HR_RANGE[0] <= q.get("hr_mean", 70) <= HR_RANGE[1])
                if bad_len:
                    for c in cf["arousal"]:
                        if c in ph:
                            ph[c] = np.nan
                    QC_DROPPED.append((run, s, "physio length does not match scan"))
                elif bad_hr and "hr" in ph:
                    ph["hr"] = np.nan
                    QC_DROPPED.append((run, s, "heart rate unreliable"))
            if "eda" in ph:
                n_scr = np.nansum(ph["scr_count"].values) if "scr_count" in ph else 0
                if not (np.nanstd(ph["eda"].values) >= EDA_MIN_SD and n_scr >= EDA_MIN_SCR):
                    ph[["eda_phasic", "scr_count", "eda_tonic"]] = np.nan
                    EDA_DROPPED.append((run, s))
            if "pupil" in ph:
                ph.loc[ph.get("pupil_valid", pd.Series(1, index=ph.index)) < 0.5, "pupil"] = np.nan
            for c in cf["arousal"]:
                if c in ph:
                    ph[c] = (ph[c] - ph[c].mean()) / (ph[c].std() or 1)
            Z[s] = ph
        rated = rated_intensity(run, T, cf["tr"]) if ds == "emofilm" else None
        for w0 in range(0, T - W + 1, W):
            sl = slice(w0, w0 + W)
            Xs = {s: D[s][0][sl][:, cortex] for s in subs}
            full = [s for s in subs if np.isfinite(Xs[s]).all()]
            if len(full) < 5:
                continue
            tot = sum(Xs[s] for s in full)
            for s in full:
                X = Xs[s]
                G = (tot - X) / (len(full) - 1)
                wm = pg.window_measures(X, G)
                Xc, Gc = X - X.mean(0), G - G.mean(0)
                r = (Xc * Gc).sum(0) / np.sqrt((Xc ** 2).sum(0) * (Gc ** 2).sum(0) + pg.EPS)
                wm["isc"] = pg.fz(r)
                row = dict(run=run, window=w0 // W, win_id=f"{run}_{w0 // W}", sub=s, n_others=len(full) - 1)
                for k in ["isc", "shared_var", "own_var", "snr", "beta", "own_ac1"]:
                    row[k] = np.nanmean(wm[k])
                    for n in NETS:
                        row[f"{k}_{n}"] = np.nanmean(wm[k][net == n])
                a, c = pg.dynamics(X, G)
                row["self_persist"], row["input_drive"] = a, c
                for n in NETS:
                    m = net == n
                    a, c = pg.dynamics(X[:, m], G[:, m])
                    row[f"self_persist_{n}"], row[f"input_drive_{n}"] = a, c
                ph = Z[s].iloc[sl]
                for c in cf["arousal"] + sum(cf["cov"].values(), []):
                    if c in ph:
                        v = ph[c].values.astype(float)
                        row[c] = np.nanmean(v) if np.isfinite(v).mean() >= 0.5 else np.nan
                if rated is not None:
                    row["rated_intensity"] = np.nanmean(rated[sl])
                rows.append(row)
    Wt = pd.DataFrame(rows)
    for c in CONF[ds]["arousal"]:
        if c in Wt:
            g = Wt.groupby("win_id")[c]
            sm, n = g.transform("sum"), g.transform("count")
            Wt[f"{c}_others"] = (sm - Wt[c].fillna(0)) / (n - Wt[c].notna().astype(int))
    return Wt


def demean(df, cols, groups, iters=1):
    d = df[cols].copy()
    for _ in range(iters):
        for g in groups:
            d = d - d.groupby(df[g]).transform("mean")
    return d


def ols_cluster(y, X, cl):
    import statsmodels.api as sm
    m = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit(cov_type="cluster", cov_kwds={"groups": cl})
    return np.asarray(m.params)[1], np.asarray(m.bse)[1], np.asarray(m.pvalues)[1]


def fdr(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def models(ds, Wt):
    cf = CONF[ds]
    Wt = Wt.copy()
    Wt["subrun"] = Wt["sub"] + "_" + Wt["run"].astype(str)
    rows = []
    avars = [a for a in cf["arousal"] if a in Wt]
    specs = [(a, "M1_within_person") for a in avars] + [(a, "M2_idiosyncratic") for a in avars] + \
            [(f"{a}_others", "M3_shared") for a in avars]
    if "rated_intensity" in Wt:
        specs.append(("rated_intensity", "M3_shared"))
    for x, model in specs:
        base = x.replace("_others", "")
        covs = [c for c in cf["cov"].get(base, []) if c in Wt and not (NO_FD and c == "fd")]
        for meas in MEAS:
            res = []
            for n in ["cortex"] + NETS:
                y = meas if n == "cortex" else f"{meas}_{n}"
                cols = [y, x] + covs
                d = Wt[cols + ["sub", "subrun", "win_id"]].dropna()
                if len(d) < 50 or d["sub"].nunique() < 5:
                    continue
                if model == "M2_idiosyncratic":
                    dm = demean(d, cols, ["subrun", "win_id"], iters=10)
                else:
                    dm = demean(d, cols, ["subrun"])
                sd = dm.std()
                if sd[y] == 0 or sd[x] == 0:
                    continue
                cv = [c for c in covs if sd[c] > 0]
                dm = (dm - dm.mean()) / sd.replace(0, 1)
                b, se, p = ols_cluster(dm[y].values, dm[[x] + cv].values, d["sub"].values)
                res.append(dict(dataset=cf["name"], arousal=base, model=model, measure=meas, network=n,
                                beta=b, se=se, p=p, n=len(d), n_sub=d["sub"].nunique()))
            if res:
                q = fdr([r["p"] for r in res])
                for r, qq in zip(res, q):
                    r["q_fdr"] = qq
                rows += res
    return pd.DataFrame(rows)


def cpm_check(ds, data, nperm=10000):
    cf = CONF[ds]
    W = pc.get_repo()
    W = {m: W[m] for m in FAIR}
    iu = np.triu_indices(pc.NROI, 1)
    wts, c = pc.gaussian_weights(cf["tr"])
    rows = []
    for run, D in data.items():
        subs = [s for s in sorted(D) if D[s][1] is not None]
        if len(subs) < 3:
            continue
        T = min(len(D[s][1]) for s in subs)
        A, P = {}, {}
        for s in subs:
            g = D[s][1][:T]
            ok = np.isfinite(g).all(1)
            tc = {m: np.full(T, np.nan) for m in W}
            if ok.sum() > 100:
                cl = pc.clean(g, gsr=True)
                tc = pc.sliding_arousal(cl, cf["tr"], W, iu)
            z = [(tc[m] - np.nanmean(tc[m])) / (np.nanstd(tc[m]) or 1) for m in FAIR]
            tc["fair3"] = np.nanmean(np.vstack(z), 0)
            A[s] = tc
            ph = D[s][2].iloc[:T]
            P[s] = {}
            for v in cf["arousal"]:
                if v in ph:
                    x = ph[v].values.astype(float)
                    sm = np.convolve(np.nan_to_num(x), wts, "same") / np.convolve(np.isfinite(x).astype(float), wts, "same")
                    sm[np.convolve(np.isfinite(x).astype(float), wts, "same") < 0.5] = np.nan
                    P[s][v] = sm
        for v in cf["arousal"]:
            for m in FAIR + ["fair3"]:
                Am = np.nanmean(np.vstack([A[s][m] for s in subs]), 0)
                Pm = np.nanmean(np.vstack([P[s][v] for s in subs if v in P[s]]), 0) if any(v in P[s] for s in subs) else None
                for s in subs:
                    if v not in P[s]:
                        continue
                    a, p_ = A[s][m], P[s][v]
                    ok = np.isfinite(a) & np.isfinite(p_)
                    if ok.sum() < 50:
                        continue
                    r = np.corrcoef(a[ok], p_[ok])[0, 1]
                    ai, pi = a - Am, p_ - Pm
                    ok2 = np.isfinite(ai) & np.isfinite(pi)
                    ri = np.corrcoef(ai[ok2], pi[ok2])[0, 1] if ok2.sum() >= 50 else np.nan
                    rows.append(dict(dataset=cf["name"], run=run, sub=s, physio=v, cpm=m, r=r, r_idio=ri, n_tr=int(ok.sum())))
    R = pd.DataFrame(rows)
    if R.empty:
        return R, R
    rng = np.random.default_rng(31)
    summ = []
    for (v, m), d in R.groupby(["physio", "cpm"]):
        for col in ["r", "r_idio"]:
            x = pg.fz(d.groupby("sub")[col].mean().dropna().values)
            if len(x) < 3:
                continue
            obs = x.mean()
            flips = rng.choice([-1, 1], size=(nperm, len(x)))
            pp = (np.abs((flips * x).mean(1)) >= abs(obs)).mean()
            summ.append(dict(dataset=cf["name"], physio=v, cpm=m, measure=col, mean_z=obs,
                             t=obs / (x.std(ddof=1) / np.sqrt(len(x))), p_perm=pp, n_sub=len(x)))
    return R, pd.DataFrame(summ)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["teens", "emofilm"])
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--skip-cpm", action="store_true")
    ap.add_argument("--no-fd", action="store_true", help="no head-motion covariate")
    a = ap.parse_args()
    global NO_FD
    NO_FD = a.no_fd
    os.makedirs(OUT, exist_ok=True)
    name = CONF[a.dataset]["name"]
    print(f"Loading {name} ...", flush=True)
    data, align = (load_teens if a.dataset == "teens" else load_emo)(a.subjects)
    if align is not None and len(align):
        align.to_csv(os.path.join(OUT, f"alignment_{name}.tsv"), sep="\t", index=False)
    sf = os.path.join(PHYS, name, "physio_summary.tsv")
    if os.path.exists(sf):
        for _, r in pd.read_csv(sf, sep="\t").iterrows():
            q = {k: float(r[k]) for k in ["physio_s", "n_tr", "hr_beats_ok", "hr_mean"] if k in r and pd.notna(r[k])}
            if a.dataset == "teens":
                q.pop("physio_s", None)
            if "physio_s" not in q:
                q["physio_s"] = q.get("n_tr", 0) * CONF[a.dataset]["tr"]
            QC[(r["sub"], str(r["run"]))] = q
    Wt = window_table(a.dataset, data)
    if QC_DROPPED:
        print(f"  physiology QC dropped {len(QC_DROPPED)} viewer x run: " +
              "; ".join(f"{s} {r} ({w})" for r, s, w in QC_DROPPED))
        pd.DataFrame(QC_DROPPED, columns=["run", "sub", "reason"]).to_csv(
            os.path.join(OUT, f"physio_qc_dropped_{name}.tsv"), sep="\t", index=False)
    Wt.to_csv(os.path.join(OUT, f"windows_{name}.tsv"), sep="\t", index=False, float_format="%.5f")
    print(f"  windows: {len(Wt)} rows, {Wt['sub'].nunique()} viewers", flush=True)
    if EDA_DROPPED:
        print(f"  EDA dropped (sd < {EDA_MIN_SD} uS or < {EDA_MIN_SCR} responses in the film) for "
              f"{len(EDA_DROPPED)} viewer x film runs: " + ", ".join(f"{s} {r}" for r, s in EDA_DROPPED))
        pd.DataFrame(EDA_DROPPED, columns=["run", "sub"]).to_csv(
            os.path.join(OUT, f"eda_dropped_{name}.tsv"), sep="\t", index=False)
    M = models(a.dataset, Wt)
    tagfd = "_nofd" if (NO_FD and a.dataset == "teens") else ""
    M.to_csv(os.path.join(OUT, f"models_measured_{name}{tagfd}.tsv"), sep="\t", index=False, float_format="%.5g")
    show = M[M.network == "cortex"][["arousal", "model", "measure", "beta", "p", "n_sub"]]
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print("\nCortex-level effects (z units):")
        print(show.round(4).to_string(index=False))
    if not a.skip_cpm:
        print("\nDecoded (CPM) arousal vs measured arousal ...", flush=True)
        R, S = cpm_check(a.dataset, data)
        R.to_csv(os.path.join(OUT, f"cpm_physio_{name}.tsv"), sep="\t", index=False, float_format="%.5f")
        S.to_csv(os.path.join(OUT, f"cpm_physio_summary_{name}.tsv"), sep="\t", index=False, float_format="%.5g")
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(S.round(4).to_string(index=False))
    print("done:", OUT)


if __name__ == "__main__":
    sys.exit(main())
