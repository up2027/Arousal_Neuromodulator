#!/usr/bin/env python3
# Shared and idiosyncratic parts of each viewer's encoding pattern and their reinstatement during recall.
# Input:  output/afni_preproc/ (01, movie + recall runs), output/events_, recall_, mechanisms_<dataset>.tsv,
#         output/cpm_events_filmfest.tsv, recall timing as in 30_recall_reinstatement.py
# Output: output/idio_reinstatement/ patterns_<dataset>.pkl, idio_rs_<dataset>.tsv, idio_rs_T1_<dataset>.tsv,
#         idio_rs_models_<dataset>.tsv
# Run:    python3 68_idio_reinstatement.py mock   (recovery check on simulated data)
#         python3 68_idio_reinstatement.py sherlock | filmfest;
#         python3 68_idio_reinstatement.py models <dataset>



import argparse
import importlib
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
prr = importlib.import_module("30_recall_reinstatement")

OUT = os.path.join(prr.OUT_DIR, "idio_reinstatement")
MAIN_MASKS = ["cortex", "parcels", "Default", "SalVentAttn", "Cont", "Vis"]


def fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def resid(y, g):
    out = np.full_like(y, np.nan, dtype=float)
    ok = np.isfinite(y) & np.isfinite(g)
    if ok.sum() < 10:
        return out
    X = np.column_stack([np.ones(ok.sum()), g[ok]])
    beta, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    out[ok] = y[ok] - X @ beta
    return out


# ------------------------------ measures -------------------------------------
def measures(P, max_other=40):
    subs = list(P)
    keys = [(s, e) for s in subs for e in P[s]["recall"] if e in P[s]["movie"]]
    if not keys:
        return pd.DataFrame()
    masks = list(P[keys[0][0]]["recall"][keys[0][1]])
    rows = {key: {"sub": key[0], "event": key[1], "recall_len": P[key[0]]["rlen"][key[1]]} for key in keys}
    for k in masks:
        cache = {}                                        # (viewer, event) -> (G, idio), shared across viewers

        def split(v, ev):
            key = (v, ev)
            if key not in cache:
                oth = [o for o in subs if o != v and ev in P[o]["movie"]]
                if len(oth) < 2 or ev not in P[v]["movie"]:
                    cache[key] = (None, None)
                else:
                    G = np.nanmean([P[o]["movie"][ev][k] for o in oth], 0).astype(np.float32)
                    cache[key] = (G, resid(P[v]["movie"][ev][k], G).astype(np.float32))
            return cache[key]

        for s, e in keys:
            row = rows[(s, e)]
            r = P[s]["recall"][e][k]
            G, idio = split(s, e)
            if G is None:
                continue
            mis = [e2 for e2 in P[s]["movie"] if e2 != e][:max_other]
            sp = [split(s, e2) for e2 in mis]
            sh_x = np.nanmean([fz(corr(r, g2)) for g2, _ in sp if g2 is not None])
            id_x = np.nanmean([fz(corr(r, i2)) for _, i2 in sp if i2 is not None])
            own_idio = fz(corr(r, idio))
            row[f"shared_rs_{k}"] = fz(corr(r, G)) - sh_x
            row[f"idio_rs_{k}"] = own_idio - id_x
            oth_v = [o for o in subs if o != s and e in P[o]["movie"]][:max_other]
            oi = [split(o, e)[1] for o in oth_v]
            row[f"idio_self_{k}"] = own_idio - np.nanmean([fz(corr(r, x)) for x in oi if x is not None])
            rec_o = [o for o in subs if o != s and e in P[o]["recall"]]
            if len(rec_o) >= 3:
                Gr = np.nanmean([P[o]["recall"][e][k] for o in rec_o], 0)
                ri = resid(r, Gr)
                row[f"idio_idio_{k}"] = fz(corr(ri, idio)) - np.nanmean(
                    [fz(corr(ri, i2)) for _, i2 in sp if i2 is not None])
        print(f"  measures done: {k}", flush=True)
        del cache
    return pd.DataFrame(list(rows.values()))


# ------------------------------ statistics -----------------------------------
def zs(v):
    sd = v.std()
    return (v - v.mean()) / (sd if sd > 0 else 1)


def twoway_center(d, col):
    x = d[col].to_numpy(float).copy()
    si = pd.factorize(d["sub"])[0]
    ei = pd.factorize(d["event"])[0]
    ns, ne = si.max() + 1, ei.max() + 1
    cs, ce = np.bincount(si, minlength=ns), np.bincount(ei, minlength=ne)
    for _ in range(20):                                   # alternating projections (unbalanced panel)
        x = x - (np.bincount(si, x, ns) / cs)[si]
        x = x - (np.bincount(ei, x, ne) / ce)[ei]
    return pd.Series(x, index=d.index)


def ols2(d, y, xs):
    import statsmodels.api as sm
    X = sm.add_constant(d[xs])
    g = np.column_stack([pd.factorize(d["sub"])[0], pd.factorize(d["event"])[0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = sm.OLS(d[y], X).fit(cov_type="cluster", cov_kwds={"groups": g})
    return f


def signflip(v, n=10000, seed=74):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    obs = v.mean()
    null = (rng.choice([-1, 1], (n, len(v))) * v).mean(1)
    return obs, float((np.abs(null) >= abs(obs)).mean())


def models(ds, D, nboot=1000, boot_masks=("cortex", "parcels")):
    from scipy import stats
    import statsmodels.formula.api as smf
    rng = np.random.default_rng(74)
    masks = sorted({c.split("_", 2)[2] for c in D.columns if c.startswith("idio_rs_")})
    T1, R = [], []
    for k in masks:
        for m in ["idio_rs", "idio_self", "idio_idio", "shared_rs"]:
            c = f"{m}_{k}"
            if c not in D:
                continue
            v = D.groupby("sub")[c].mean().dropna()
            if len(v) < 5:
                continue
            t, p = stats.ttest_1samp(v, 0)
            obs, pp = signflip(v)
            T1.append(dict(dataset=ds, mask=k, measure=m, mean=round(obs, 4), t=round(t, 2), p_t=float(f"{p:.2g}"),
                           p_perm=pp, n_viewers=len(v), n_pos=int((v > 0).sum())))
    T1 = pd.DataFrame(T1)

    def add(level, model, term, b, se, p, n, extra=None):
        r = dict(dataset=ds, level=level, model=model, term=term, beta=round(b, 4), lo=round(b - 1.96 * se, 4),
                 hi=round(b + 1.96 * se, 4), p=float(f"{p:.2g}"), n=n)
        r.update(extra or {})
        R.append(r)

    for k in masks:
        I, S = f"idio_rs_{k}", f"shared_rs_{k}"
        need = [I, S, "recall_fidelity", "duration_tr", "recall_len"]
        if not set(need) <= set(D.columns):
            continue
        d = D.dropna(subset=need).copy()
        if len(d) < 40:
            continue
        # viewer level: two-way centred
        dv = d.copy()
        for c in ["recall_fidelity", I, S, "recall_len"]:
            dv[c] = twoway_center(dv, c)
        for c in ["recall_fidelity", I, S, "recall_len"]:
            dv[c] = zs(dv[c])
        f = ols2(dv, "recall_fidelity", [I, S, "recall_len"])
        for t in [I, S]:
            add("viewer (two-way FE)", f"fid_dev ~ idio_rs + shared_rs + recall_len [{k}]", t, f.params[t], f.bse[t], f.pvalues[t], len(dv))
        # event level
        E = d.groupby("event").agg(fid_event=("recall_fidelity", "mean"), I=(I, "mean"), S=(S, "mean"),
                                   duration_tr=("duration_tr", "first"), n_rec=("sub", "nunique")).reset_index()
        nsub = D["sub"].nunique()
        E["p_recall"] = E["n_rec"] / nsub
        for c in ["fid_event", "p_recall", "I", "S", "duration_tr"]:
            E[c] = zs(E[c])
        ev_fit = {}
        for y in ["fid_event", "p_recall"]:
            fe = smf.ols(f"{y} ~ I + S + duration_tr", E).fit(cov_type="HC3")
            ev_fit[y] = fe
            for t, nm in [("I", I), ("S", S)]:
                add("event", f"{y} ~ idio_rs + shared_rs + length [{k}]", nm, fe.params[t], fe.bse[t],
                    fe.pvalues[t], len(E))
        # dissociation, event bootstrap: (idio - shared) at viewer level minus at event level
        evs = d["event"].unique()
        diffs = []
        for _ in range(nboot if k in boot_masks else 0):
            pick = rng.choice(evs, len(evs), replace=True)
            rows_e = {e: np.where(d["event"].values == e)[0] for e in evs}
            ix = np.concatenate([rows_e[e] for e in pick])
            lab = np.concatenate([np.full(len(rows_e[e]), j) for j, e in enumerate(pick)])
            db = d.iloc[ix].copy()
            db["event"] = lab
            try:
                for c in ["recall_fidelity", I, S, "recall_len"]:
                    db[c] = zs(twoway_center(db, c))
                bv = np.linalg.lstsq(np.column_stack([np.ones(len(db)), db[[I, S, "recall_len"]]]),
                                     db["recall_fidelity"], rcond=None)[0]
                Eb = E.set_index("event").loc[list(pick)]
                be = np.linalg.lstsq(np.column_stack([np.ones(len(Eb)), Eb[["I", "S", "duration_tr"]]]),
                                     Eb["fid_event"], rcond=None)[0]
                diffs.append((bv[1] - bv[2]) - (be[1] - be[2]))
            except Exception:
                continue
        diffs = np.array(diffs)
        obs = (f.params[I] - f.params[S]) - (ev_fit["fid_event"].params["I"] - ev_fit["fid_event"].params["S"])
        if not len(diffs):
            diffs = np.array([np.nan])
        add("dissociation", f"(idio - shared | viewer) - (idio - shared | event) [{k}]", "contrast", obs,
            diffs.std() if len(diffs) else np.nan, float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
            if len(diffs) else np.nan, len(diffs),
            dict(boot_lo=round(float(np.percentile(diffs, 2.5)), 4) if len(diffs) else np.nan,
                 boot_hi=round(float(np.percentile(diffs, 97.5)), 4) if len(diffs) else np.nan))
        # T3 arousal
        if "A" in d:
            for y in [I, S]:
                dd = d.dropna(subset=["A"]).copy()
                for c in [y, "A", "duration_tr", "recall_len"]:
                    dd[c] = zs(dd[c])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        fm = smf.mixedlm(f"{y} ~ A + duration_tr + recall_len", dd, groups=dd["sub"]).fit()
                        add("arousal (viewer RI)", f"{y} ~ arousal + lengths", "A", fm.params["A"], fm.bse["A"],
                            fm.pvalues["A"], len(dd))
                    except Exception:
                        pass
                    fo = smf.ols(f"{y} ~ A + duration_tr + recall_len + C(sub)", dd).fit(
                        cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["event"])[0]})
                    add("arousal (viewer FE, event-clustered)", f"{y} ~ arousal + lengths", "A", fo.params["A"],
                        fo.bse["A"], fo.pvalues["A"], len(dd))
    R = pd.DataFrame(R)
    os.makedirs(OUT, exist_ok=True)
    T1.to_csv(os.path.join(OUT, f"idio_rs_T1_{ds}.tsv"), sep="\t", index=False)
    R.to_csv(os.path.join(OUT, f"idio_rs_models_{ds}.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 80)
    print(f"\n== {ds} T1: reinstatement scores, viewer means (> 0 = reinstated; idio_self > 0 = viewer-specific)")
    print(T1[T1["mask"].isin(MAIN_MASKS)].to_string(index=False))
    print(f"\n== {ds} T2/T3 models (standardized); all rows in idio_rs_models_{ds}.tsv")
    print(R[R.model.str.contains("|".join(f"\\[{m}\\]" for m in MAIN_MASKS)) | R.level.str.startswith("arousal")]
          .to_string(index=False))
    return T1, R


# ------------------------------ data -----------------------------------------
def covariates(ds, D):
    if ds == "mock":
        return D
    return prr.add_covariates(ds, D)


def run_dataset(ds, subjects):
    import glob
    os.makedirs(OUT, exist_ok=True)
    pk = os.path.join(OUT, f"patterns_{ds}{'_test' if subjects else ''}.pkl")
    ev = pd.read_csv(os.path.join(prr.OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    subs = subjects or sorted(os.path.basename(x) for x in glob.glob(os.path.join(prr.AFNI_OUT, ds, "sub-*"))
                              if os.path.exists(os.path.join(x, "DONE")))
    if ds == "filmfest" and not subjects:
        subs = [s for s in subs if s in prr.FILMFEST_15]
    if os.path.exists(pk):
        P = pickle.load(open(pk, "rb"))
        print(f"loaded cached patterns {pk} ({len(P)} viewers)")
    else:
        rt = prr.sherlock_timing() if ds == "sherlock" else prr.filmfest_timing(subs)
        rt = rt[rt["sub"].isin(subs) & rt.event.isin(ev.event)]
        labels = pd.read_csv(os.path.join(prr.PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"),
                             sep="\t")
        atlas = os.path.join(prr.PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_MNI2mm.nii.gz")
        P = {}
        for s in subs:
            r = prr.subject_patterns(ds, s, ev, rt, atlas, labels)
            if r is None or not r["recall"]:
                print(f"  {s}: no recall patterns, skipped", flush=True)
                continue
            P[s] = r
            print(f"  {s}: {len(r['movie'])} movie events, {len(r['recall'])} recalled", flush=True)
        pickle.dump(P, open(pk, "wb"))
    return P


def finish(ds, P, tag="", nboot=1000):
    D = measures(P)
    D = covariates(ds, D)
    D.to_csv(os.path.join(OUT, f"idio_rs_{ds}{tag}.tsv"), sep="\t", index=False, float_format="%.5f")
    print(f"saved idio_rs_{ds}{tag}.tsv {D.shape}", flush=True)
    return models(ds + tag, D, nboot=nboot)


# ------------------------------ mock -----------------------------------------
def mock(seed=1, n_sub=16, n_ev=40, n_vox=600, idio_reinst=0.6, null=False):
    rng = np.random.default_rng(seed)
    sh = rng.normal(size=(n_ev, n_vox))
    ev_q = rng.normal(size=n_ev)                       # event memorability -> shared reinstatement
    P, rows = {}, []
    for s in range(n_sub):
        sub = f"sub-{s + 1:02d}"
        P[sub] = {"movie": {}, "recall": {}, "rlen": {}}
        for e in range(n_ev):
            idio = rng.normal(size=n_vox)
            P[sub]["movie"][e] = {"cortex": sh[e] + idio, "parcels": (sh[e] + idio)[:216]}
            if rng.random() < 0.3 + 0.1 * (ev_q[e] > 0):
                continue
            w = 0 if null else max(0, idio_reinst + 0.3 * rng.normal())
            cs = 0 if null else 0.4 + 0.2 * ev_q[e]
            rec = cs * sh[e] + w * idio + 2 * rng.normal(size=n_vox)
            P[sub]["recall"][e] = {"cortex": rec, "parcels": rec[:216]}
            P[sub]["rlen"][e] = int(rng.integers(5, 30))
            rows.append((sub, e, (0 if null else 1.0) * w + (0 if null else 0.8) * ev_q[e] + rng.normal(0, .5)))
    F = pd.DataFrame(rows, columns=["sub", "event", "recall_fidelity"])
    D = measures(P)
    D = D.merge(F, on=["sub", "event"])
    D["duration_tr"] = D["event"].map(dict(enumerate(rng.integers(10, 60, n_ev))))
    D["A"] = D["event"].map(dict(enumerate(ev_q))) + rng.normal(0, 1, len(D))
    return models("mock_null" if null else "mock", D, nboot=200)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("first", help="sherlock | filmfest | models | mock")
    p.add_argument("dataset", nargs="?")
    p.add_argument("--subjects", nargs="*")
    p.add_argument("--nboot", type=int, default=1000)
    a = p.parse_args()
    if a.first == "mock":
        global OUT
        OUT = os.path.join(os.getcwd(), "mock_out")
        mock()
        mock(null=True)
        return
    if a.first == "models":
        D = pd.read_csv(os.path.join(OUT, f"idio_rs_{a.dataset}.tsv"), sep="\t")
        models(a.dataset, D, nboot=a.nboot)
        return
    if a.first not in ("sherlock", "filmfest"):
        sys.exit("dataset must be sherlock or filmfest")
    P = run_dataset(a.first, a.subjects)
    finish(a.first, P, "_test" if a.subjects else "", nboot=50 if a.subjects else a.nboot)


if __name__ == "__main__":
    sys.exit(main())
