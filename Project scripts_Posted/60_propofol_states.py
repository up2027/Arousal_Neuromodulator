#!/usr/bin/env python3
# Propofol sedation (awake, light, deep, recovery): ISC and idiosyncratic measures per state, dose slope,
# and the variance model awake vs deep (Note S14).
# Input:  output/afni_preproc/propofol/ (59)
#         output/parcel_ts/atlas/ (02)
# Output: output/parcel_ts/propofol/; output/propofol/propofol_windows.tsv, propofol_T1_*.tsv, propofol_T2_dose.tsv, propofol_T3_*.tsv
# Run:    python3 60_propofol_states.py extract; python3 60_propofol_states.py test


import importlib
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PRE = "output/afni_preproc/propofol"
PDIR = "output/parcel_ts/propofol"
OUT = "output/propofol"
ATL = "output/parcel_ts/atlas/Schaefer200_7net_TianS1_216_MNI2mm.nii.gz"
LAB = "output/parcel_ts/atlas/Schaefer200_7net_TianS1_216_labels.tsv"
STATES = ["awake", "light", "deep", "recovery"]
LEVEL = {"awake": 0, "light": 1, "deep": 2}
SHIFT, WIN, NPERM, NBOOT = 2, 10, 10000, 100
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def fd_power(m):
    d = np.vstack([np.zeros((1, 6)), np.diff(m[:, :6], axis=0)])
    rot = np.deg2rad(d[:, :3]) * 50.0
    return np.abs(rot).sum(1) + np.abs(d[:, 3:6]).sum(1)


def extract():
    import nibabel as nib
    subs = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(PRE, "sub-*", "DONE")))
    print(f"preprocessed viewers: {len(subs)}")
    atl = nib.load(ATL)
    A = np.asarray(atl.dataobj).astype(int)
    for s in subs:
        os.makedirs(os.path.join(PDIR, s), exist_ok=True)
        for st in STATES:
            f = os.path.join(PRE, s, f"{s}_task-audio{st}_run-01_errts_MNI3mm.nii.gz")
            if not os.path.exists(f):
                print(f"  {s} {st}: missing"); continue
            img = nib.load(f)
            dat = img.get_fdata(dtype=np.float32)
            nt = dat.shape[-1]
            ijk = np.indices(dat.shape[:3]).reshape(3, -1).T
            xyz = nib.affines.apply_affine(img.affine, ijk)
            v = np.rint(nib.affines.apply_affine(np.linalg.inv(atl.affine), xyz)).astype(int)
            ok = np.all((v >= 0) & (v < A.shape), axis=1)
            lab = np.zeros(len(v), int)
            lab[ok] = A[v[ok, 0], v[ok, 1], v[ok, 2]]
            X = dat.reshape(-1, nt)
            good = np.any(X != 0, 1) & np.all(np.isfinite(X), 1)
            ts = np.full((nt, 216), np.nan, np.float32)
            for r in range(1, 217):
                u = (lab == r) & good
                if u.sum():
                    ts[:, r - 1] = X[u].mean(0)
            pd.DataFrame(ts, columns=[f"roi_{r}" for r in range(1, 217)]).to_csv(
                os.path.join(PDIR, s, f"{s}_{st}_parcels216.tsv"), sep="\t", index=False, float_format="%.5f")
            mf = os.path.join(PRE, s, f"{s}_task-audio{st}_run-01_motion.1D")
            fd = fd_power(np.loadtxt(mf)) if os.path.exists(mf) else np.full(nt, np.nan)
            pd.DataFrame(dict(fd=fd)).to_csv(os.path.join(PDIR, s, f"{s}_{st}_fd.tsv"), sep="\t", index=False)
            print(f"  {s} {st}: {nt} TRs, empty regions {int(np.isnan(ts[0]).sum())}, mean FD {np.nanmean(fd):.3f}",
                  flush=True)
    print("EXTRACT DONE")


def load():
    pg = importlib.import_module("28_window_measures")
    lab = pd.read_csv(LAB, sep="\t")
    cortex = np.where(lab["network"].values != "Subcortex")[0]
    net = lab["network"].values[cortex]
    raw = {}
    for st in STATES:
        for f in sorted(glob.glob(os.path.join(PDIR, "sub-*", f"*_{st}_parcels216.tsv"))):
            s = os.path.basename(f).split("_")[0]
            X = pd.read_csv(f, sep="\t").values.astype(float)[:, cortex]
            X = X - np.nanmean(X, 0)
            fd = pd.read_csv(f.replace("_parcels216.tsv", "_fd.tsv"), sep="\t")["fd"].values
            raw.setdefault(s, {})[st] = (X, fd)
    D = {}
    for s, R in raw.items():
        sd = np.nanstd(np.vstack([x for x, _ in R.values()]), 0)
        for st, (X, fd) in R.items():
            D.setdefault(st, {})[s] = ((X / np.where(sd > 0, sd, 1))[SHIFT:], fd[SHIFT:])
    return D, net


def windows(D, net):
    pg = importlib.import_module("28_window_measures")
    rows, wins = [], []
    for st, S in D.items():
        subs = sorted(S)
        T = min(len(S[s][0]) for s in subs)
        for w0 in range(0, T - WIN + 1, WIN):
            sl = slice(w0, w0 + WIN)
            Xs = {s: S[s][0][sl] for s in subs}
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
                row = dict(state=st, sub=s, window=w0 // WIN, fd=np.nanmean(S[s][1][sl]))
                for k in ["isc", "shared_var", "own_var", "own_ac1"]:
                    row[k] = np.nanmean(wm[k])
                    for n in NETS:
                        row[f"{k}_{n}"] = np.nanmean(wm[k][net == n])
                rows.append(row)
            Xw = np.stack([Xs[s] for s in full])
            wins.append(dict(state=st, X=Xw - Xw.mean(1, keepdims=True)))
    return pd.DataFrame(rows), wins


def signflip(d, rng):
    d = d[np.isfinite(d)]
    obs = d.mean()
    null = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(NPERM)])
    return obs, (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + NPERM), len(d)


def test():
    rng = np.random.default_rng(66)
    os.makedirs(OUT, exist_ok=True)
    D, net = load()
    print("viewers per state:", {k: len(v) for k, v in D.items()})
    Wt, wins = windows(D, net)
    Wt.to_csv(os.path.join(OUT, "propofol_windows.tsv"), sep="\t", index=False, float_format="%.5f")
    V = Wt.groupby(["sub", "state"]).mean(numeric_only=True).reset_index()
    meas = ["isc", "shared_var", "own_var", "own_ac1", "fd"]
    T1, T1n = [], []
    for st in ["light", "deep", "recovery"]:
        a = V[V.state == "awake"].set_index("sub")
        b = V[V.state == st].set_index("sub")
        common = a.index.intersection(b.index)
        for m in meas:
            o, p, n = signflip((b.loc[common, m] - a.loc[common, m]).values, rng)
            T1.append(dict(contrast=f"{st} - awake", measure=m, mean_diff=o, p_signflip=p, n=n,
                           awake_mean=a.loc[common, m].mean(), state_mean=b.loc[common, m].mean()))
        for m in ["isc", "shared_var", "own_var", "own_ac1"]:
            for nn in NETS:
                c = f"{m}_{nn}"
                o, p, n = signflip((b.loc[common, c] - a.loc[common, c]).values, rng)
                T1n.append(dict(contrast=f"{st} - awake", measure=m, network=nn, mean_diff=o, p_signflip=p, n=n))
    T1, T1n = pd.DataFrame(T1), pd.DataFrame(T1n)
    T2 = []
    L = V[V.state.isin(LEVEL)].copy()
    L["level"] = L.state.map(LEVEL)
    for m in meas:
        sl = []
        for s, g in L.groupby("sub"):
            g = g.dropna(subset=[m])
            if g.level.nunique() >= 2:
                sl.append(np.polyfit(g.level, g[m], 1)[0])
        o, p, n = signflip(np.array(sl), rng)
        T2.append(dict(measure=m, mean_slope_per_level=o, p_signflip=p, n=n))
    T2 = pd.DataFrame(T2)
    F = importlib.import_module("58_variance_models_bodily")
    sel = [w for w in wins if w["state"] in ("awake", "deep")]
    A = np.array([1.0 if w["state"] == "awake" else 0.0 for w in sel])
    A = (A - A.mean()) / A.std()
    mw = []
    for w, a in zip(sel, A):
        mw.append(dict(X=w["X"], A=a, D=np.zeros(w["X"].shape[0]), q=(w["X"] ** 2).sum(1), T=w["X"].shape[1]))
    fits = F.fit_all(mw, np.arange(len(mw)))
    M = pd.DataFrame([{k: v for k, v in d.items() if k != "theta"} for d in fits.values()
                      if d["model"] != "full_no_individual"])
    M["d_aic_vs_best"] = M.aic - M.aic.min()
    th0 = {m: fits[m]["theta"] for m in F.MODELS}
    B = []
    for b in range(NBOOT):
        ib = rng.integers(0, len(mw), len(mw))
        f = F.fit_all(mw, ib, th0)
        best = min((v for m, v in f.items() if m != "full_no_individual"), key=lambda d: d["aic"])["model"]
        B.append(dict(rep=b, best_aic=best, a1=f["full"]["a1_shared"], b1=f["full"]["b1_specific_shared"]))
    B = pd.DataFrame(B)
    for D_, f in [(T1, "propofol_T1_paired.tsv"), (T1n, "propofol_T1_networks.tsv"), (T2, "propofol_T2_dose.tsv"),
                  (M, "propofol_T3_models.tsv"), (B, "propofol_T3_boot.tsv")]:
        D_.to_csv(os.path.join(OUT, f), sep="\t", index=False, float_format="%.5g")
    with pd.option_context("display.width", 220, "display.max_rows", 300):
        print("\nT1 paired change from awake (cortex):")
        print(T1.round(4).to_string(index=False))
        print("\nT1 by network (deep - awake):")
        print(T1n[T1n.contrast == "deep - awake"].round(4).to_string(index=False))
        print("\nT2 within-viewer slope on sedation level (awake 0, light 1, deep 2):")
        print(T2.round(4).to_string(index=False))
        print("\nT3 variance model, awake vs deep (A = awake):")
        print(M[["model", "nll", "aic", "d_aic_vs_best", "a1_shared", "b1_specific_shared"]].round(4).to_string(index=False))
        print("  bootstrap best model:", B.best_aic.value_counts(normalize=True).round(3).to_dict())
        for c in ["a1", "b1"]:
            lo, hi = np.percentile(B[c], [2.5, 97.5])
            print(f"  {c}: [{lo:.4f}, {hi:.4f}], share > 0 = {(B[c] > 0).mean():.3f}")
    print("done:", OUT)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "extract":
        extract()
    elif mode == "test":
        test()
    else:
        sys.exit("usage: python3 60_propofol_states.py extract|test")
