#!/usr/bin/env python3
# Pairs of viewers in Sherlock: arousal similarity, ISC and recall similarity.
# Input:
#   output/parcel_ts/sherlock/*_ga208.tsv, output/cpm_tc/sherlock (14)
#   output/recall_sherlock.tsv (03)
# Output: output/shared_pairs_sherlock.tsv, shared_tests_sherlock.tsv
# Run:    python3 15_viewer_pairs.py


import glob
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

PARCEL_DIR = "output/parcel_ts"
OUT_DIR = "output"
SCH17 = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/"
         "Schaefer2018_LocalGlobal/Parcellations/MNI/Centroid_coordinates/"
         "Schaefer2018_200Parcels_17Networks_order_FSLMNI152_2mm.Centroid_RAS.csv")
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
SHERLOCK_RUNS = ["task-sherlockPart1", "task-sherlockPart2"]
N_PERM = 5000


def zcol(x):
    return (x - np.nanmean(x, 0)) / np.nanstd(x, 0)


def arousal_cols(tc):
    z = {m: zcol(tc[m].values.astype(float)) for m in FAIR + ["Movies"]}
    return np.column_stack([np.nanmean([z[m] for m in FAIR], axis=0), z["Movies"]])


def sal_idx():
    f = os.path.join("data", "repos", "Schaefer200_17N_centroids.csv")
    if not os.path.exists(f):
        urllib.request.urlretrieve(SCH17, f)
    net = pd.read_csv(f)["ROI Name"].str.split("_").str[2].values
    return np.where(np.isin(net, ["SalVentAttnA", "SalVentAttnB"]))[0]


def load_sherlock():
    subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(PARCEL_DIR, "sherlock", "sub-*")))
    A, B = {}, {}
    for s in subs:
        a, b = [], []
        for r in SHERLOCK_RUNS:
            tf = os.path.join(PARCEL_DIR, "sherlock", s, f"{s}_{r}_crop_ga208.tsv")
            cf = os.path.join(OUT_DIR, "cpm_tc", "sherlock", f"{s}_{r}_cpm.tsv")
            if not (os.path.exists(tf) and os.path.exists(cf)):
                break
            b.append(zcol(pd.read_csv(tf, sep="\t").values.astype(float)))
            a.append(arousal_cols(pd.read_csv(cf, sep="\t")))
        if len(b) == 2:
            A[s], B[s] = a, b
    L = [min(len(B[s][k]) for s in B) for k in range(2)]
    A = {s: np.vstack([A[s][k][:L[k]] for k in range(2)]) for s in A}
    B = {s: np.vstack([B[s][k][:L[k]] for k in range(2)]) for s in B}
    rc = pd.read_csv(os.path.join(OUT_DIR, "recall_sherlock.tsv"), sep="\t")
    mem = rc.pivot_table(index="sub", columns="event", values="recall_fidelity")
    return A, B, mem, None


def pcorr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 5 else np.nan


def roi_pair_isc(X, Y):
    ok = np.isfinite(X) & np.isfinite(Y)
    X, Y = np.where(ok, X, np.nan), np.where(ok, Y, np.nan)
    X, Y = X - np.nanmean(X, 0), Y - np.nanmean(Y, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.nansum(X * Y, 0) / np.sqrt(np.nansum(X * X, 0) * np.nansum(Y * Y, 0))
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def resid(y, Z):
    Z = np.column_stack([np.ones(len(y))] + Z)
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def main():
    ds = "sherlock"
    A, B, mem, group = load_sherlock()
    subs = [s for s in sorted(A) if s in mem.index]
    sal = sal_idx()
    print(f"{ds}: {len(subs)} subjects, {len(subs) * (len(subs) - 1) // 2} pairs")
    rows = []
    for i, s1 in enumerate(subs):
        for s2 in subs[i + 1:]:
            z = roi_pair_isc(B[s1], B[s2])
            rows.append(dict(s1=s1, s2=s2,
                             arousal_sync=np.arctanh(pcorr(A[s1][:, 0], A[s2][:, 0])),
                             arousal_sync_movies=np.arctanh(pcorr(A[s1][:, 1], A[s2][:, 1])),
                             isc_cortex=np.nanmean(z[:200]), isc_sal=np.nanmean(z[sal]),
                             memory_sim=np.arctanh(np.clip(pcorr(mem.loc[s1].values.astype(float),
                                                                 mem.loc[s2].values.astype(float)), -.999999, .999999)),
                             same_order=int(group[s1] == group[s2]) if group else 0))
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(OUT_DIR, f"shared_pairs_{ds}.tsv"), sep="\t", index=False, float_format="%.5f")

    idx = {s: k for k, s in enumerate(subs)}
    I = P.s1.map(idx).values
    J = P.s2.map(idx).values
    n = len(subs)

    def mat(col):
        M = np.full((n, n), np.nan)
        M[I, J] = M[J, I] = P[col].values
        return M

    cov = [P.same_order.values.astype(float)] if group else []
    rng = np.random.default_rng(1)

    def stats_for(x, isc, y):
        xr, ir, yr = resid(x, cov), resid(isc, cov), resid(y, cov)
        r_xi, r_xy, r_iy = pcorr(xr, ir), pcorr(xr, yr), pcorr(ir, yr)
        r_xy_i = pcorr(resid(xr, [ir]), resid(yr, [ir]))
        a = r_xi
        X = np.column_stack([np.ones(len(xr)), xr / np.std(xr), ir / np.std(ir)])
        b = np.linalg.lstsq(X, yr / np.std(yr), rcond=None)[0][2]
        return dict(r_arousal_isc=r_xi, r_arousal_memory=r_xy, r_isc_memory=r_iy,
                    partial_arousal_memory_given_isc=r_xy_i, indirect_ab=a * b)

    tests = []
    for xcol in ["arousal_sync", "arousal_sync_movies"]:
        for icol in ["isc_cortex", "isc_sal"]:
            ok = P[[xcol, icol, "memory_sim"]].notna().all(1).values
            obs = stats_for(P[xcol].values[ok], P[icol].values[ok], P.memory_sim.values[ok])
            Mx, Mi = mat(xcol), mat(icol)
            null = {k: [] for k in obs}
            for _ in range(N_PERM):
                p = rng.permutation(n)
                xp = Mx[p][:, p][I, J]
                okp = ok & np.isfinite(xp)
                st = stats_for(xp[okp], P[icol].values[okp], P.memory_sim.values[okp])
                ip = Mi[p][:, p][I, J]
                oki = ok & np.isfinite(ip)
                st["r_isc_memory"] = stats_for(P[xcol].values[oki], ip[oki], P.memory_sim.values[oki])["r_isc_memory"]
                for k in st:
                    null[k].append(st[k])
            for k, v in obs.items():
                nv = np.array(null[k])
                tests.append(dict(arousal=xcol, isc=icol, stat=k, value=round(v, 4),
                                  p_qap=(1 + np.sum(np.abs(nv) >= abs(v))) / (N_PERM + 1) if np.isfinite(v) else np.nan))
    T = pd.DataFrame(tests)
    T.to_csv(os.path.join(OUT_DIR, f"shared_tests_{ds}.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 200)
    print("Pair means:", P[["arousal_sync", "arousal_sync_movies", "isc_cortex", "isc_sal", "memory_sim"]].mean().round(3).to_dict())
    print("Note: QAP permutes subject labels of the arousal-sync matrix (of the ISC matrix for r_isc_memory)."
          + (" same_order partialled out." if group else ""))
    print(T.pivot_table(index=["arousal", "isc"], columns="stat", values="value").round(3).to_string())
    print("\nQAP p values:")
    print(T.pivot_table(index=["arousal", "isc"], columns="stat", values="p_qap").round(4).to_string())
    print(f"\nSaved shared_pairs_{ds}.tsv, shared_tests_{ds}.tsv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
