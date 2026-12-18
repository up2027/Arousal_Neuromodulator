#!/usr/bin/env python3
# Brainstem nuclei in the HCP 7T movie data: pupil size -> nucleus signal, nucleus signal -> cortex measures,
# and set tests of arousal nuclei against sensory and motor nuclei (Note S15).
# Input:  HCP 7T CIFTI files (42_download_hcp7t.sh), output/hcp7t/windows_hcp7t.tsv (44)
#         Brainstem Navigator v1.1 atlas (NITRC, licence page), unzipped in data/atlas_bstem/
# Output: output/parcel_ts/hcp7t/<sub>/<sub>_<run>_bsnuclei.tsv; output/hcp7t/bsnuclei_*.tsv
# Run:    python3 57_brainstem_nuclei_7t.py extract --atlas data/atlas_bstem/<folder>; python3 57_brainstem_nuclei_7t.py test


import importlib
import argparse
import glob
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

H = os.path.expanduser
RAW = "data/hcp7t"
PDIR = "output/parcel_ts/hcp7t"
OUT = "output/hcp7t"
RUNS = ["MOVIE1_7T_AP", "MOVIE2_7T_PA", "MOVIE3_7T_PA", "MOVIE4_7T_AP"]
THR = 0.35
MIN_VOX = 2
NPERM = 10000
AROUSAL = ["LC", "SubC", "DR", "MnR", "PMnR", "CLi_RLi", "PAG", "VTA_PBP", "PnO_PnC", "CnF", "PTg", "LDTg_CGPn",
           "mRt", "isRt", "MiTg_PBG", "LPB", "MPB"]
AUTONOMIC = ["iMRt", "sMRt", "PCRtA", "RMg", "ROb", "RPa", "VSM"]
SUBREGIONS = ["iMRtl", "iMRtm", "mRta", "mRtd", "mRtl", "PAG_VL", "PAG_L", "PAG_DL", "PAG_DM", "RN1", "RN2",
              "SN1", "SN2", "STh1", "STh2", "sMRtl", "sMRtm"]
AROUSAL = [a.lower() for a in AROUSAL]
AUTONOMIC = [a.lower() for a in AUTONOMIC]
SUBREGIONS = [a.lower() for a in SUBREGIONS]
MEAS_B = ["isc", "own_var", "own_ac1", "self_persist"]
PRED_B = {("M3_shared", "isc"): 1, ("M3_shared", "own_var"): -1, ("M3_shared", "own_ac1"): -1,
          ("M3_shared", "self_persist"): -1, ("M2_idiosyncratic", "isc"): -1, ("M2_idiosyncratic", "own_var"): 1}


def nucleus_name(path):
    b = os.path.basename(path)
    b = re.sub(r"\.nii(\.gz)?$", "", b)
    b = re.sub(r"(_|-)(l|r|lh|rh|left|right)$", "", b, flags=re.I)
    return b


def group_of(name):
    n = name.lower()
    if n in AROUSAL:
        return "arousal"
    if n in AUTONOMIC:
        return "autonomic"
    return "other"


def is_arousal(name):
    return group_of(name) == "arousal"


def atlas_files(folder):
    fs = sorted(glob.glob(os.path.join(H(folder), "*.nii*")))
    if not fs:
        sys.exit(f"no .nii/.nii.gz files in {folder}")
    groups = {}
    for f in fs:
        nm = nucleus_name(f)
        if nm.lower() in SUBREGIONS:
            continue
        groups.setdefault(nm, []).append(f)
    return groups


_LAB = {}


def bs_labels(ax, groups):
    import nibabel as nib
    key = ax.size
    if key in _LAB:
        return _LAB[key]
    idx, vox = None, None
    for name, slc, bm in ax.iter_structures():
        if "BRAIN_STEM" in name.upper():
            idx = np.arange(ax.size)[slc]
            vox = bm.voxel
    if idx is None:
        sys.exit("no CIFTI_STRUCTURE_BRAIN_STEM in the dtseries")
    xyz = nib.affines.apply_affine(ax.affine, vox)
    masks = {}
    for nm, files in groups.items():
        m = np.zeros(len(idx), bool)
        for f in files:
            img = nib.load(f)
            dat = np.asarray(img.dataobj, dtype=float)
            if dat.ndim == 4:
                dat = dat[..., 0]
            if np.nanmax(dat) > 1.5:
                dat = dat / 100.0
            v = np.rint(nib.affines.apply_affine(np.linalg.inv(img.affine), xyz)).astype(int)
            ok = np.all((v >= 0) & (v < dat.shape[:3]), axis=1)
            p = np.zeros(len(v))
            p[ok] = dat[v[ok, 0], v[ok, 1], v[ok, 2]]
            m |= p >= THR
        masks[nm] = m
    _LAB[key] = (idx, masks)
    return idx, masks


def extract_one(args):
    sub, atlas = args
    import nibabel as nib
    groups = atlas_files(atlas)
    rows = []
    for run in RUNS:
        f = glob.glob(os.path.join(RAW, sub, "Results", f"tfMRI_{run}", f"tfMRI_{run}_Atlas_MSMAll_hp2000_clean.dtseries.nii"))
        f = f or glob.glob(os.path.join(RAW, sub, "**", f"*{run}*dtseries.nii"), recursive=True)
        if not f:
            continue
        outf = os.path.join(PDIR, sub, f"{sub}_{run}_bsnuclei.tsv")
        if os.path.exists(outf):
            continue
        img = nib.load(f[0])
        ax = img.header.get_axis(1)
        idx, masks = bs_labels(ax, groups)
        X = np.asarray(img.get_fdata(dtype=np.float32))[:, idx]
        D = {"bs_all": X.mean(1)}
        for nm, m in masks.items():
            D[nm] = X[:, m].mean(1) if m.sum() >= MIN_VOX else np.full(len(X), np.nan)
            rows.append(dict(sub=sub, run=run, nucleus=nm, n_gray=int(m.sum()), group=group_of(nm)))
        os.makedirs(os.path.dirname(outf), exist_ok=True)
        pd.DataFrame(D).to_csv(outf, sep="\t", index=False, float_format="%.5f")
    return rows


def extract(atlas, test):
    groups = atlas_files(atlas)
    print(f"atlas: {len(groups)} nuclei after merging sides")
    for nm in groups:
        print(f"  {nm:16s} group={group_of(nm):9s} files={len(groups[nm])}")
    subs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(PDIR, "*", "done.txt")))
    if not subs:
        subs = sorted(d for d in os.listdir(PDIR) if os.path.isdir(os.path.join(PDIR, d)))
    if test:
        subs = subs[:1]
    print(f"viewers: {len(subs)}", flush=True)
    rows = []
    if test:
        rows = extract_one((subs[0], atlas))
    else:
        with Pool(6) as p:
            for i, r in enumerate(p.imap_unordered(extract_one, [(s, atlas) for s in subs])):
                rows += r
                if (i + 1) % 20 == 0:
                    print(f"  {i + 1}/{len(subs)}", flush=True)
    V = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    if len(V):
        V.to_csv(os.path.join(OUT, "bsnuclei_voxels.tsv" if not test else "bsnuclei_voxels_test.tsv"),
                 sep="\t", index=False)
        s = V.groupby("nucleus").agg(n_gray=("n_gray", "median"), group=("group", "first"))
        with pd.option_context("display.max_rows", 200):
            print(s.sort_values("n_gray").to_string())
        print(f"nuclei with >= {MIN_VOX} grayordinates: {(s.n_gray >= MIN_VOX).sum()} of {len(s)}"
              f" (arousal {int(((s.n_gray >= MIN_VOX) & (s.group == 'arousal')).sum())},"
              f" autonomic {int(((s.n_gray >= MIN_VOX) & (s.group == 'autonomic')).sum())})")
    print("EXTRACT DONE")


def resid_on(y, x):
    ok = np.isfinite(y) & np.isfinite(x)
    r = np.full(len(y), np.nan)
    if ok.sum() > 50:
        X = np.column_stack([np.ones(ok.sum()), x[ok]])
        r[ok] = y[ok] - X @ np.linalg.lstsq(X, y[ok], rcond=None)[0]
    return r


def window_signals(Wt, shift, win):
    mat = importlib.import_module("36_bodily_arousal_tests")
    keys = Wt.groupby("run")["sub"].apply(lambda s: sorted(set(s))).to_dict()
    rows = []
    for key, subs in keys.items():
        run = key.rsplit("_", 1)[0]
        S = {}
        for s in subs:
            f = os.path.join(PDIR, s, f"{s}_{run}_bsnuclei.tsv")
            e = os.path.join(PDIR, s, f"{s}_{run}_extra.tsv")
            if not (os.path.exists(f) and os.path.exists(e)):
                continue
            N = pd.read_csv(f, sep="\t")
            E = pd.read_csv(e, sep="\t")
            n = min(len(N), len(E))
            N, E = N.iloc[:n].reset_index(drop=True), E.iloc[:n]
            A = mat.shift_up(N.values.astype(float), shift)
            A = pd.DataFrame(A, columns=N.columns)
            tot = A["bs_all"].values
            D = {}
            for c in N.columns:
                if c == "bs_all" or not np.isfinite(A[c]).any():
                    continue
                D["nuc_" + c] = resid_on(A[c].values, tot)
            D = pd.DataFrame(D)
            D.loc[E["clip"].values == 0, :] = np.nan
            S[s] = D
        if not S:
            continue
        T = min(len(D) for D in S.values())
        for s, D in S.items():
            D = D.iloc[:T]
            D = (D - D.mean()) / D.std().replace(0, 1)
            for w0 in range(0, T - win + 1, win):
                blk = D.iloc[w0:w0 + win]
                ok = blk.notna().mean() >= 0.5
                r = blk.mean().where(ok).to_dict()
                r.update(run=key, sub=s, window=w0 // win)
                rows.append(r)
        print(f"  {key}: {len(S)} viewers", flush=True)
    return pd.DataFrame(rows)


def add_others(Wt, cols):
    for c in cols:
        g = Wt.groupby("win_id")[c]
        sm_, n = g.transform("sum"), g.transform("count")
        Wt[f"{c}_others"] = (sm_ - Wt[c].fillna(0)) / (n - Wt[c].notna().astype(int))
    return Wt


def fit(Wt, y, x, covs, model):
    import statsmodels.api as sm
    mat = importlib.import_module("36_bodily_arousal_tests")
    cols = [y, x] + covs
    d = Wt[cols + ["sub", "subrun", "win_id"]].dropna()
    if len(d) < 200 or d["sub"].nunique() < 10:
        return None
    dm = mat.demean(d, cols, ["subrun", "win_id"], iters=10) if model == "M2_idiosyncratic" \
        else mat.demean(d, cols, ["subrun"])
    dm = (dm - dm.mean()) / dm.std().replace(0, 1)
    g = np.column_stack([pd.factorize(d["sub"])[0], pd.factorize(d["win_id"])[0]])
    m = sm.OLS(dm[y].values, sm.add_constant(dm[[x] + covs].values)).fit(cov_type="cluster", cov_kwds={"groups": g})
    return dict(beta=m.params[1], se=m.bse[1], p=m.pvalues[1], n=len(d), n_sub=d["sub"].nunique())


def set_test(df, key_cols, sign_of, rng):
    out = []
    for key, g in df.groupby(key_cols):
        g = g.dropna(subset=["beta"])
        a = g["arousal"].values.astype(bool)
        if a.sum() < 2 or (~a).sum() < 2:
            continue
        sgn = sign_of(key)
        b = g["beta"].values * (sgn if sgn else 1)
        obs = b[a].mean() - b[~a].mean()
        null = np.empty(NPERM)
        for i in range(NPERM):
            pa = rng.permutation(a)
            null[i] = b[pa].mean() - b[~pa].mean()
        p_one = (1 + np.sum(null >= obs)) / (1 + NPERM)
        p_two = (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + NPERM)
        k = dict(zip(key_cols, key if isinstance(key, tuple) else (key,)))
        k.update(n_arousal=int(a.sum()), n_other=int((~a).sum()), mean_arousal=g["beta"].values[a].mean(),
                 mean_other=g["beta"].values[~a].mean(), predicted_sign=sgn, diff_in_predicted_direction=obs,
                 p_set_one_sided=p_one if sgn else np.nan, p_set_two_sided=p_two,
                 specific=bool(sgn and p_one < .05))
        out.append(k)
    return pd.DataFrame(out)


def test():
    h = importlib.import_module("44_hcp7t_tests")
    rng = np.random.default_rng(64)
    W0 = pd.read_csv(os.path.join(OUT, "windows_hcp7t.tsv"), sep="\t", dtype={"sub": str})
    print(f"windows: {len(W0)} rows, {W0['sub'].nunique()} viewers", flush=True)
    S = window_signals(W0, h.SHIFT, h.WIN)
    if not len(S):
        sys.exit("no *_bsnuclei.tsv files: run the extract mode first")
    S["sub"] = S["sub"].astype(str)
    Wt = W0.merge(S, on=["run", "sub", "window"], how="left")
    Wt["subrun"] = Wt["sub"] + "_" + Wt["run"].astype(str)
    nuc = [c for c in S.columns if c.startswith("nuc_")]
    Wt = add_others(Wt, nuc)
    print(f"nuclei with signal: {len(nuc)}", flush=True)
    cov = ["gaze_x", "gaze_y", "fd", "pupil_invalid"]
    A, B = [], []
    for c in nuc:
        nm = c[4:]
        ar = is_arousal(nm)
        r = fit(Wt, c, "pupil", cov, "M2_idiosyncratic")
        if r: A.append(dict(nucleus=nm, arousal=ar, model="M2_idiosyncratic", **r))
        r = fit(Wt, c + "_others", "pupil_others", cov, "M3_shared")
        if r: A.append(dict(nucleus=nm, arousal=ar, model="M3_shared", **r))
        for meas in MEAS_B:
            r = fit(Wt, meas, c, ["fd"], "M2_idiosyncratic")
            if r: B.append(dict(nucleus=nm, arousal=ar, model="M2_idiosyncratic", measure=meas, **r))
            r = fit(Wt, meas, c + "_others", ["fd"], "M3_shared")
            if r: B.append(dict(nucleus=nm, arousal=ar, model="M3_shared", measure=meas, **r))
    A, B = pd.DataFrame(A), pd.DataFrame(B)
    A["group"], B["group"] = A.nucleus.map(group_of), B.nucleus.map(group_of)
    C = []
    for cmp_, sel, flag in [("arousal vs sensory/motor (primary)", ["arousal", "other"], ["arousal"]),
                            ("arousal+autonomic vs sensory/motor", ["arousal", "autonomic", "other"],
                             ["arousal", "autonomic"]),
                            ("autonomic vs sensory/motor", ["autonomic", "other"], ["autonomic"])]:
        a_ = A[A.group.isin(sel)].assign(arousal=lambda d: d.group.isin(flag))
        b_ = B[B.group.isin(sel)].assign(arousal=lambda d: d.group.isin(flag))
        ca = set_test(a_, ["model"], lambda k: 1, rng)
        ca.insert(0, "test", "A pupil -> nucleus")
        cb = set_test(b_, ["model", "measure"], lambda k: PRED_B.get(k, 0), rng)
        cb.insert(0, "test", "B nucleus -> cortex")
        for c_ in (ca, cb):
            c_.insert(0, "comparison", cmp_)
            C.append(c_)
    C = pd.concat(C, ignore_index=True)
    for D_, f in [(A, "bsnuclei_A_pupil.tsv"), (B, "bsnuclei_B_cortex.tsv"), (C, "bsnuclei_C_sets.tsv")]:
        D_.to_csv(os.path.join(OUT, f), sep="\t", index=False, float_format="%.5g")
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print("\nA. pupil -> nucleus (standardised beta, two-way clustered), sorted:")
        for mdl in ["M2_idiosyncratic", "M3_shared"]:
            a = A[A.model == mdl].sort_values("beta", ascending=False)
            print(f"  {mdl}:")
            print(a[["nucleus", "group", "beta", "p", "n_sub"]].round(4).to_string(index=False))
        print("\nB. nucleus -> cortex, isc and own_var:")
        b = B[B.measure.isin(["isc", "own_var"])].sort_values(["model", "measure", "beta"])
        print(b[["model", "measure", "nucleus", "group", "beta", "p"]].round(4).to_string(index=False))
        lc = B[B.nucleus.str.lower().str.startswith("lc")]
        if len(lc):
            print("\n  LC rank among all nuclei (by beta in predicted direction):")
            for (mdl, meas), g in B.groupby(["model", "measure"]):
                s = PRED_B.get((mdl, meas), 1)
                g = g.assign(r=(g.beta * s).rank(ascending=False))
                for _, row in g[g.nucleus.str.lower().str.startswith("lc")].iterrows():
                    print(f"    {mdl:17s} {meas:13s} {row.nucleus}: rank {int(row.r)} of {len(g)}")
        print("\nC. SET TESTS (rule, primary comparison: arousal system specific if one-sided p_set < .05;"
              " 'arousal' column = the first-named group):")
        print(C.round(4).to_string(index=False))
    print("done:", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["extract", "test"])
    ap.add_argument("--atlas", default=None)
    ap.add_argument("--test", action="store_true", help="extract: first viewer only")
    a = ap.parse_args()
    if a.mode == "extract":
        if not a.atlas:
            sys.exit("--atlas <folder with nucleus .nii.gz files> is required")
        extract(a.atlas, a.test)
    else:
        test()


if __name__ == "__main__":
    sys.exit(main())
