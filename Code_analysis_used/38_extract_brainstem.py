#!/usr/bin/env python3
# Locus coeruleus, pons and fourth-ventricle time series.
# Input:
#   output/afni_preproc/ (01), NNDb-Teens data (33)
#   LC atlas, Ye et al. 2021 (NITRC), data/atlas_lc/
#   02_extract_parcels.py and 34_extract_parcels_bodily.py (imported)
# Output: output/parcel_ts_brainstem/
# Run:    python3 38_extract_brainstem.py sherlock|filmfest|teens --lc-mask <LC file>


import importlib
import argparse
import glob
import os
import shutil
import sys

import numpy as np
import pandas as pd
import nibabel as nib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
em = importlib.import_module("34_extract_parcels_bodily")
try:
    ep = importlib.import_module("02_extract_parcels")
except ImportError:
    ep = None

ROOT = "data"
OUTROOT = os.path.join("output", "parcel_ts_brainstem")
ATLAS216 = os.path.join("output", "parcel_ts", "atlas", "Schaefer200_7net_TianS1_216_MNI2mm.nii.gz")
NAMES = ["LC", "PONS", "V4"]


def sphere(shape, affine, center, radius):
    ijk = np.indices(shape).reshape(3, -1).T
    xyz = nib.affines.apply_affine(affine, ijk)
    d = np.linalg.norm(xyz - np.array(center), axis=1)
    return (d <= radius).reshape(shape)


def build_atlas(lc_mask, thr, pons, v4):
    adir = os.path.join(OUTROOT, "atlas")
    os.makedirs(adir, exist_ok=True)
    ref = nib.load(ATLAS216)
    from nilearn import image
    try:
        lci = image.resample_to_img(lc_mask, ref, interpolation="linear", force_resample=True, copy_header=True)
    except TypeError:
        lci = image.resample_to_img(lc_mask, ref, interpolation="linear")
    v = np.asarray(lci.dataobj).astype(float).squeeze()
    vmax = float(np.nanmax(v))
    vals = np.unique(np.round(v[v > 0], 4))
    if len(vals) <= 2:
        lc = v >= 0.5 * vmax
    else:
        lc = v >= (thr if vmax <= 1.0 + 1e-6 else thr * 100.0)
    print(f"  LC map {os.path.basename(lc_mask)}: max {vmax:.3g}, {'binary' if len(vals) <= 2 else 'probabilistic'}, "
          f"threshold {thr if len(vals) > 2 else 'none'}")
    p = sphere(ref.shape[:3], ref.affine, pons, 4.0) & ~lc
    q = sphere(ref.shape[:3], ref.affine, v4, 3.0) & ~lc & ~p
    lab = np.zeros(ref.shape[:3], np.int16)
    lab[lc], lab[p], lab[q] = 1, 2, 3
    out = os.path.join(adir, "brainstem3_MNI2mm.nii.gz")
    nib.save(nib.Nifti1Image(lab, ref.affine), out)
    pd.DataFrame({"index": [1, 2, 3], "name": NAMES, "network": ["Brainstem"] * 3}).to_csv(
        os.path.join(adir, "brainstem3_labels.tsv"), sep="\t", index=False)
    cnt = {n: int((lab == i + 1).sum()) for i, n in enumerate(NAMES)}
    print(f"  atlas {out}: voxels (2 mm) {cnt}; LC centre of mass (MNI) "
          f"{np.round(nib.affines.apply_affine(ref.affine, np.argwhere(lab == 1).mean(0)), 1)}")
    if cnt["LC"] < 2:
        sys.exit("LC mask has fewer than 2 voxels after thresholding: check --lc-mask / --lc-thr")
    return out


def means_nifti(bold, atlas):
    img = nib.load(bold)
    a = np.rint(np.asarray(em.resample_nn(atlas, img).dataobj)).astype(np.int16).ravel()
    data = img.get_fdata(dtype=np.float32).reshape(-1, img.shape[-1])
    good = np.any(data != 0, axis=1) & np.all(np.isfinite(data), axis=1)
    ts, n = np.full((img.shape[-1], 3), np.nan, np.float32), []
    for j in range(3):
        use = (a == j + 1) & good
        n.append(int(use.sum()))
        if use.any():
            ts[:, j] = data[use].mean(0)
    return ts, n


def write(outdir, prefix, ts):
    pd.DataFrame(ts, columns=NAMES).to_csv(os.path.join(outdir, f"{prefix}_parcels216.tsv"), sep="\t",
                                           index=False, float_format="%.5f")


def do_afni(ds, subs, atlas, overwrite):
    if ep is None:
        sys.exit("02_extract_parcels.py not found: keep it in the same folder as this script")
    counts = []
    for s, t, bold, fd, cens in ep.find_runs(ds, subs):
        outdir = os.path.join(OUTROOT, ds, s)
        os.makedirs(outdir, exist_ok=True)
        prefix = f"{s}_{t}"
        if not overwrite and os.path.exists(os.path.join(outdir, f"{prefix}_parcels216.tsv")):
            print(f"  {prefix}: exists, skipping")
            continue
        ts, n = means_nifti(bold, atlas)
        counts.append(dict(run=prefix, **dict(zip(NAMES, n))))
        write(outdir, prefix, ts)
        if ds == "sherlock" and t in ep.SHERLOCK_CROP:
            b, e = ep.SHERLOCK_CROP[t][int(s.split("-")[1])]
            x = ts[b:] if b >= 0 else np.vstack([np.full((-b, 3), np.nan), ts])
            if e > 0:
                x = x[:-e]
            write(outdir, f"{prefix}_crop", x)
        print(f"  {prefix}: voxels with signal {dict(zip(NAMES, n))}")
    return counts


def do_teens(subs, atlas, overwrite):
    counts = []
    base = os.path.join(em.TEENS, "derivatives")
    for s in subs or sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "sub-*"))):
        d = os.path.join(base, s, "backtothefuture")
        res = sorted(glob.glob(os.path.join(d, f"{s}.results.*")))
        procs = sorted(glob.glob(os.path.join(d, f"proc.{s}.*")))
        if not res or not procs:
            continue
        res, proc = res[-1], procs[-1]
        heads = glob.glob(os.path.join(res, "all_runs.*+tlrc.HEAD"))
        briks = glob.glob(os.path.join(res, "all_runs.*+tlrc.BRIK*"))
        if not heads or not briks:
            print(f"  {s}: all_runs not available, skipping")
            continue
        outdir = os.path.join(OUTROOT, "nndbteens", s)
        os.makedirs(outdir, exist_ok=True)
        if not overwrite and os.path.exists(os.path.join(outdir, f"{s}_runs.tsv")):
            print(f"  {s}: done before, skipping")
            continue
        mh = glob.glob(os.path.join(res, "mask_epi_anat.*+tlrc.HEAD"))[0]
        mimg = nib.load(mh)
        good = np.asarray(mimg.dataobj).squeeze().ravel(order="F") > 0
        ref = nib.Nifti1Image(np.asarray(mimg.dataobj).squeeze().astype(np.int16), mimg.affine)
        atl = np.rint(np.asarray(em.resample_nn(atlas, ref).dataobj)).astype(np.int16).ravel(order="F")
        ts, cnt = em.roi_means(em.stream_afni(briks[0], heads[0]), atl, good, 3)
        X, xlab, goodrows = em.read_xmat(os.path.join(res, "X.xmat.1D"))
        Xf = np.full((len(ts), X.shape[1]), np.nan)
        Xf[goodrows] = X
        keep = [i for i, l in enumerate(xlab) if not l.startswith("Speech")]
        Y = ts.astype(float)
        Y[np.setdiff1d(np.arange(len(Y)), goodrows)] = np.nan
        R = em.resid(Y, np.nan_to_num(Xf[:, keep]))
        runs = em.parse_proc(proc)
        start = 0
        for r in runs:
            n = r["n_tr"]
            tag = f"part-{r['raw_run']}" + (f"acq{r['acq_part']}" if r["acq_part"] else "")
            write(outdir, f"{s}_{tag}", R[start:start + n])
            start += n
        src = os.path.join(em.OUTROOT, "nndbteens", s)
        for f in glob.glob(os.path.join(src, f"{s}_*_fd.tsv")) + [os.path.join(src, f"{s}_runs.tsv")]:
            if os.path.exists(f):
                shutil.copy(f, outdir)
        counts.append(dict(run=s, **dict(zip(NAMES, cnt.astype(int)))))
        print(f"  {s}: voxels with signal {dict(zip(NAMES, cnt.astype(int)))}")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["sherlock", "filmfest", "teens"])
    p.add_argument("--lc-mask", required=True)
    p.add_argument("--lc-thr", type=float, default=0.25)
    p.add_argument("--pons", type=float, nargs=3, default=[0, -26, -36])
    p.add_argument("--v4", type=float, nargs=3, default=[0, -46, -30])
    p.add_argument("--subjects", nargs="*", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    atlas = build_atlas(a.lc_mask, a.lc_thr, a.pons, a.v4)
    counts = do_teens(a.subjects, atlas, a.overwrite) if a.dataset == "teens" else \
        do_afni(a.dataset, a.subjects, atlas, a.overwrite)
    name = "nndbteens" if a.dataset == "teens" else a.dataset
    if counts:
        pd.DataFrame(counts).to_csv(os.path.join(OUTROOT, name, "voxel_counts.tsv"), sep="\t", index=False)
    print("done:", os.path.join(OUTROOT, name))


if __name__ == "__main__":
    sys.exit(main())
