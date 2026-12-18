#!/usr/bin/env python3
# Mean time series in 216 regions (Schaefer 200 / 7 networks + Tian S1 subcortex).
# Input:
#   output/afni_preproc/ (01_preprocess_fmri.sh)
#   atlases downloaded on first run: github.com
# Output: output/parcel_ts/<dataset>/<sub>/*_parcels216.tsv, *_networks8.tsv, *_fd.tsv; output/parcel_ts/atlas/
# Run:    python3 02_extract_parcels.py sherlock|filmfest [--shift 3]

import argparse
import glob
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
import nibabel as nib
from nilearn import image

AFNI_OUT = os.environ.get("AFNI_OUT", "output/afni_preproc")
OUTROOT = os.environ.get("PARCEL_OUT", "output/parcel_ts")
TR = 1.5

SCHAEFER = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/"
            "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/")
SCH_NII = SCHAEFER + "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
SCH_CSV = SCHAEFER + ("Centroid_coordinates/"
                      "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv")
TIAN = ("https://raw.githubusercontent.com/yetianmed/subcortex/master/"
        "Group-Parcellation/3T/Subcortex-Only/")
TIAN_NII = TIAN + "Tian_Subcortex_S1_3T.nii"
TIAN_TXT = TIAN + "Tian_Subcortex_S1_3T_label.txt"
NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortex"]

SHERLOCK_CROP = {
    "task-sherlockPart1": {1: (20, 7), 2: (20, 7), 3: (20, 6), 4: (6, 13), 5: (20, 8), 6: (20, 7),
                           7: (20, 6), 8: (20, 5), 9: (20, 4), 10: (20, 6), 11: (20, 3), 12: (20, 5),
                           13: (20, 5), 14: (20, 6), 15: (20, 3), 16: (20, 5)},
    "task-sherlockPart2": {1: (20, 11), 2: (20, 7), 3: (20, 7), 4: (6, 5), 5: (20, 7), 6: (20, 7),
                           7: (20, 10), 8: (20, 7), 9: (20, 8), 10: (20, 8), 11: (20, 6), 12: (20, 7),
                           13: (20, 6), 14: (20, 4), 15: (20, 4), 16: (20, 6)},
    "task-freerecall": {1: (5, 0), 2: (3, 0), 3: (3, 0), 4: (3, 0), 5: (-9, 0), 6: (-9, 0),
                        7: (-19, 0), 8: (-12, 0), 9: (-3, 0), 10: (-5, 0), 11: (-38, 0),
                        12: (-56, 0), 13: (-34, 0), 14: (-20, 0), 15: (-15, 0), 16: (-33, 0)},
}
SHERLOCK_LEN = {"task-sherlockPart1": 946, "task-sherlockPart2": 1030}


def resample_nn(src, target):
    try:
        return image.resample_to_img(src, target, interpolation="nearest",
                                     force_resample=True, copy_header=True)
    except TypeError:
        return image.resample_to_img(src, target, interpolation="nearest")


def download(url, path):
    if not os.path.exists(path):
        print("  downloading", os.path.basename(path))
        urllib.request.urlretrieve(url, path)


def build_atlas():
    adir = os.path.join(OUTROOT, "atlas")
    os.makedirs(adir, exist_ok=True)
    out_nii = os.path.join(adir, "Schaefer200_7net_TianS1_216_MNI2mm.nii.gz")
    out_tsv = os.path.join(adir, "Schaefer200_7net_TianS1_216_labels.tsv")
    if os.path.exists(out_nii) and os.path.exists(out_tsv):
        return out_nii, pd.read_csv(out_tsv, sep="\t")

    paths = {}
    for url in (SCH_NII, SCH_CSV, TIAN_NII, TIAN_TXT):
        paths[url] = os.path.join(adir, os.path.basename(url))
        download(url, paths[url])

    sch = nib.load(paths[SCH_NII])
    tian = nib.load(paths[TIAN_NII])
    tian = resample_nn(tian, sch)
    s = np.asarray(sch.dataobj).astype(np.int16).squeeze()
    t = np.rint(np.asarray(tian.dataobj)).astype(np.int16).squeeze()
    comb = s.copy()
    sub = (t > 0) & (s == 0)
    comb[sub] = t[sub] + 200
    nib.save(nib.Nifti1Image(comb, sch.affine), out_nii)

    sch_names = pd.read_csv(paths[SCH_CSV])["ROI Name"].tolist()
    tian_names = [x.strip() for x in open(paths[TIAN_TXT]) if x.strip()]
    rows = []
    for i, n in enumerate(sch_names, start=1):
        rows.append((i, n.replace("7Networks_", ""), n.split("_")[2]))
    for i, n in enumerate(tian_names, start=201):
        rows.append((i, "SUB_" + n, "Subcortex"))
    labels = pd.DataFrame(rows, columns=["index", "name", "network"])
    assert len(labels) == 216, "expected 216 ROIs"
    labels.to_csv(out_tsv, sep="\t", index=False)
    print("  atlas saved:", out_nii)
    return out_nii, labels


def roi_means(bold_path, atlas_path, labels):
    img = nib.load(bold_path)
    atl = resample_nn(atlas_path, img)
    a = np.asarray(atl.dataobj).astype(np.int16).ravel()
    data = img.get_fdata(dtype=np.float32)
    nt = data.shape[-1]
    data = data.reshape(-1, nt)
    good = np.any(data != 0, axis=1) & np.all(np.isfinite(data), axis=1)
    ts = np.full((nt, len(labels)), np.nan, dtype=np.float32)
    cov = np.zeros(len(labels))
    for j, idx in enumerate(labels["index"].values):
        inroi = a == idx
        n_all = inroi.sum()
        use = inroi & good
        if n_all > 0:
            cov[j] = use.sum() / n_all
        if use.sum() > 0:
            ts[:, j] = data[use].mean(axis=0)
    del data
    return ts, cov


def fd_power(mot, rot_cols, trans_cols, rot_in_degrees):
    rot = mot[:, rot_cols].astype(float)
    if rot_in_degrees:
        rot = np.deg2rad(rot)
    d = np.vstack([np.zeros((1, 6)), np.abs(np.diff(np.hstack([mot[:, trans_cols], rot * 50.0]), axis=0))])
    return d.sum(axis=1)


def postprocess(ts, shift, zscore):
    if shift > 0:
        ts = np.vstack([ts[shift:], np.full((shift, ts.shape[1]), np.nan)])
    if zscore:
        ts = (ts - np.nanmean(ts, 0)) / np.nanstd(ts, 0)
    return ts


def network_means(ts, labels):
    return np.column_stack([np.nanmean(ts[:, (labels["network"] == n).values], axis=1)
                            for n in NETWORKS])


def save_run(outdir, prefix, ts, fd, labels, crop=None):
    def write(tag, x, f):
        pd.DataFrame(x, columns=labels["name"]).to_csv(
            os.path.join(outdir, f"{prefix}{tag}_parcels216.tsv"), sep="\t", index=False, float_format="%.5f")
        pd.DataFrame(network_means(x, labels), columns=NETWORKS).to_csv(
            os.path.join(outdir, f"{prefix}{tag}_networks8.tsv"), sep="\t", index=False, float_format="%.5f")
        pd.DataFrame({"fd": f}).to_csv(
            os.path.join(outdir, f"{prefix}{tag}_fd.tsv"), sep="\t", index=False, float_format="%.4f")
    write("", ts, fd)
    if crop is not None:
        b, e, target = crop
        x, f = ts, fd
        if b >= 0:
            x, f = x[b:], f[b:]
        else:
            x = np.vstack([np.full((-b, x.shape[1]), np.nan), x])
            f = np.concatenate([np.full(-b, np.nan), f])
        if e > 0:
            x, f = x[:-e], f[:-e]
        if target is not None and len(x) != target:
            print(f"    WARNING: cropped length {len(x)} != expected {target}")
        write("_crop", x, f)


def find_runs(ds, subjects):
    if ds in ("sherlock", "filmfest"):
        base = os.path.join(AFNI_OUT, ds)
        subs = subjects or sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "sub-*")))
        for s in subs:
            if not os.path.exists(os.path.join(base, s, "DONE")):
                print(f"  {s}: 01_preprocess_fmri.sh not finished, skipping")
                continue
            runs = pd.read_csv(os.path.join(base, s, f"{s}_runs.tsv"), sep="\t")
            for t in runs["task"]:
                bold = os.path.join(base, s, f"{s}_{t}_errts_MNI3mm.nii.gz")
                mot = np.loadtxt(os.path.join(base, s, f"{s}_{t}_motion.1D"), ndmin=2)
                fd = fd_power(mot, [0, 1, 2], [3, 4, 5], rot_in_degrees=True)
                yield s, t, bold, fd, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["sherlock", "filmfest"])
    p.add_argument("--subjects", nargs="*", default=None, help="e.g. sub-01 sub-02 (default: all)")
    p.add_argument("--shift", type=int, default=0, help="shift data earlier by N TRs (3 in the paper)")
    p.add_argument("--zscore", action="store_true", help="z-score each ROI over time within run")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    print("Building / loading atlas ...")
    atlas, labels = build_atlas()
    outbase = os.path.join(OUTROOT, args.dataset)
    os.makedirs(outbase, exist_ok=True)
    cov_rows = []

    n = 0
    for s, t, bold, fd, cens in find_runs(args.dataset, args.subjects):
        outdir = os.path.join(outbase, s)
        os.makedirs(outdir, exist_ok=True)
        prefix = f"{s}_{t}"
        if not args.overwrite and os.path.exists(os.path.join(outdir, f"{prefix}_parcels216.tsv")):
            print(f"  {prefix}: exists, skipping (use --overwrite)")
            continue
        print(f"  {prefix}")
        ts, cov = roi_means(bold, atlas, labels)
        if cens is not None and len(cens) == len(ts):
            ts[cens == 0] = np.nan
        if fd is None or len(fd) != len(ts):
            fd = np.full(len(ts), np.nan)
        low = labels["name"][cov < 0.5].tolist()
        if low:
            print(f"    note: {len(low)} ROIs have <50% voxel coverage: {', '.join(low[:6])}"
                  + (" ..." if len(low) > 6 else ""))
        ts = postprocess(ts, args.shift, args.zscore)
        crop = None
        if args.dataset == "sherlock" and t in SHERLOCK_CROP:
            num = int(s.split("-")[1])
            b, e = SHERLOCK_CROP[t][num]
            crop = (b, e, SHERLOCK_LEN.get(t))
        save_run(outdir, prefix, ts, fd, labels, crop)
        cov_rows.append(pd.Series(cov, index=labels["name"], name=prefix))
        n += 1

    if cov_rows:
        covf = os.path.join(outbase, "roi_coverage.tsv")
        new = pd.DataFrame(cov_rows)
        if os.path.exists(covf):
            old = pd.read_csv(covf, sep="\t", index_col=0)
            new = pd.concat([old[~old.index.isin(new.index)], new])
        new.to_csv(covf, sep="\t", float_format="%.3f")
    print(f"Done: {n} runs written to {outbase}")


if __name__ == "__main__":
    sys.exit(main())
