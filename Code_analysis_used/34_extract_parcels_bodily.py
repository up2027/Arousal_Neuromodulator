#!/usr/bin/env python3
# Region time series for NNDb-Teens and Emo-FilM (216 and 208 regions).
# Input:
#   data/openneuro/ds008714_nndbteens, ds004892_emofilm (33)
#   output/parcel_ts/atlas (02)
#   data/repos/GeneralizedArousal (208-region atlas)
# Output: output/parcel_ts/nndbteens/, output/parcel_ts/emofilm/
# Run:    python3 34_extract_parcels_bodily.py teens|emofilm


import argparse
import glob
import gzip
import os
import re
import sys

import numpy as np
import pandas as pd
import nibabel as nib
from nilearn import image

ROOT = "data"
TEENS = os.path.join(ROOT, "openneuro/ds008714_nndbteens")
EMO = os.path.join(ROOT, "openneuro/ds004892_emofilm")
OUTROOT = os.environ.get("PARCEL_OUT", os.path.join("output", "parcel_ts"))
ATLAS = os.path.join(OUTROOT, "atlas/Schaefer200_7net_TianS1_216_MNI2mm.nii.gz")
LABELS = os.path.join(OUTROOT, "atlas/Schaefer200_7net_TianS1_216_labels.tsv")
NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Subcortex"]
EMO_TR = 1.3
GA_ATLAS = os.path.join("data", "repos/GeneralizedArousal/3_atlases/Schaefer/"
                              "Schaefer200_17N_plus_8ROIs_208Parcels.nii.gz")
GA_N = 208


def resample_nn(src, target):
    try:
        return image.resample_to_img(src, target, interpolation="nearest",
                                     force_resample=True, copy_header=True)
    except TypeError:
        return image.resample_to_img(src, target, interpolation="nearest")


def afni_head(path):
    txt = open(path).read()
    out = {}
    for m in re.finditer(r"type\s*=\s*(\S+)\s*\n\s*name\s*=\s*(\S+)\s*\n\s*count\s*=\s*(\d+)\s*\n(.*?)(?=\n\s*type\s*=|\Z)",
                         txt, re.S):
        typ, name, body = m.group(1), m.group(2), m.group(4)
        if typ == "string-attribute":
            out[name] = body.strip().lstrip("'").rstrip("~")
        elif typ == "integer-attribute":
            out[name] = [int(x) for x in body.split()]
        else:
            out[name] = [float(x) for x in body.split()]
    return out


def stream_afni(brik, head):
    h = afni_head(head)
    nx, ny, nz = h["DATASET_DIMENSIONS"][:3]
    types = h["BRICK_TYPES"]
    facs = h.get("BRICK_FLOAT_FACS", [0.0] * len(types))
    order = "<" if h.get("BYTEORDER_STRING", "LSB_FIRST").startswith("LSB") else ">"
    code = {0: "u1", 1: "i2", 3: "f4", 5: "c8"}
    nvox = nx * ny * nz
    op = gzip.open if brik.endswith(".gz") else open
    with op(brik, "rb") as f:
        for t, ty in enumerate(types):
            dt = np.dtype(order + code[ty])
            buf = f.read(nvox * dt.itemsize)
            if len(buf) < nvox * dt.itemsize:
                raise IOError(f"{brik}: file ended at volume {t} of {len(types)}")
            v = np.frombuffer(buf, dtype=dt).astype(np.float32)
            if facs[t]:
                v = v * facs[t]
            yield v


def stream_nifti(path):
    img = nib.load(path)
    hdr = img.header
    nx, ny, nz, nt = img.shape[:4]
    dt = hdr.get_data_dtype()
    off = int(img.dataobj.offset)
    slope, inter = img.dataobj.slope, img.dataobj.inter
    nvox = nx * ny * nz
    with gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb") as f:
        f.read(off)
        for t in range(nt):
            v = np.frombuffer(f.read(nvox * dt.itemsize), dtype=dt).astype(np.float32)
            if (slope, inter) != (1.0, 0.0):
                v = v * slope + inter
            yield v


def roi_means(volumes, atl_flat, good, nroi, atl2=None, nroi2=0):
    lab = np.where(good, atl_flat, 0).astype(np.int64)
    cnt = np.bincount(lab, minlength=nroi + 1).astype(float)
    rows, rows2 = [], []
    if atl2 is not None:
        lab2 = np.where(good, atl2, 0).astype(np.int64)
        cnt2 = np.bincount(lab2, minlength=nroi2 + 1).astype(float)
    for v in volumes:
        ok = np.isfinite(v)
        s = np.bincount(lab[ok], weights=v[ok], minlength=nroi + 1)
        rows.append(s[1:] / np.where(cnt[1:] > 0, cnt[1:], np.nan))
        if atl2 is not None:
            s2 = np.bincount(lab2[ok], weights=v[ok], minlength=nroi2 + 1)
            rows2.append(s2[1:] / np.where(cnt2[1:] > 0, cnt2[1:], np.nan))
    if atl2 is None:
        return np.array(rows, dtype=np.float32), cnt[1:]
    return np.array(rows, dtype=np.float32), cnt[1:], np.array(rows2, dtype=np.float32)


def atlas_on_grid(ref_img, labels, path=None):
    atl = resample_nn(path or ATLAS, ref_img)
    return np.rint(np.asarray(atl.dataobj)).astype(np.int16).ravel(order="F")


def save_ga(outdir, prefix, ts):
    pd.DataFrame(ts, columns=[f"roi{j + 1:03d}" for j in range(GA_N)]).to_csv(
        os.path.join(outdir, f"{prefix}_ga208.tsv"), sep="\t", index=False, float_format="%.5f")


def network_means(ts, labels):
    return np.column_stack([np.nanmean(ts[:, (labels["network"] == n).values], axis=1)
                            for n in NETWORKS])


def save(outdir, prefix, ts, fd, labels):
    pd.DataFrame(ts, columns=labels["name"]).to_csv(
        os.path.join(outdir, f"{prefix}_parcels216.tsv"), sep="\t", index=False, float_format="%.5f")
    pd.DataFrame(network_means(ts, labels), columns=NETWORKS).to_csv(
        os.path.join(outdir, f"{prefix}_networks8.tsv"), sep="\t", index=False, float_format="%.5f")
    pd.DataFrame({"fd": fd}).to_csv(os.path.join(outdir, f"{prefix}_fd.tsv"), sep="\t",
                                    index=False, float_format="%.4f")


def fd_afni(dfile):
    m = np.loadtxt(dfile, ndmin=2)
    rot = np.deg2rad(m[:, :3]) * 50.0
    d = np.abs(np.diff(np.hstack([m[:, 3:6], rot]), axis=0))
    return np.concatenate([[0.0], d.sum(1)])


def read_xmat(path):
    lab, good = None, None
    for line in open(path):
        if not line.startswith("#"):
            break
        if "ColumnLabels" in line:
            lab = [x.strip() for x in line.split('"')[1].split(";")]
        if "GoodList" in line:
            good = []
            for part in line.split('"')[1].split(","):
                if ".." in part:
                    a, b = part.split("..")
                    good += list(range(int(a), int(b) + 1))
                else:
                    good.append(int(part))
    X = np.loadtxt(path, comments="#", ndmin=2)
    return X, lab, np.array(good) if good is not None else np.arange(len(X))


def parse_proc(path):
    txt = open(path).read()
    runs = []
    for m in re.finditer(r"3dTcat -prefix \$output_dir/pb00\.\$subj\.r(\d+)\.tcat\s*\\\s*\n\s*(\S+)", txt):
        src = m.group(2)
        raw = re.search(r"run-(\d+)", src)
        part = re.search(r"acq-part(\d+)", src)
        drop = re.search(r"\[(\d+)\.\.\$\]", src)
        runs.append(dict(kept=int(m.group(1)), raw_run=int(raw.group(1)) if raw else -1,
                         acq_part=int(part.group(1)) if part else 0,
                         dropped_trs=int(drop.group(1)) if drop else 0))
    trc = re.search(r"set tr_counts = \(([\d\s]+)\)", txt)
    counts = [int(x) for x in trc.group(1).split()] if trc else []
    for r, n in zip(runs, counts):
        r["n_tr"] = n
    return runs


def resid(Y, X):
    ok = np.all(np.isfinite(Y), axis=1)
    B, *_ = np.linalg.lstsq(X[ok], Y[ok], rcond=None)
    R = Y - X @ B
    R[~ok] = np.nan
    return R


def do_teens(subs, labels, overwrite):
    outbase = os.path.join(OUTROOT, "nndbteens")
    cov_rows = []
    allsubs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(TEENS, "derivatives", "sub-*")))
    for s in subs or allsubs:
        d = os.path.join(TEENS, "derivatives", s, "backtothefuture")
        res = sorted(glob.glob(os.path.join(d, f"{s}.results.*")))
        procs = sorted(glob.glob(os.path.join(d, f"proc.{s}.*")))
        if not res or not procs:
            print(f"  {s}: no results folder / proc script, skipping")
            continue
        res, proc = res[-1], procs[-1]
        num = s.split("-")[1]
        heads = glob.glob(os.path.join(res, "all_runs.*+tlrc.HEAD"))
        briks = glob.glob(os.path.join(res, "all_runs.*+tlrc.BRIK*"))
        if not heads or not briks:
            print(f"  {s}: all_runs not downloaded, skipping")
            continue
        outdir = os.path.join(outbase, s)
        os.makedirs(outdir, exist_ok=True)
        if not overwrite and os.path.exists(os.path.join(outdir, f"{s}_runs.tsv")):
            print(f"  {s}: done before, skipping (use --overwrite)")
            continue
        print(f"  {s}: {os.path.basename(res)}")
        runs = parse_proc(proc)
        mask_head = glob.glob(os.path.join(res, "mask_epi_anat.*+tlrc.HEAD"))[0]
        mimg = nib.load(mask_head)
        good = np.asarray(mimg.dataobj).squeeze().ravel(order="F") > 0
        atl = atlas_on_grid(nib.Nifti1Image(np.asarray(mimg.dataobj).squeeze().astype(np.int16),
                                            mimg.affine), labels)
        h = afni_head(heads[0])
        if h["DATASET_DIMENSIONS"][:3] != list(mimg.shape[:3]):
            raise ValueError(f"{s}: mask and all_runs grids differ")
        ga = atlas_on_grid(nib.Nifti1Image(np.asarray(mimg.dataobj).squeeze().astype(np.int16),
                                           mimg.affine), labels, GA_ATLAS)
        ts, cnt, ts_ga = roi_means(stream_afni(briks[0], heads[0]), atl, good, len(labels), ga, GA_N)
        nall = np.bincount(atl.astype(np.int64), minlength=len(labels) + 1)[1:]
        cov = cnt / np.where(nall > 0, nall, np.nan)
        X, xlab, goodrows = read_xmat(os.path.join(res, "X.xmat.1D"))
        Xfull = np.full((len(ts), X.shape[1]), np.nan)
        Xfull[goodrows] = X
        keep = [i for i, l in enumerate(xlab) if not l.startswith("Speech")]
        Y = ts.astype(float)
        Y[np.setdiff1d(np.arange(len(Y)), goodrows)] = np.nan
        Xk = np.nan_to_num(Xfull[:, keep])
        Xs = np.nan_to_num(Xfull)
        R = resid(Y, Xk)
        Rs = resid(Y, Xs)
        Yg = ts_ga.astype(float)
        Yg[np.setdiff1d(np.arange(len(Yg)), goodrows)] = np.nan
        Rg = resid(Yg, Xk)
        fdf = os.path.join(res, "dfile_rall.1D")
        fd = fd_afni(fdf) if os.path.exists(fdf) else np.full(len(ts), np.nan)
        if len(fd) != len(ts):
            fd = np.full(len(ts), np.nan)
        start = 0
        rows = []
        for r in runs:
            n = r["n_tr"]
            sl = slice(start, start + n)
            tag = f"part-{r['raw_run']}" + (f"acq{r['acq_part']}" if r["acq_part"] else "")
            save(outdir, f"{s}_{tag}", R[sl], fd[sl], labels)
            save(outdir, f"{s}_{tag}_speechreg", Rs[sl], fd[sl], labels)
            save_ga(outdir, f"{s}_{tag}", Rg[sl])
            rows.append(dict(sub=s, run=tag, **r, first_volume_index0=r["dropped_trs"],
                             start_in_all_runs=start))
            start += n
        if start != len(ts):
            print(f"    WARNING: run lengths sum to {start}, all_runs has {len(ts)} TRs")
        pd.DataFrame(rows).to_csv(os.path.join(outdir, f"{s}_runs.tsv"), sep="\t", index=False)
        cov_rows.append(pd.Series(cov, index=labels["name"], name=s))
        low = (cov < 0.5).sum()
        print(f"    runs {[x['run'] for x in rows]}, TRs {[x['n_tr'] for x in rows]}, "
              f"dropped {[x['dropped_trs'] for x in rows]}, ROIs <50% coverage: {low}")
    return outbase, cov_rows


_TIMING = {}


def film_timing_from_others(film):
    if film not in _TIMING:
        on, du = [], []
        for ev in glob.glob(os.path.join(EMO, "sub-S*", "ses-*", "func", f"*_task-scan_acq-{film}_events.tsv")):
            e = pd.read_csv(ev, sep="\t")
            e = e[e["trial_type"] == "film"]
            if len(e):
                on.append(float(e["onset"].iloc[0]))
                du.append(float(e["duration"].iloc[0]))
        _TIMING[film] = (float(np.median(on)), float(np.median(du))) if on else (np.nan, np.nan)
    return _TIMING[film]


def do_emo(subs, labels, overwrite):
    outbase = os.path.join(OUTROOT, "emofilm")
    pre = os.path.join(EMO, "derivatives", "preprocessing")
    cov_rows = []
    atl = None
    allsubs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(pre, "sub-S*")))
    for s in subs or allsubs:
        files = sorted(glob.glob(os.path.join(pre, s, "ses-*", "func", "*space-MNI_desc-ppres_bold.nii.gz")))
        files = [f for f in files if "task-Rest" not in f]
        if not files:
            print(f"  {s}: no files")
            continue
        outdir = os.path.join(outbase, s)
        os.makedirs(outdir, exist_ok=True)
        rows = []
        for f in files:
            film = re.search(r"task-([A-Za-z]+)_", os.path.basename(f)).group(1)
            ses = re.search(r"(ses-\d+)", f).group(1)
            prefix = f"{s}_{film}"
            ev = os.path.join(EMO, s, ses, "func", f"{s}_{ses}_task-scan_acq-{film}_events.tsv")
            on = du = np.nan
            src = "events"
            if os.path.exists(ev):
                e = pd.read_csv(ev, sep="\t")
                e = e[e["trial_type"] == "film"]
                if len(e):
                    on, du = float(e["onset"].iloc[0]), float(e["duration"].iloc[0])
            if on != on:
                on, du = film_timing_from_others(film)
                src = "median of other viewers"
            img = nib.load(f)
            nt = img.shape[3]
            rows.append(dict(sub=s, run=film, session=ses, n_tr=nt, tr=EMO_TR, timing_source=src, film_onset_s=on,
                             film_dur_s=du, film_first_tr=int(np.round(on / EMO_TR)) if on == on else -1,
                             film_n_tr=int(np.round(du / EMO_TR)) if du == du else -1))
            if not overwrite and os.path.exists(os.path.join(outdir, f"{prefix}_parcels216.tsv")):
                print(f"  {prefix}: exists, skipping")
                continue
            print(f"  {prefix} ({nt} TRs, film starts {on:.1f} s)")
            ref = nib.Nifti1Image(np.zeros(img.shape[:3], np.int16), img.affine)
            if atl is None or atl.size != np.prod(img.shape[:3]):
                atl = atlas_on_grid(ref, labels)
                ga = atlas_on_grid(ref, labels, GA_ATLAS)
            first = next(stream_nifti(f))
            gen = stream_nifti(f)
            good = first != 0
            ts, cnt, ts_ga = roi_means(gen, atl, good, len(labels), ga, GA_N)
            nall = np.bincount(atl.astype(np.int64), minlength=len(labels) + 1)[1:]
            cov_rows.append(pd.Series(cnt / np.where(nall > 0, nall, np.nan), index=labels["name"], name=prefix))
            save(outdir, prefix, ts, np.full(len(ts), np.nan), labels)
            save_ga(outdir, prefix, ts_ga)
        pd.DataFrame(rows).to_csv(os.path.join(outdir, f"{s}_runs.tsv"), sep="\t", index=False)
    return outbase, cov_rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["teens", "emofilm"])
    p.add_argument("--subjects", nargs="*", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if not os.path.exists(ATLAS):
        sys.exit(f"atlas not found: {ATLAS} (run 02_extract_parcels.py once, it builds the atlas)")
    if not os.path.exists(GA_ATLAS):
        sys.exit(f"CPM atlas not found: {GA_ATLAS} (14_decoded_arousal.py clones it)")
    labels = pd.read_csv(LABELS, sep="\t")
    fn = do_teens if a.dataset == "teens" else do_emo
    outbase, cov_rows = fn(a.subjects, labels, a.overwrite)
    if cov_rows:
        covf = os.path.join(outbase, "roi_coverage.tsv")
        new = pd.DataFrame(cov_rows)
        if os.path.exists(covf):
            old = pd.read_csv(covf, sep="\t", index_col=0)
            new = pd.concat([old[~old.index.isin(new.index)], new])
        new.to_csv(covf, sep="\t", float_format="%.3f")
    print("done:", outbase)


if __name__ == "__main__":
    sys.exit(main())
