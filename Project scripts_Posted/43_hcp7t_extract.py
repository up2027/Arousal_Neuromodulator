#!/usr/bin/env python3
# HCP 7T region time series, pupil and motion per run.
# Input:
#   data/hcp7t/ (42)
#   data/hcp7t/resources: Schaefer 200 dlabel (CBIG), clip timing and subject lists (HCP)
#   output/parcel_ts/atlas (02), output/parcel_ts_brainstem/atlas (38)
# Output: output/parcel_ts/hcp7t/
# Run:    python3 43_hcp7t_extract.py test|all


import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import nibabel as nib

RAW = "data/hcp7t"
RES = "data/hcp7t/resources"
OUT = "output/parcel_ts/hcp7t"
ATL216 = "output/parcel_ts/atlas/Schaefer200_7net_TianS1_216_MNI2mm.nii.gz"
BSTEM = "output/parcel_ts_brainstem/atlas/brainstem3_MNI2mm.nii.gz"
DLABEL = os.path.join(RES, "Schaefer2018_200Parcels_7Networks_order.dlabel.nii")
RUNS = ["MOVIE1_7T_AP", "MOVIE2_7T_PA", "MOVIE3_7T_PA", "MOVIE4_7T_AP"]


def load_dlabel(path):
    try:
        return nib.load(path)
    except Exception:
        fixed = path.replace(".dlabel.nii", "_pixfix.dlabel.nii")
        if not os.path.exists(fixed):
            raw = bytearray(open(path, "rb").read())
            pix = np.frombuffer(bytes(raw[104:168]), dtype="<f8").copy()
            pix[pix <= 0] = 1.0
            raw[104:168] = pix.astype("<f8").tobytes()
            open(fixed, "wb").write(raw)
        return nib.load(fixed)


def surface_labels():
    d = load_dlabel(DLABEL)
    lab = np.asarray(d.get_fdata()).ravel().astype(int)
    out = {}
    for name, slc, bm in d.header.get_axis(1).iter_structures():
        out[name] = dict(zip(bm.vertex, lab[slc]))
    return out


def vol_lookup(path, ijk, aff):
    img = nib.load(path)
    dat = np.asarray(img.dataobj)
    xyz = nib.affines.apply_affine(aff, ijk)
    v = np.rint(nib.affines.apply_affine(np.linalg.inv(img.affine), xyz)).astype(int)
    ok = np.all((v >= 0) & (v < dat.shape[:3]), axis=1)
    o = np.zeros(len(v), int)
    o[ok] = np.rint(dat[v[ok, 0], v[ok, 1], v[ok, 2]]).astype(int)
    return o


_MAP = {}


def grayordinate_labels(img):
    ax = img.header.get_axis(1)
    key = ax.size
    if key in _MAP:
        return _MAP[key]
    surf = surface_labels()
    lab = np.zeros(ax.size, int)
    bs = np.zeros(ax.size, int)
    for name, slc, bm in ax.iter_structures():
        idx = np.arange(ax.size)[slc]
        if name in surf:
            lab[idx] = [surf[name].get(v, 0) for v in bm.vertex]
        else:
            t = vol_lookup(ATL216, bm.voxel, ax.affine)
            lab[idx] = np.where(t > 200, t, 0)
            bs[idx] = vol_lookup(BSTEM, bm.voxel, ax.affine)
    _MAP[key] = (lab, bs)
    return lab, bs


def read_pupil(asc, n_tr):
    t, p, x, y, pulses, blinks = [], [], [], [], [], []
    started = False
    for line in open(asc, errors="replace"):
        c = line.split()
        if not c:
            continue
        if c[0] == "START":
            started = True
        if started and c[0].isdigit() and len(c) >= 4:
            t.append(int(c[0]))
            try:
                x.append(float(c[1])); y.append(float(c[2])); p.append(float(c[3]))
            except ValueError:
                x.append(np.nan); y.append(np.nan); p.append(np.nan)
        elif c[0] == "MSG" and len(c) >= 4 and c[2] == "TRIALID":
            pulses.append(int(c[1]))
        elif c[0] == "EBLINK" and len(c) >= 5:
            blinks.append((int(c[2]), int(c[3])))
    t = np.array(t); p = np.array(p); x = np.array(x); y = np.array(y)
    p[p <= 0] = np.nan
    for s, e in blinks:
        p[(t >= s - 100) & (t <= e + 100)] = np.nan
    pulses = np.array(pulses)
    res = np.full((n_tr, 4), np.nan)
    for k in range(min(n_tr, len(pulses))):
        a = pulses[k]
        b = pulses[k + 1] if k + 1 < len(pulses) else a + 1000
        i0, i1 = np.searchsorted(t, a), np.searchsorted(t, b)
        if i1 <= i0:
            continue
        seg = p[i0:i1]
        v = np.isfinite(seg)
        res[k] = [np.nanmean(seg) if v.any() else np.nan, v.mean(), np.nanmean(x[i0:i1]), np.nanmean(y[i0:i1])]
    return res, len(pulses)


def clip_table():
    import re
    tab, cur = {}, None
    for line in open(os.path.join(RES, "HCP_7T_Movie_Clip_Timing.csv"), errors="replace"):
        m = re.search(r"MOVIE(\d)", line, re.I)
        if m:
            cur = int(m.group(1))
        nums = re.findall(r"-?\d+(?:\.\d+)?", line.replace("MOVIE", "").replace("movie", ""))
        f = [x.strip() for x in line.strip().split(",") if x.strip() != ""]
        vals = []
        for x in f:
            try:
                vals.append(float(x))
            except ValueError:
                pass
        if len(vals) >= 3:
            blk = vals[0]
            mv = int(blk) if blk >= 1 else cur
            if mv is None:
                continue
            k = int(round((blk - int(blk)) * 10)) if blk >= 1 else 0
            tab.setdefault(mv, []).append((k, vals[1], vals[2]))
    return tab


_CLIPS = {}


def clip_labels(run, n_tr):
    if not _CLIPS:
        _CLIPS.update(clip_table())
    clip = np.zeros(n_tr, int); ctr = np.full(n_tr, -1)
    k = np.arange(n_tr)
    for cid, on, off in _CLIPS.get(int(run[5]), []):
        if cid == 0:
            continue
        m = (k >= np.ceil(on)) & (k + 1 <= off)
        clip[m] = cid; ctr[m] = np.arange(m.sum())
    return clip, ctr


def version_of(sub):
    for v in ["V1", "V2"]:
        f = os.path.join(RES, f"HCP_7T_movie_{v}_ReleasedSubjs.csv")
        if os.path.exists(f) and sub in open(f).read():
            return v
    return "NA"


def fd(path):
    m = np.loadtxt(path)
    d = np.abs(m[:, 6:12]) if m.shape[1] >= 12 else np.abs(np.diff(m[:, :6], axis=0, prepend=m[:1, :6]))
    return d[:, :3].sum(1) + (np.deg2rad(d[:, 3:6]) * 50).sum(1)


def do_sub(sub, verbose=False):
    od = os.path.join(OUT, sub)
    if (os.path.exists(os.path.join(od, f"{sub}_{RUNS[-1]}_extra.tsv")) or
            os.path.exists(os.path.join(od, "done.txt"))) and not verbose:
        return []
    os.makedirs(od, exist_ok=True)
    rows = []
    for run in RUNS:
        rd = os.path.join(RAW, sub, "Results", f"tfMRI_{run}")
        f = os.path.join(rd, f"tfMRI_{run}_Atlas_MSMAll_hp2000_clean.dtseries.nii")
        if not os.path.exists(f):
            rows.append(dict(sub=sub, run=run, status="missing dtseries")); continue
        img = nib.load(f)
        X = np.asarray(img.get_fdata(dtype=np.float32))
        n = X.shape[0]
        lab, bs = grayordinate_labels(img)
        P = np.column_stack([X[:, lab == k].mean(1) if (lab == k).any() else np.full(n, np.nan) for k in range(1, 217)])
        pd.DataFrame(P, columns=[f"roi_{k}" for k in range(1, 217)]).to_csv(
            os.path.join(od, f"{sub}_{run}_parcels216.tsv"), sep="\t", index=False, float_format="%.4f")
        u = run.replace("_7T_", "_")
        asc = glob.glob(os.path.join(RAW, sub, "LINKED_DATA", f"tfMRI_{u}", "EYETRACKER", "*.asc"))
        pup, npulse = read_pupil(asc[0], n) if asc else (np.full((n, 4), np.nan), 0)
        clip, ctr = clip_labels(run, n)
        mv = os.path.join(rd, "Movement_Regressors.txt")
        E = pd.DataFrame(dict(tr=np.arange(n), clip=clip, clip_tr=ctr, version=version_of(sub),
                              pupil=pup[:, 0], pupil_valid=pup[:, 1], gaze_x=pup[:, 2], gaze_y=pup[:, 3],
                              fd=fd(mv)[:n] if os.path.exists(mv) else np.nan,
                              lc=X[:, bs == 1].mean(1) if (bs == 1).any() else np.nan,
                              pons=X[:, bs == 2].mean(1) if (bs == 2).any() else np.nan))
        E.to_csv(os.path.join(od, f"{sub}_{run}_extra.tsv"), sep="\t", index=False, float_format="%.4f")
        r = dict(sub=sub, run=run, status="ok", n_tr=n, n_pulses=npulse, version=E.version[0],
                 clip_trs=int((clip > 0).sum()), n_clips=int(len(set(clip)) - (0 in clip)),
                 pupil_valid=float(np.nanmean(pup[:, 1])), fd_mean=float(np.nanmean(E.fd)),
                 lc_vox=int((bs == 1).sum()), pons_vox=int((bs == 2).sum()),
                 empty_rois=int(np.isnan(P).all(0).sum()))
        rows.append(r)
        if verbose:
            print(r, flush=True)
    open(os.path.join(od, "done.txt"), "w").write("\n".join(f"{r['run']} {r['status']}" for r in rows) + "\n")
    return rows


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    for f in [DLABEL, ATL216, BSTEM, os.path.join(RES, "HCP_7T_Movie_Clip_Timing.csv")]:
        print(("found   " if os.path.exists(f) else "MISSING ") + f)
    subs = [s.strip() for s in open(os.path.join(RAW, "subjects_7t.txt")) if s.strip()]
    nrun = {s: len(glob.glob(os.path.join(RAW, s, "Results", "*", "*dtseries.nii"))) for s in subs}
    done = [s for s in subs if nrun[s] >= 2]
    print("viewers by number of downloaded runs:", pd.Series(nrun).value_counts().sort_index().to_dict())
    os.makedirs(OUT, exist_ok=True)
    if mode == "test":
        rows = do_sub(done[0], verbose=True)
        e = pd.read_csv(os.path.join(OUT, done[0], f"{done[0]}_{RUNS[0]}_extra.tsv"), sep="\t")
        print(e.groupby("clip").agg(n_tr=("tr", "size"), first_tr=("tr", "min"), pupil=("pupil", "mean"),
                                    valid=("pupil_valid", "mean")).round(2).to_string())
        p = pd.read_csv(os.path.join(OUT, done[0], f"{done[0]}_{RUNS[0]}_parcels216.tsv"), sep="\t")
        print("region series shape", p.shape, "| SD of first 5 regions", p.iloc[:, :5].std().round(1).tolist())
    else:
        print(f"{len(done)} of {len(subs)} viewers have >= 2 runs downloaded", flush=True)
        with Pool(6) as pool:
            rows = sum(pool.map(do_sub, done), [])
        f = os.path.join(OUT, "hcp7t_extract_summary.tsv")
        old = pd.read_csv(f, sep="\t") if os.path.exists(f) else pd.DataFrame()
        S = pd.concat([old, pd.DataFrame(rows)]).drop_duplicates(["sub", "run"], keep="last")
        S.to_csv(f, sep="\t", index=False, float_format="%.4f")
        print(S.groupby("run")[["n_tr", "clip_trs", "pupil_valid", "fd_mean"]].mean().round(3).to_string())
        print(f"{S['sub'].nunique()} viewers in {f}")


if __name__ == "__main__":
    main()
