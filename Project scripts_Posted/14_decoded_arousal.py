#!/usr/bin/env python3
# Decoded arousal: connectome-based arousal models applied to sliding-window FC.
# Input:
#   output/afni_preproc/ (01)
#   data/repos/GeneralizedArousal (models and 208-region atlas)
#   output/events_<dataset>.tsv (03)
# Output: output/parcel_ts/<dataset>/*_ga208.tsv, output/cpm_tc/, output/cpm_events_<dataset>.tsv
# Run:    python3 14_decoded_arousal.py extract|score sherlock|filmfest


import argparse
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

AFNI_OUT = "output/afni_preproc"
PARCEL_DIR = "output/parcel_ts"
OUT_DIR = "output"
REPO = os.path.join("data", "repos", "GeneralizedArousal")
REPO_URL = "https://github.com/kannonb7/GeneralizedArousal.git"
ATLAS = os.path.join(REPO, "3_atlases", "Schaefer", "Schaefer200_17N_plus_8ROIs_208Parcels.nii.gz")
MODELS = ["Pupil_Rest", "EEG_Rest", "Pupil_Story", "Movies"]
NROI = 208
TR = {"sherlock": 1.5, "filmfest": 1.5}
SHIFT = {"sherlock": 3, "filmfest": 3}
MIN_TR = 5
N_PERM = 10000
SHERLOCK_CROP = {
    "task-sherlockPart1": {1: (20, 7), 2: (20, 7), 3: (20, 6), 4: (6, 13), 5: (20, 8), 6: (20, 7),
                           7: (20, 6), 8: (20, 5), 9: (20, 4), 10: (20, 6), 11: (20, 3), 12: (20, 5),
                           13: (20, 5), 14: (20, 6), 15: (20, 3), 16: (20, 5)},
    "task-sherlockPart2": {1: (20, 11), 2: (20, 7), 3: (20, 7), 4: (6, 5), 5: (20, 7), 6: (20, 7),
                           7: (20, 10), 8: (20, 7), 9: (20, 8), 10: (20, 8), 11: (20, 6), 12: (20, 7),
                           13: (20, 6), 14: (20, 4), 15: (20, 4), 16: (20, 6)},
}


def get_repo():
    if not os.path.exists(ATLAS):
        os.makedirs(os.path.dirname(REPO), exist_ok=True)
        print("Cloning", REPO_URL, "->", REPO)
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO], check=True)
    W = {}
    for m in MODELS:
        w = np.load(os.path.join(REPO, "0_CPMs", f"{m}_binarized_weights_Schaefer_0.05.npy")).astype(float)
        assert len(w) == NROI * (NROI - 1) // 2, f"{m}: unexpected length {len(w)}"
        W[m] = w
    return W


def roi_means(bold_path):
    import nibabel as nib
    from nilearn import image
    img = nib.load(bold_path)
    try:
        atl = image.resample_to_img(ATLAS, img, interpolation="nearest", force_resample=True, copy_header=True)
    except TypeError:
        atl = image.resample_to_img(ATLAS, img, interpolation="nearest")
    a = np.rint(np.asarray(atl.dataobj)).astype(np.int16).ravel()
    data = img.get_fdata(dtype=np.float32)
    nt = data.shape[-1]
    data = data.reshape(-1, nt)
    good = np.any(data != 0, axis=1) & np.all(np.isfinite(data), axis=1)
    ts = np.full((nt, NROI), np.nan, dtype=np.float32)
    for j in range(NROI):
        use = (a == j + 1) & good
        if use.sum() > 0:
            ts[:, j] = data[use].mean(axis=0)
    return ts


def crop(x, b, e):
    if b >= 0:
        x = x[b:]
    else:
        x = np.vstack([np.full((-b, x.shape[1]), np.nan), x])
    return x[:-e] if e > 0 else x


def find_runs(ds, subjects):
    if ds == "sherlock":
        base = os.path.join(AFNI_OUT, ds)
        subs = subjects or sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "sub-*")))
        for s in subs:
            if not os.path.exists(os.path.join(base, s, "DONE")):
                print(f"  {s}: 01_preprocess_fmri.sh not finished, skipping")
                continue
            for t in SHERLOCK_CROP:
                bold = os.path.join(base, s, f"{s}_{t}_errts_MNI3mm.nii.gz")
                if os.path.exists(bold):
                    yield s, t, bold, None, SHERLOCK_CROP[t][int(s.split("-")[1])]
    elif ds == "filmfest":
        base = os.path.join(AFNI_OUT, ds)
        subs = subjects or sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "sub-*")))
        for s in subs:
            if not os.path.exists(os.path.join(base, s, "DONE")):
                print(f"  {s}: 01_preprocess_fmri.sh not finished, skipping")
                continue
            runs = pd.read_csv(os.path.join(base, s, f"{s}_runs.tsv"), sep="\t")
            for t in runs["task"]:
                bold = os.path.join(base, s, f"{s}_{t}_errts_MNI3mm.nii.gz")
                if str(t).startswith("task-movie") and os.path.exists(bold):
                    yield s, t, bold, None, None


def ts_path(ds, s, run):
    tag = "_crop" if ds == "sherlock" else ""
    return os.path.join(PARCEL_DIR, ds, s, f"{s}_{run}{tag}_ga208.tsv")


def do_extract(ds, subjects, overwrite):
    get_repo()
    n = 0
    for s, run, bold, cens, cr in find_runs(ds, subjects):
        out = ts_path(ds, s, run)
        if os.path.exists(out) and not overwrite:
            print(f"  {s} {run}: exists, skipping")
            continue
        print(f"  {s} {run}", flush=True)
        ts = roi_means(bold)
        if cens is not None and len(cens) == len(ts):
            ts[cens == 0] = np.nan
        if cr is not None:
            ts = crop(ts, *cr)
        empty = int(np.all(np.isnan(ts), axis=0).sum())
        if empty:
            print(f"    note: {empty} of 208 ROIs have no signal")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        pd.DataFrame(ts, columns=[f"roi{j + 1:03d}" for j in range(NROI)]).to_csv(
            out, sep="\t", index=False, float_format="%.5f")
        n += 1
    print(f"Done: {n} runs written")


def clean(ts, gsr):
    ts = ts.astype(float).copy()
    ok = np.all(np.isfinite(ts[:, ~np.all(np.isnan(ts), 0)]), axis=1)
    x = ts[ok]
    x = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    if gsr:
        g = np.nanmean(x, axis=1, keepdims=True)
        g = (g - g.mean()) / (g.std() or 1)
        X = np.hstack([np.ones_like(g), g])
        x = np.where(np.isnan(x), np.nan, x - X @ np.linalg.lstsq(X, np.nan_to_num(x), rcond=None)[0])
        x = (x - np.nanmean(x, 0)) / np.where(np.nanstd(x, 0) > 0, np.nanstd(x, 0), 1)
    ts[ok] = x
    ts[~ok] = np.nan
    return ts


def gaussian_weights(tr, seconds=30):
    size = max(1, int(seconds / tr))
    sigma, center = size / 4, size // 2
    w = np.exp(-((np.arange(size) - center) ** 2) / (2 * sigma ** 2))
    return w / w.sum(), center


def wcorr_edges(x, w, iu):
    w = w / w.sum()
    xm = x - w @ x
    c = (xm * w[:, None]).T @ xm
    sd = np.sqrt(np.diag(c))
    sd[sd == 0] = 1e-6
    return (c / np.outer(sd, sd))[iu]


def predict(fc, W):
    out = {}
    for m, w in W.items():
        sig = np.flatnonzero(w)
        out[m] = np.nansum(fc[..., sig] * w[sig], axis=-1) / len(sig)
    return out


def sliding_arousal(ts, tr, W, iu):
    wts, c = gaussian_weights(tr)
    T = len(ts)
    out = {m: np.full(T, np.nan) for m in W}
    good_roi = ~np.all(np.isnan(ts), 0)
    for t in range(c, T - c):
        x = ts[t - c:t + c]
        w = wts[:len(x)].copy()
        ok = np.all(np.isfinite(x[:, good_roi]), axis=1)
        if ok.sum() < 0.75 * len(x):
            continue
        fc = wcorr_edges(np.nan_to_num(x[ok]), w[ok], iu)
        p = predict(fc, W)
        for m in W:
            out[m][t] = p[m]
    return out


def event_arousal(ts, a, b, W, iu):
    x = ts[a:b]
    x = x[np.all(np.isfinite(x[:, ~np.all(np.isnan(ts), 0)]), axis=1)]
    if len(x) < MIN_TR:
        return {m: np.nan for m in W}
    return predict(wcorr_edges(np.nan_to_num(x), np.ones(len(x)), iu), W)


def zr(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def pcor(x, y, z=None):
    ok = np.isfinite(x) & np.isfinite(y) & (np.isfinite(z) if z is not None else True)
    x, y = x[ok], y[ok]
    if z is not None:
        Z = np.column_stack([np.ones(ok.sum()), z[ok]])
        x = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        y = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return np.corrcoef(x, y)[0, 1], ok.sum()


def validate(ev, d, cols):
    from scipy import stats
    rng = np.random.default_rng(1)
    targets = [t for t in ["arousal_behav", "arousal_ga_raters", "arousal_llm"] if t in ev and ev[t].notna().sum() > 5]
    g = d.groupby("event")[cols].mean().reindex(ev.event.values)
    rows = []
    for t in targets:
        y = ev[t].values.astype(float)
        dur = ev.duration_tr.values.astype(float)
        for c in cols:
            x = g[c].values
            r, n = pcor(x, y)
            rp, _ = pcor(x, y, dur)
            ok = np.isfinite(x) & np.isfinite(y)
            null = np.array([np.corrcoef(x[ok], rng.permutation(y[ok]))[0, 1] for _ in range(N_PERM)])
            p_perm = (1 + np.sum(np.abs(null) >= abs(r))) / (N_PERM + 1)
            rs = []
            for s, ds_ in d.groupby("sub"):
                xs = ds_.set_index("event")[c].reindex(ev.event.values).values
                if np.isfinite(xs).sum() > 5:
                    rs.append(zr(pcor(xs, y)[0]))
            rs = np.array(rs)
            tt = stats.ttest_1samp(rs, 0)
            rows.append(dict(target=t, measure=c, n_events=n, r_group=round(r, 3), p_perm=signif(p_perm),
                             r_group_partial_dur=round(rp, 3), r_subj_mean=round(np.tanh(rs.mean()), 3),
                             t_subj=round(tt.statistic, 2), p_subj=signif(tt.pvalue), n_subj=len(rs)))
    return pd.DataFrame(rows)


def signif(p):
    return float(f"{p:.2g}")


def do_score(ds, subjects, gsr):
    W = get_repo()
    iu = np.triu_indices(NROI, 1)
    files = sorted(glob.glob(os.path.join(PARCEL_DIR, ds, "sub-*", "*_ga208.tsv")))
    if subjects:
        files = [f for f in files if os.path.basename(f).split("_")[0] in subjects]
    if not files:
        print("No *_ga208.tsv files. Run the extract step first.")
        return 1
    tcdir = os.path.join(OUT_DIR, "cpm_tc", ds)
    os.makedirs(tcdir, exist_ok=True)
    ev = None
    if ds in ("sherlock", "filmfest"):
        ev = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    if ds == "sherlock":
        ev = add_ga_ratings(ev)
    rows = []
    print(f"{ds}: {len(files)} runs, TR {TR[ds]} s, global signal regression {'on' if gsr else 'off'}")
    for f in files:
        s = os.path.basename(f).split("_")[0]
        run = os.path.basename(f)[len(s) + 1:].replace("_crop_ga208.tsv", "").replace("_ga208.tsv", "")
        ts = clean(pd.read_csv(f, sep="\t").values, gsr)
        tc = sliding_arousal(ts, TR[ds], W, iu)
        pd.DataFrame(tc).to_csv(os.path.join(tcdir, f"{s}_{run}_cpm.tsv"), sep="\t", index=False, float_format="%.6f")
        print(f"  {s} {run}: {len(ts)} TRs, " + ", ".join(f"{m} mean {np.nanmean(tc[m]):+.4f}" for m in MODELS), flush=True)
        if ev is None:
            continue
        for _, e in ev[ev.run == run].iterrows():
            a, b = int(e.start_tr) + SHIFT[ds], int(e.end_tr) + SHIFT[ds] + 1
            if b > len(ts) or b - a < MIN_TR:
                continue
            row = {"sub": s, "event": e.event, "n_tr": b - a}
            for m in MODELS:
                row[m] = np.nanmean(tc[m][a:b]) if np.isfinite(tc[m][a:b]).any() else np.nan
            for m, v in event_arousal(ts, a, b, W, iu).items():
                row[m + "_evfc"] = v
            rows.append(row)
    if ev is None:
        print("Saved arousal time courses in", tcdir)
        return 0
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT_DIR, f"cpm_events_{ds}.tsv"), sep="\t", index=False, float_format="%.6f")
    if ds == "filmfest":
        print(f"\n{d['sub'].nunique()} subjects, {d.event.nunique()} events.")
        print("Correlation of event length with CPM arousal (group mean):",
              {m: round(float(pcor(d.groupby('event')[m].mean().values,
                                   d.groupby('event').n_tr.mean().values.astype(float))[0]), 2) for m in MODELS})
        print("\nSaved cpm_events_filmfest.tsv and time courses in", tcdir)
        return 0
    cols = MODELS + [m + "_evfc" for m in MODELS]
    ev = ev[ev.event.isin(d.event)].reset_index(drop=True)
    v = validate(ev, d, cols)
    v.to_csv(os.path.join(OUT_DIR, "cpm_validation_sherlock.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(f"\n{d['sub'].nunique()} subjects, {d.event.nunique()} events.")
    if "arousal_ga_raters" in ev:
        print("Check: human arousal vs the GeneralizedArousal 30-rater mean, r =",
              round(pcor(ev.arousal_behav.values.astype(float), ev.arousal_ga_raters.values.astype(float))[0], 3))
    print("Correlation of event length with CPM arousal (group mean):",
          {m: round(pcor(d.groupby('event')[m].mean().reindex(ev.event).values, ev.duration_tr.values.astype(float))[0], 2)
           for m in MODELS})
    print("\nCPM arousal vs rated arousal. Movies is trained on Sherlock (circular, positive control only).")
    print("<model> = sliding 30 s window (main); <model>_evfc = one FC per event (the authors' movie version)")
    print(v.to_string(index=False))
    print("\nSaved cpm_events_sherlock.tsv, cpm_validation_sherlock.tsv and time courses in", tcdir)
    return 0


def add_ga_ratings(ev):
    f = os.path.join(REPO, "1_data", "5_Sherlock_Arousal", "Sherlock_arousal_discrete_allSubj.csv")
    if os.path.exists(f):
        r = pd.read_csv(f).mean(axis=1).values
        evs = ev.sort_values(["run", "start_tr"]).reset_index(drop=True)
        if len(r) == len(evs):
            evs["arousal_ga_raters"] = r
            return evs
        print(f"  note: GA ratings have {len(r)} rows, events table {len(evs)}; not used")
    return ev


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["extract", "score"])
    p.add_argument("dataset", choices=["sherlock", "filmfest"])
    p.add_argument("--subjects", nargs="*")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-gsr", action="store_true", help="do not regress the global (mean ROI) signal")
    a = p.parse_args()
    if a.step == "extract":
        return do_extract(a.dataset, a.subjects, a.overwrite)
    return do_score(a.dataset, a.subjects, not a.no_gsr)


if __name__ == "__main__":
    sys.exit(main())
