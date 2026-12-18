#!/usr/bin/env python3
# Pupil, heart rate and skin conductance per TR.
# Input:
#   data/openneuro/ds008714_nndbteens, ds004892_emofilm (33)
#   output/parcel_ts/emofilm/<sub>_runs.tsv (34)
# Output: output/physio/<dataset>/, output/physio/physio_summary.tsv
# Run:    python3 35_physiology.py teens|emofilm



import importlib
import argparse
import glob
import gzip
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import signal

warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
epm = importlib.import_module("34_extract_parcels_bodily")

ROOT = "data"
OUT = os.path.join("output", "physio")
TEENS_TR, EMO_TR = 1.5, 1.3


def lowpass(x, fs, fc, order=2):
    b, a = signal.butter(order, fc / (fs / 2), "low")
    return signal.filtfilt(b, a, x)


def bandpass(x, fs, lo, hi, order=2):
    b, a = signal.butter(order, [lo / (fs / 2), hi / (fs / 2)], "band")
    return signal.filtfilt(b, a, x)


def fill_short_gaps(x, max_gap):
    x = x.copy()
    bad = np.isnan(x)
    if bad.all() or not bad.any():
        return x
    idx = np.arange(len(x))
    interp = np.interp(idx, idx[~bad], x[~bad])
    edges = np.diff(np.concatenate([[0], bad.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    for s, e in zip(starts, ends):
        if e - s <= max_gap and s > 0 and e < len(x):
            x[s:e] = interp[s:e]
    return x


def heart_rate(sig, fs, t_query):
    x = np.asarray(sig, float)
    if len(x) < fs * 10 or np.nanstd(x) == 0:
        return np.full(len(t_query), np.nan), np.nan
    x = np.nan_to_num(x - np.nanmean(x))
    y = bandpass(x, fs, 0.5, 5.0)
    pk, _ = signal.find_peaks(y, distance=int(0.33 * fs), prominence=0.3 * np.std(y))
    if len(pk) < 10:
        return np.full(len(t_query), np.nan), np.nan
    tb = pk / fs
    ibi = np.diff(tb)
    tm = tb[1:] - ibi / 2
    ok = (ibi > 0.33) & (ibi < 1.5)
    med = np.median(ibi[ok]) if ok.any() else np.nan
    ok &= np.abs(ibi - med) < 0.35 * med
    if ok.sum() < 10:
        return np.full(len(t_query), np.nan), ok.mean()
    hr = np.interp(t_query, tm[ok], 60.0 / ibi[ok], left=np.nan, right=np.nan)
    return hr, ok.mean()


def tr_means(t, x, starts, dur):
    i0 = np.searchsorted(t, starts)
    i1 = np.searchsorted(t, starts + dur)
    cs = np.concatenate([[0], np.cumsum(np.nan_to_num(x))])
    cn = np.concatenate([[0], np.cumsum(~np.isnan(x))])
    n = cn[i1] - cn[i0]
    tot = i1 - i0
    with np.errstate(invalid="ignore", divide="ignore"):
        return (cs[i1] - cs[i0]) / n, n / np.where(tot > 0, tot, np.nan)


def read_asc(path):
    t, cols, msgs = [], [], []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            c = line[0]
            if c.isdigit():
                p = line.split("\t")
                t.append(int(p[0]))
                cols.append(p[1:7] if len(p) >= 8 else p[1:4] + [".", ".", "."])
            elif c == "M" and line.startswith("MSG"):
                p = line.split(None, 2)
                if len(p) == 3:
                    msgs.append((int(p[1]), p[2].strip()))
    t = np.array(t, dtype=np.int64)
    a = np.array([[np.nan if v.strip() in (".", "") else float(v) for v in r] for r in cols])
    return t, a, msgs


def clean_pupil(p, fs):
    p = p.copy()
    p[~(p > 0)] = np.nan
    bad = np.isnan(p)
    k = int(0.1 * fs)
    if bad.any():
        bad = np.convolve(bad.astype(int), np.ones(2 * k + 1), "same") > 0
    p[bad] = np.nan
    d = np.abs(np.diff(p, prepend=np.nan)) * fs
    med = np.nanmedian(d)
    mad = np.nanmedian(np.abs(d - med))
    p[d > med + 10 * mad] = np.nan
    p = fill_short_gaps(p, int(1.0 * fs))
    return 100.0 * p / np.nanmedian(p)


def teens_run(asc, n_drop, n_tr):
    t, a, msgs = read_asc(asc)
    fs = 1000.0 / np.median(np.diff(t[:5000]))
    pulses = {int(m.split("_")[1]): tt for tt, m in msgs if m.startswith("TTLPulse_")}
    frames = [(tt, int(m.split("_")[1])) for tt, m in msgs if m.startswith("FRAMENUMBER_")]
    mstart = [tt for tt, m in msgs if m == "MOVIE_START"]
    vols = np.arange(n_drop, n_drop + n_tr)
    if len(pulses) < 20:
        return None, dict(note="fewer than 20 TTL pulses")
    k = np.array(sorted(pulses))
    tp = np.array([pulses[i] for i in k], float)
    slope, icpt = np.polyfit(k, tp, 1)
    resid = tp - (slope * k + icpt)
    starts = np.array([pulses.get(v, slope * v + icpt) for v in vols], float)
    eyes = []
    for j in (2, 5):
        pj = a[:, j]
        if np.isfinite(pj).mean() > 0.2:
            eyes.append(clean_pupil(pj, fs))
    if not eyes:
        return None, dict(note="no usable pupil")
    pup = np.nanmean(np.vstack(eyes), axis=0) if len(eyes) > 1 else eyes[0]
    gx = np.nanmean(a[:, [0, 3]], axis=1)
    gy = np.nanmean(a[:, [1, 4]], axis=1)
    blink = (~np.isfinite(a[:, [2, 5]]) | (a[:, [2, 5]] <= 0)).all(axis=1).astype(float)
    tf = t.astype(float)
    dur = TEENS_TR * 1000.0
    pm, valid = tr_means(tf, pup, starts, dur)
    pm[valid < 0.5] = np.nan
    gxm, _ = tr_means(tf, gx, starts, dur)
    gym, _ = tr_means(tf, gy, starts, dur)
    bm, _ = tr_means(tf, blink, starts, dur)
    if frames:
        ft = np.array([f[0] for f in frames], float)
        fn = np.array([f[1] for f in frames], float)
        frame = np.interp(starts + dur / 2, ft, fn, left=np.nan, right=np.nan)
    else:
        frame = np.full(n_tr, np.nan)
    df = pd.DataFrame(dict(tr=np.arange(n_tr), scanner_volume=vols, pupil=pm, pupil_valid=valid,
                           gaze_x=gxm, gaze_y=gym, blink_frac=bm, movie_frame=frame,
                           pulse_found=[int(v in pulses) for v in vols]))
    info = dict(fs=fs, n_eyes=len(eyes), pulses=len(pulses), first_pulse=int(k.min()),
                last_pulse=int(k.max()), pulse_ms=round(slope, 2), pulse_jitter_ms=round(np.std(resid), 2),
                movie_start_vs_tr1_s=round((mstart[0] - starts[0]) / 1000.0, 3) if mstart else np.nan,
                pupil_valid_mean=round(np.nanmean(valid), 3), frames=len(frames))
    return df, info


def read_siemens(path):
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) >= 3 and p[0].isdigit() and p[1].isdigit() is False:
                rows.append((int(p[0]), p[1], float(p[2])))
            elif len(p) >= 4 and p[0].isdigit() and p[1].isdigit():
                rows.append((int(p[0]), int(p[1]), int(p[2])))
    return rows


def teens_hr(src_dir, s, raw_run, n_drop, n_tr):
    pf = glob.glob(os.path.join(src_dir, f"{s}_ses-001_run-{raw_run:03d}_task-backtothefuture_physioPULS.tsv"))
    inf = glob.glob(os.path.join(src_dir, f"{s}_ses-001_run-{raw_run:03d}_task-backtothefuture_physioInfo.*"))
    if not pf or not inf:
        return np.full(n_tr, np.nan), np.nan, np.nan
    puls = [(r[0], r[2]) for r in read_siemens(pf[0]) if r[1] == "PULS"]
    info = read_siemens(inf[0])
    vstart = {}
    for v, sl, tic in info:
        vstart[v] = min(vstart.get(v, tic), tic)
    if not puls or not vstart:
        return np.full(n_tr, np.nan), np.nan, np.nan
    pt = np.array([p[0] for p in puls], float)
    pv = np.array([p[1] for p in puls], float)
    fs = 1.0 / (np.median(np.diff(pt)) * 0.0025)
    tgrid = np.arange(pt[0], pt[-1], 1.0 / fs / 0.0025)
    sig = np.interp(tgrid, pt, pv)
    vols0 = np.arange(n_drop, n_drop + n_tr)
    vs = np.array([vstart.get(v, np.nan) for v in vols0], float)
    tq = (vs - tgrid[0]) * 0.0025 + TEENS_TR / 2
    hr, okfrac = heart_rate(sig, fs, tq)
    return hr, okfrac, max(vstart) + 1


def do_teens(subs):
    base = os.path.join(ROOT, "openneuro/ds008714_nndbteens")
    out = os.path.join(OUT, "nndbteens")
    summ = []
    allsubs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "derivatives", "sub-*")))
    for s in subs or allsubs:
        procs = sorted(glob.glob(os.path.join(base, "derivatives", s, "backtothefuture", f"proc.{s}.*")))
        if not procs:
            continue
        src = os.path.join(base, "sourcedata", s, "ses-001", "func")
        os.makedirs(os.path.join(out, s), exist_ok=True)
        for r in epm.parse_proc(procs[-1]):
            if r["acq_part"]:
                continue
            tag = f"part-{r['raw_run']}"
            asc = glob.glob(os.path.join(src, f"{s}_ses-001_run-{r['raw_run']:03d}_task-backtothefuture_eyelinkraw.asc.gz"))
            row = dict(sub=s, run=tag, dropped_trs=r["dropped_trs"], n_tr=r["n_tr"])
            df, info = (None, dict(note="no EyeLink file"))
            if asc:
                try:
                    df, info = teens_run(asc[0], r["dropped_trs"], r["n_tr"])
                except Exception as e:
                    info = dict(note=f"error {e}")
            if df is None:
                df = pd.DataFrame(dict(tr=np.arange(r["n_tr"]),
                                       scanner_volume=np.arange(r["dropped_trs"], r["dropped_trs"] + r["n_tr"]),
                                       pupil=np.nan))
            hr, okf, nvol = teens_hr(src, s, r["raw_run"], r["dropped_trs"], r["n_tr"])
            df["hr"] = hr
            row.update(info)
            row.update(siemens_volumes=nvol, hr_beats_ok=round(okf, 3) if okf == okf else np.nan,
                       hr_mean=round(np.nanmean(hr), 1) if np.isfinite(hr).any() else np.nan)
            df.to_csv(os.path.join(out, s, f"{s}_{tag}_physio_tr.tsv"), sep="\t", index=False, float_format="%.4f")
            summ.append(row)
            print(f"  {s} {tag}: " + ", ".join(f"{k}={v}" for k, v in row.items() if k not in ("sub", "run")))
    return out, summ


def do_emo(subs):
    base = os.path.join(ROOT, "openneuro/ds004892_emofilm")
    out = os.path.join(OUT, "emofilm")
    summ = []
    allsubs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "sub-S*")))
    for s in subs or allsubs:
        os.makedirs(os.path.join(out, s), exist_ok=True)
        runs_f = os.path.join("output", "parcel_ts/emofilm", s, f"{s}_runs.tsv")
        runs = pd.read_csv(runs_f, sep="\t") if os.path.exists(runs_f) else None
        for f in sorted(glob.glob(os.path.join(base, s, "ses-*", "func", "*_physio.tsv.gz"))):
            film = re.search(r"task-([A-Za-z]+)_physio", f).group(1)
            if film == "Rest":
                continue
            js = pd.read_json(f.replace(".tsv.gz", ".json"), typ="series")
            cols = list(js["Columns"])
            fs = float(js["SamplingFrequency"])
            d = pd.read_csv(f, sep="\t", header=None, compression="gzip").values
            t = d[:, 0]
            ie = [i for i, c in enumerate(cols) if c.startswith("EDA")][0]
            ip = [i for i, c in enumerate(cols) if c.startswith("PPG")][0]
            if runs is not None and film in set(runs["run"]):
                rr = runs[runs["run"] == film].iloc[0]
                n_tr, f0, fn = int(rr["n_tr"]), int(rr["film_first_tr"]), int(rr["film_n_tr"])
            else:
                n_tr = int(np.floor(t[-1] / EMO_TR))
                f0, fn = -1, -1
                ses = re.search(r"(ses-\d+)", f).group(1)
                ev = os.path.join(base, s, ses, "func", f"{s}_{ses}_task-scan_acq-{film}_events.tsv")
                if os.path.exists(ev):
                    e = pd.read_csv(ev, sep="\t")
                    e = e[e["trial_type"] == "film"]
                    if len(e):
                        f0 = int(np.round(e["onset"].iloc[0] / EMO_TR))
                        fn = int(np.round(e["duration"].iloc[0] / EMO_TR))
            starts = np.arange(n_tr) * EMO_TR
            eda = lowpass(d[:, ie], fs, 1.0)
            step = int(fs / 10)
            e10, t10 = eda[::step], t[::step]
            tonic = lowpass(e10, 10.0, 0.05)
            phasic = e10 - tonic
            pk, _ = signal.find_peaks(phasic, prominence=0.01, distance=10)
            scr = np.zeros_like(e10)
            scr[pk] = 1.0
            em, _ = tr_means(t10, e10, starts, EMO_TR)
            tm_, _ = tr_means(t10, tonic, starts, EMO_TR)
            pm_, _ = tr_means(t10, phasic, starts, EMO_TR)
            sm, _ = tr_means(t10, scr, starts, EMO_TR)
            i0 = np.searchsorted(t, 0.0)
            hr, okf = heart_rate(d[i0:, ip], fs, starts + EMO_TR / 2)
            in_film = np.zeros(n_tr, int)
            if f0 >= 0:
                in_film[f0:f0 + fn] = 1
            df = pd.DataFrame(dict(tr=np.arange(n_tr), time_s=starts, in_film=in_film, eda=em,
                                   eda_tonic=tm_, eda_phasic=pm_, scr_count=sm * EMO_TR * 10, hr=hr))
            df.to_csv(os.path.join(out, s, f"{s}_{film}_physio_tr.tsv"), sep="\t", index=False, float_format="%.5f")
            row = dict(sub=s, run=film, n_tr=n_tr, physio_s=round(t[-1], 1), eda_mean=round(np.nanmean(em), 3),
                       eda_sd=round(np.nanstd(em), 4), scr_per_min=round(len(pk) / (t10[-1] - t10[0]) * 60, 2),
                       hr_mean=round(np.nanmean(hr), 1) if np.isfinite(hr).any() else np.nan,
                       hr_beats_ok=round(okf, 3) if okf == okf else np.nan)
            summ.append(row)
            print(f"  {s} {film}: " + ", ".join(f"{k}={v}" for k, v in row.items() if k not in ("sub", "run")))
    return out, summ


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["teens", "emofilm"])
    p.add_argument("--subjects", nargs="*", default=None)
    a = p.parse_args()
    out, summ = (do_teens if a.dataset == "teens" else do_emo)(a.subjects)
    if summ:
        sf = os.path.join(out, "physio_summary.tsv")
        new = pd.DataFrame(summ)
        if os.path.exists(sf):
            old = pd.read_csv(sf, sep="\t")
            new = pd.concat([old[~(old["sub"] + old["run"]).isin(new["sub"] + new["run"])], new])
        new.to_csv(sf, sep="\t", index=False)
    print("done:", out)


if __name__ == "__main__":
    sys.exit(main())
