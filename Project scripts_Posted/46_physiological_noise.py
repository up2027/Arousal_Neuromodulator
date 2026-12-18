#!/usr/bin/env python3
# Control for physiological noise (cardiac, respiration, global signal).
# Input:
#   output/parcel_ts/ (34, 43)
#   physiology files of NNDb-Teens, Emo-FilM and HCP 7T (33, 42)
# Output: output/parcel_ts_physctl/, output/physio_control/
# Run:    python3 46_physiological_noise.py clean|models|summary <dataset> [variant]


import importlib
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import signal

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = "data"
SRC = os.path.join("output", "parcel_ts")
CTL = os.path.join("output", "parcel_ts_physctl")
RES_OUT = os.path.join("output", "physio_control")
DSDIR = dict(teens="nndbteens", emofilm="emofilm", hcp7t="hcp7t")
TRS = dict(teens=1.5, emofilm=1.3, hcp7t=1.0)
VARIANTS = ["none", "none_phys", "gsr", "physio", "both"]
HR_MIN_OK, HR_RANGE, MAX_HR_NAN = 0.8, (40.0, 120.0), 0.2


def crf(tr, dur=32.0):
    t = np.arange(0, dur, tr)
    return 0.6 * t ** 2.7 * np.exp(-t / 1.6) - 16.0 / np.sqrt(2 * np.pi * 9) * np.exp(-(t - 12) ** 2 / 18.0)


def rrf(tr, dur=40.0):
    t = np.arange(0, dur, tr)
    return 0.6 * t ** 2.1 * np.exp(-t / 1.6) - 0.0023 * t ** 3.54 * np.exp(-t / 4.25)


def fill(x):
    x = np.asarray(x, float).copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return None
    x[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], x[ok])
    return x


def conv(x, k):
    x = x - x.mean()
    y = np.convolve(x, k)[:len(x)]
    return (y - y.mean()) / (y.std() or 1)


def bandpass(x, fs, lo, hi, order=2):
    b, a = signal.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return signal.filtfilt(b, a, x)


def cardiac_peaks(sig, fs):
    x = np.nan_to_num(np.asarray(sig, float) - np.nanmean(sig))
    if len(x) < fs * 10 or x.std() == 0:
        return None
    y = bandpass(x, fs, 0.5, 5.0)
    pk, _ = signal.find_peaks(y, distance=int(0.33 * fs), prominence=0.3 * np.std(y))
    return pk / fs if len(pk) >= 10 else None


def hr_at(tb, tq):
    ibi = np.diff(tb)
    tm = tb[1:] - ibi / 2
    ok = (ibi > 0.33) & (ibi < 1.5)
    if ok.sum() < 10:
        return np.full(len(tq), np.nan), 0.0
    med = np.median(ibi[ok])
    ok &= np.abs(ibi - med) < 0.35 * med
    return np.interp(tq, tm[ok], 60.0 / ibi[ok], left=np.nan, right=np.nan), float(ok.mean())


def cardiac_phase(tb, tq):
    k = np.searchsorted(tb, tq) - 1
    ph = np.full(len(tq), np.nan)
    ok = (k >= 0) & (k < len(tb) - 1)
    ph[ok] = 2 * np.pi * (tq[ok] - tb[k[ok]]) / (tb[k[ok] + 1] - tb[k[ok]])
    return ph


def resp_terms(resp, fs, tq):
    r = np.nan_to_num(np.asarray(resp, float) - np.nanmean(resp))
    if len(r) < fs * 30 or r.std() == 0:
        return None, None
    rl = bandpass(r, fs, 0.05, 1.0)
    t = np.arange(len(rl)) / fs
    half = int(3 * fs)
    cs, cs2 = np.concatenate([[0], np.cumsum(rl)]), np.concatenate([[0], np.cumsum(rl ** 2)])
    i = np.clip(np.round(tq * fs).astype(int), 0, len(rl) - 1)
    a, b = np.clip(i - half, 0, len(rl)), np.clip(i + half, 0, len(rl))
    n = np.maximum(b - a, 1)
    m = (cs[b] - cs[a]) / n
    rv = np.sqrt(np.maximum((cs2[b] - cs2[a]) / n - m ** 2, 0))
    ph = np.angle(signal.hilbert(rl))
    rph = np.interp(tq, t, np.unwrap(ph)) % (2 * np.pi)
    out_t = (tq < 0) | (tq > t[-1])
    rv[out_t], rph[out_t] = np.nan, np.nan
    return rv, rph


def build_regressors(tr, n, puls=None, fs_p=None, resp=None, fs_r=None, t0_p=0.0, t0_r=0.0, vol_t=None):
    vol_t = np.arange(n) * tr if vol_t is None else np.asarray(vol_t, float)
    tq = vol_t + tr / 2
    info = dict(hr_ok=np.nan, hr_mean=np.nan, hr_nan=1.0, resp="no")
    cols = {}
    tb = cardiac_peaks(puls, fs_p) if puls is not None else None
    if tb is None:
        return None, dict(info, note="no usable pulse signal")
    tb = tb + t0_p
    hr, okf = hr_at(tb, tq)
    info.update(hr_ok=round(okf, 3), hr_mean=round(float(np.nanmean(hr)), 1) if np.isfinite(hr).any() else np.nan,
                hr_nan=round(float(np.mean(~np.isfinite(hr))), 3))
    if okf < HR_MIN_OK or info["hr_nan"] > MAX_HR_NAN or not (HR_RANGE[0] <= info["hr_mean"] <= HR_RANGE[1]):
        return None, dict(info, note="heart rate unreliable")
    cols["hr"] = fill(hr)
    cols["hr_crf"] = conv(cols["hr"], crf(tr))
    cph = cardiac_phase(tb, tq)
    for k in (1, 2):
        cols[f"card_sin{k}"], cols[f"card_cos{k}"] = fill(np.sin(k * cph)), fill(np.cos(k * cph))
    if resp is not None:
        rv, rph = resp_terms(resp, fs_r, tq - t0_r)
        if rv is not None and np.isfinite(rv).mean() > 0.8:
            info["resp"] = "yes"
            cols["rv"] = fill(rv)
            cols["rv_rrf"] = conv(cols["rv"], rrf(tr))
            for k in (1, 2):
                cols[f"resp_sin{k}"], cols[f"resp_cos{k}"] = fill(np.sin(k * rph)), fill(np.cos(k * rph))
    if any(v is None for v in cols.values()):
        return None, dict(info, note="regressor gaps")
    R = pd.DataFrame(cols)
    if R.drop(columns=["hr"] + (["rv"] if "rv" in R else [])).isna().any().any():
        return None, dict(info, note="regressor gaps")
    return R, dict(info, note="ok")


def regress(B, Z):
    X = np.column_stack([np.ones(len(Z)), Z])
    ok = np.isfinite(B).all(1) & np.isfinite(X).all(1)
    out = B.copy()
    coef = np.linalg.lstsq(X[ok], B[ok], rcond=None)[0]
    out[ok] = B[ok] - X[ok, 1:] @ coef[1:]
    return out


def gsr(B):
    Bz = (B - np.nanmean(B, 0)) / np.where(np.nanstd(B, 0) > 0, np.nanstd(B, 0), 1)
    g = np.nanmean(Bz, 1)[:, None]
    return regress(B, g)


def teens_runs():
    pm = importlib.import_module("35_physiology")
    epm = importlib.import_module("34_extract_parcels_bodily")
    base = os.path.join(ROOT, "openneuro/ds008714_nndbteens")
    for s in sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "derivatives", "sub-*"))):
        procs = sorted(glob.glob(os.path.join(base, "derivatives", s, "backtothefuture", f"proc.{s}.*")))
        if not procs:
            continue
        srcd = os.path.join(base, "sourcedata", s, "ses-001", "func")
        for r in epm.parse_proc(procs[-1]):
            if r["acq_part"]:
                continue
            tag = f"part-{r['raw_run']}"
            pref = os.path.join(srcd, f"{s}_ses-001_run-{r['raw_run']:03d}_task-backtothefuture_")
            yield s, tag, r, pref, pm


def teens_physio(r, pref, pm):
    pf, inf = glob.glob(pref + "physioPULS.tsv"), glob.glob(pref + "physioInfo.*")
    rf = glob.glob(pref + "physioRESP*")
    if not pf or not inf:
        return None, dict(note="no pulse file")
    info = pm.read_siemens(inf[0])
    vstart = {}
    for v, sl, tic in info:
        vstart[v] = min(vstart.get(v, tic), tic)

    def series(path, key):
        rows = [(q[0], q[2]) for q in pm.read_siemens(path) if q[1] == key]
        if len(rows) < 100:
            return None, None, None
        t = np.array([q[0] for q in rows], float)
        v = np.array([q[1] for q in rows], float)
        fs = 1.0 / (np.median(np.diff(t)) * 0.0025)
        tg = np.arange(t[0], t[-1], 1.0 / fs / 0.0025)
        return np.interp(tg, t, v), fs, tg[0]
    p, fsp, t0p = series(pf[0], "PULS")
    if p is None:
        return None, dict(note="no pulse samples")
    resp, fsr, t0r = series(rf[0], "RESP") if rf else (None, None, None)
    vols = np.arange(r["dropped_trs"], r["dropped_trs"] + r["n_tr"])
    vs = np.array([vstart.get(v, np.nan) for v in vols], float)
    if np.isnan(vs).any():
        k = np.isfinite(vs)
        if k.sum() < 20:
            return None, dict(note="no volume times")
        a, b = np.polyfit(vols[k], vs[k], 1)
        vs[~k] = a * vols[~k] + b
    vol_t = (vs - t0p) * 0.0025
    t0_r = ((t0r - t0p) * 0.0025) if resp is not None else 0.0
    return build_regressors(TRS["teens"], r["n_tr"], p, fsp, resp, fsr, 0.0, t0_r, vol_t)


def emo_physio(s, film, n_tr):
    base = os.path.join(ROOT, "openneuro/ds004892_emofilm")
    f = glob.glob(os.path.join(base, s, "ses-*", "func", f"*task-{film}_physio.tsv.gz"))
    if not f:
        return None, dict(note="no physio file")
    js = pd.read_json(f[0].replace(".tsv.gz", ".json"), typ="series")
    cols = list(js["Columns"])
    fs = float(js["SamplingFrequency"])
    d = pd.read_csv(f[0], sep="\t", header=None, compression="gzip").values
    t = d[:, 0]
    if abs(t[-1] - t[0] - n_tr * TRS["emofilm"]) > 30:
        return None, dict(note="physio length does not match scan")
    ip = [i for i, c in enumerate(cols) if c.startswith("PPG")]
    ir = [i for i, c in enumerate(cols) if c.upper().startswith("RESP")]
    if not ip:
        return None, dict(note="no PPG column")
    vol_t = np.arange(n_tr) * TRS["emofilm"] - t[0]
    return build_regressors(TRS["emofilm"], n_tr, d[:, ip[0]], fs, d[:, ir[0]] if ir else None, fs, 0.0, 0.0, vol_t)


def hcp_physio(sub, run, n_tr, verbose=False):
    u = run.replace("_7T_", "_")
    f = glob.glob(os.path.join(ROOT, "hcp7t", sub, "Results", f"tfMRI_{run}", "*Physio_log.txt")) or \
        glob.glob(os.path.join(ROOT, "hcp7t", sub, "LINKED_DATA", f"tfMRI_{u}", "**", "*Physio_log.txt"), recursive=True)
    if not f:
        return None, dict(note="no Physio_log file")
    d = np.loadtxt(f[0])
    fs = 400.0
    trig = d[:, 0] > 0.5 * np.nanmax(d[:, 0]) if np.nanmax(d[:, 0]) > 0 else np.zeros(len(d), bool)
    on = np.where(np.diff(trig.astype(int)) == 1)[0] + 1
    if trig[0]:
        on = np.r_[0, on]
    if len(on) >= n_tr:
        vol_t = on[:n_tr] / fs
        src = "trigger per volume"
    elif len(on) >= 1:
        vol_t = on[0] / fs + np.arange(n_tr) * TRS["hcp7t"]
        src = "first trigger + TR"
    else:
        vol_t = np.arange(n_tr) * TRS["hcp7t"]
        src = "file start"
    if verbose:
        print(f"  {f[0]}\n  shape {d.shape}, first rows:\n{d[:5]}\n  trigger onsets {len(on)} (n_tr {n_tr}); "
              f"median spacing {np.median(np.diff(on)) / fs if len(on) > 1 else np.nan:.3f} s; volume times from: {src}; "
              f"recording {len(d) / fs:.1f} s vs scan {n_tr * TRS['hcp7t']:.1f} s")
    R, info = build_regressors(TRS["hcp7t"], n_tr, d[:, 2], fs, d[:, 1], fs, 0.0, 0.0, vol_t)
    info["timing"] = src
    return R, info


def link_all(src_sub, dst_sub, skip_parcels=True):
    os.makedirs(dst_sub, exist_ok=True)
    for f in glob.glob(os.path.join(src_sub, "*")):
        if skip_parcels and f.endswith("_parcels216.tsv"):
            continue
        dst = os.path.join(dst_sub, os.path.basename(f))
        if not os.path.lexists(dst):
            os.symlink(f, dst)


def write_variants(ds, sub, run, B, R, cols):
    dd = DSDIR[ds]
    for v in VARIANTS:
        os.makedirs(os.path.join(CTL, v), exist_ok=True)
        if not os.path.lexists(os.path.join(CTL, v, "atlas")):
            os.symlink(os.path.join(SRC, "atlas"), os.path.join(CTL, v, "atlas"))
    name = f"{sub}_{run}_parcels216.tsv"
    for v in VARIANTS:
        if v in ("none_phys", "physio", "both") and R is None:
            continue
        od = os.path.join(CTL, v, dd, sub)
        link_all(os.path.join(SRC, dd, sub), od)
        if v in ("none", "none_phys"):
            dst = os.path.join(od, name)
            if not os.path.lexists(dst):
                os.symlink(os.path.join(SRC, dd, sub, name), dst)
            continue
        X = B
        if v in ("physio", "both"):
            X = regress(X, R.drop(columns=[c for c in ["hr", "rv"] if c in R]).values)
        if v in ("gsr", "both"):
            X = gsr(X)
        pd.DataFrame(X, columns=cols).to_csv(os.path.join(od, name), sep="\t", index=False, float_format="%.4f")


def clean(ds, test=False):
    dd = DSDIR[ds]
    rows = []
    rdir = os.path.join(CTL, "physreg", dd)
    os.makedirs(rdir, exist_ok=True)
    if ds == "teens":
        jobs = [(s, tag, (r, pref, pm)) for s, tag, r, pref, pm in teens_runs()]
    elif ds == "emofilm":
        jobs = []
        for rf in sorted(glob.glob(os.path.join(SRC, dd, "sub-S*", "*_runs.tsv"))):
            s = os.path.basename(os.path.dirname(rf))
            for _, r in pd.read_csv(rf, sep="\t").iterrows():
                jobs.append((s, r["run"], int(r["n_tr"])))
    else:
        jobs = [(os.path.basename(f).split("_")[0], "_".join(os.path.basename(f).split("_")[1:4]), None)
                for f in sorted(glob.glob(os.path.join(SRC, dd, "*", "*_parcels216.tsv")))]
    if test:
        jobs = jobs[:4]
    for s, run, extra in jobs:
        pf = os.path.join(SRC, dd, s, f"{s}_{run}_parcels216.tsv")
        if not os.path.exists(pf):
            continue
        P = pd.read_csv(pf, sep="\t")
        B = P.values.astype(float)
        try:
            if ds == "teens":
                R, info = teens_physio(*extra)
            elif ds == "emofilm":
                R, info = emo_physio(s, run, len(B))
            else:
                R, info = hcp_physio(s, run, len(B), verbose=test)
        except Exception as e:
            R, info = None, dict(note=f"error {e}")
        if R is not None and len(R) != len(B):
            n = min(len(R), len(B))
            info["note"] = f"length mismatch physio {len(R)} vs brain {len(B)}"
            R = None if abs(len(R) - len(B)) > 2 else R
            if R is not None:
                R = pd.concat([R.iloc[:n], R.iloc[[n - 1] * (len(B) - n)]]).reset_index(drop=True) if len(R) < len(B) else R.iloc[:len(B)]
        row = dict(sub=s, run=run, n_tr=len(B), usable=R is not None, **info)
        if R is not None:
            Bc = regress(B, R.drop(columns=[c for c in ["hr", "rv"] if c in R]).values)
            sd = np.where(np.nanstd(B, 0) > 0, np.nanstd(B, 0), 1)
            row["var_removed_physio"] = round(float(1 - np.nanmean(np.nanvar(Bc, 0) / sd ** 2)), 4)
            row["n_regressors"] = R.shape[1] - sum(c in R for c in ["hr", "rv"])
            if not test:
                R.to_csv(os.path.join(rdir, f"{s}_{run}_physreg.tsv"), sep="\t", index=False, float_format="%.4f")
        if test:
            print(row, flush=True)
            continue
        write_variants(ds, s, run, B, R, list(P.columns))
        rows.append(row)
        print(f"  {s} {run}: " + ", ".join(f"{k}={v}" for k, v in row.items() if k not in ("sub", "run")), flush=True)
    if not test:
        S = pd.DataFrame(rows)
        S.to_csv(os.path.join(rdir, "physio_clean_summary.tsv"), sep="\t", index=False)
        print(f"\n{ds}: {len(S)} runs, {int(S.usable.sum())} with usable physiology "
              f"({S[S.usable]['sub'].nunique()} viewers); respiration in {int((S.resp == 'yes').sum())} runs; "
              f"mean variance removed by physio regressors {S.var_removed_physio.mean():.3f}")
        print(S.note.value_counts().to_string())
    print("clean done:", ds)


def models(ds, variant):
    mat = importlib.import_module("36_bodily_arousal_tests")
    hcp = importlib.import_module("44_hcp7t_tests")
    out = os.path.join(RES_OUT, variant, ds)
    os.makedirs(out, exist_ok=True)
    mat.OUT = hcp.OUT = out
    mat.PARCEL = os.path.join(CTL, variant)
    hcp.PDIR = os.path.join(CTL, variant, "hcp7t")
    name = mat.CONF[ds]["name"]
    if ds == "hcp7t":
        data = hcp.load(None)
    else:
        data, _ = (mat.load_teens if ds == "teens" else mat.load_emo)(None)
        sf = os.path.join(mat.PHYS, name, "physio_summary.tsv")
        if os.path.exists(sf):
            for _, r in pd.read_csv(sf, sep="\t").iterrows():
                q = {k: float(r[k]) for k in ["physio_s", "n_tr", "hr_beats_ok", "hr_mean"] if k in r and pd.notna(r[k])}
                if ds == "teens":
                    q.pop("physio_s", None)
                if "physio_s" not in q:
                    q["physio_s"] = q.get("n_tr", 0) * mat.CONF[ds]["tr"]
                mat.QC[(r["sub"], str(r["run"]))] = q
    Wt = mat.window_table(ds, data)
    if ds == "hcp7t":
        Wt["version"] = Wt["run"].str[-2:]
    Wt.to_csv(os.path.join(out, f"windows_{name}.tsv"), sep="\t", index=False, float_format="%.5f")
    M = mat.models(ds, Wt)
    M["variant"] = variant
    M.to_csv(os.path.join(out, f"models_{name}.tsv"), sep="\t", index=False, float_format="%.5g")
    cv = mat.CONF[ds]["cov"]
    spec = []
    for a in mat.CONF[ds]["arousal"]:
        if a not in Wt:
            continue
        c = [x for x in cv.get(a, []) if x in Wt]
        spec += [(a, "M2_idiosyncratic", c), (a + "_others", "M3_shared", c)]
    T2 = hcp.twoway(Wt, spec)
    T2["variant"], T2["dataset"] = variant, name
    T2.to_csv(os.path.join(out, f"models_twoway_{name}.tsv"), sep="\t", index=False, float_format="%.5g")
    if ds == "hcp7t":
        C = hcp.main_tests(Wt)
        C["variant"] = variant
        C.to_csv(os.path.join(out, "main_tests_hcp7t.tsv"), sep="\t", index=False, float_format="%.5g")
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(f"\n{ds} / {variant}: {len(Wt)} windows, {Wt['sub'].nunique()} viewers. Cortex, two-way clustered:")
        print(T2[["arousal", "model", "measure", "beta", "se", "p", "n_sub"]].round(4).to_string(index=False))
        if ds == "hcp7t":
            print("\nMain tests:")
            print(C[["hypothesis", "outcome", "estimate", "se", "p", "p_holm", "supported", "n_sub"]].round(4).to_string(index=False))
    print(f"models done: {ds} {variant}")


def summary():
    T = []
    for f in glob.glob(os.path.join(RES_OUT, "*", "*", "models_twoway_*.tsv")):
        T.append(pd.read_csv(f, sep="\t"))
    if not T:
        print("no model outputs yet"); return
    T = pd.concat(T)
    keep = T.measure.isin(["isc", "shared_var", "own_var", "own_ac1", "self_persist"])
    P = T[keep].pivot_table(index=["dataset", "arousal", "model", "measure"], columns="variant", values=["beta", "p"])
    P.columns = [f"{a}_{b}" for a, b in P.columns]
    order = [f"{s}_{v}" for v in VARIANTS for s in ("beta", "p") if f"{s}_{v}" in P]
    P = P[order]
    P.to_csv(os.path.join(RES_OUT, "physio_control_summary.tsv"), sep="\t", float_format="%.4g")
    C = [pd.read_csv(f, sep="\t") for f in glob.glob(os.path.join(RES_OUT, "*", "hcp7t", "main_tests_hcp7t.tsv"))]
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 30):
        print(P.round(4).to_string())
        if C:
            C = pd.concat(C)
            print("\nHCP main tests by variant:")
            print(C.pivot_table(index=["hypothesis", "outcome"], columns="variant", values=["estimate", "p_holm"]).round(4).to_string())
            C.to_csv(os.path.join(RES_OUT, "physio_control_hcp_main_tests.tsv"), sep="\t", index=False, float_format="%.5g")
    print("summary:", os.path.join(RES_OUT, "physio_control_summary.tsv"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["clean", "models", "summary"])
    ap.add_argument("dataset", nargs="?", choices=list(DSDIR))
    ap.add_argument("variant", nargs="?", choices=VARIANTS)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.cmd == "clean":
        clean(a.dataset, a.test)
    elif a.cmd == "models":
        models(a.dataset, a.variant)
    else:
        summary()


if __name__ == "__main__":
    sys.exit(main())
