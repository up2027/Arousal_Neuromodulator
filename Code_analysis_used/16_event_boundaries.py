#!/usr/bin/env python3
# Decoded arousal around event boundaries in Sherlock.
# Input:
#   output/cpm_tc/sherlock, cpm_events_sherlock.tsv (14)
#   output/events_, recall_sherlock.tsv (03)
# Output: output/bound_curve.tsv, bound_tests.tsv, bound_spillover.tsv
# Run:    python3 16_event_boundaries.py


import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
PARCEL_DIR = "output/parcel_ts"
OUT_DIR = "output"
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
LAGS = np.arange(-15, 21)
PRE, POST = (LAGS >= -8) & (LAGS <= -1), (LAGS >= 0) & (LAGS <= 8)
K = 5
N_PERM = 1000


def zs(v):
    return (v - np.nanmean(v)) / np.nanstd(v)


def arousal(tc):
    z = {m: zs(tc[m].values.astype(float)) for m in FAIR + ["Movies"]}
    return {"fair3": np.nanmean([z[m] for m in FAIR], axis=0), "Movies": z["Movies"]}


def cut(x, t):
    idx = t + LAGS
    out = np.full(len(LAGS), np.nan)
    ok = (idx >= 0) & (idx < len(x))
    out[ok] = x[idx[ok]]
    return out


def load(ds):
    out = {}
    if ds == "sherlock":
        ev = pd.read_csv(os.path.join(OUT_DIR, "events_sherlock.tsv"), sep="\t")
        for f in sorted(glob.glob(os.path.join(OUT_DIR, "cpm_tc", "sherlock", "sub-*_cpm.tsv"))):
            s = os.path.basename(f).split("_")[0]
            run = os.path.basename(f)[len(s) + 1:].replace("_cpm.tsv", "")
            e = ev[ev.run == run].sort_values("start_tr")
            b = (e.start_tr.values[1:] + 3).astype(int)
            out.setdefault(s, []).append((run, arousal(pd.read_csv(f, sep="\t")), b))
    return out


def part_a(ds, rng, curve_rows, test_rows):
    D = load(ds)
    nb = sum(len(r[2]) for v in D.values() for r in v)
    print(f"\n=== Part A, {ds}: {len(D)} subjects, {nb} boundaries ===")
    for m in ["fair3", "Movies"]:
        def subj_curves(shifts=None):
            C = []
            for s, runs in D.items():
                cs = []
                for i, (run, a, b) in enumerate(runs):
                    x = a[m]
                    bb = b if shifts is None else (b + shifts[(s, i)]) % len(x)
                    cs += [cut(x, t) for t in bb]
                C.append(np.nanmean(cs, axis=0))
            return np.array(C)
        C = subj_curves()
        change = np.nanmean(C[:, POST], 1) - np.nanmean(C[:, PRE], 1)
        obs = np.nanmean(change)
        runs0 = list(D.values())[0]
        null = []
        for _ in range(N_PERM):
            sh = {}
            per_run = [rng.integers(20, len(r[1][m]) - 20) for r in runs0]
            for s, runs in D.items():
                for i in range(len(runs)):
                    sh[(s, i)] = per_run[i] if i < len(per_run) else rng.integers(20, 200)
            Cn = subj_curves(sh)
            null.append(np.nanmean(np.nanmean(Cn[:, POST], 1) - np.nanmean(Cn[:, PRE], 1)))
        null = np.array(null)
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (N_PERM + 1)
        tt = stats.ttest_1samp(change, 0, nan_policy="omit")
        test_rows.append(dict(dataset=ds, part="A boundary change (post - pre)", measure=m, value=round(obs, 4),
                              t=round(tt.statistic, 2), p_t=float(f"{tt.pvalue:.2g}"), p_perm=round(p, 4),
                              null_mean=round(null.mean(), 4)))
        for li, lag in enumerate(LAGS):
            curve_rows.append(dict(dataset=ds, measure=m, lag=lag, mean=np.nanmean(C[:, li]),
                                   se=np.nanstd(C[:, li], ddof=1) / np.sqrt(len(C))))
        print(f"  {m}: pre {np.nanmean(C[:, PRE]):+.3f}, post {np.nanmean(C[:, POST]):+.3f}, change {obs:+.3f} "
              f"(t {tt.statistic:.2f}, p {tt.pvalue:.2g}; shifted-boundary null p {p:.3f})")
        sel = [-12, -8, -4, -2, 0, 2, 4, 6, 8, 12, 16]
        print("   lag: " + " ".join(f"{l:+6d}" for l in sel))
        print("   z  : " + " ".join(f"{np.nanmean(C[:, list(LAGS).index(l)]):+6.3f}" for l in sel))


def part_b(test_rows):
    print("\n=== Part B, Sherlock: neural pattern shift (cortex, 5 TRs before vs after) ===")
    ev = pd.read_csv(os.path.join(OUT_DIR, "events_sherlock.tsv"), sep="\t")
    shifts, ars, at_b = {}, {}, []
    for f in sorted(glob.glob(os.path.join(PARCEL_DIR, "sherlock", "sub-*", "*_crop_ga208.tsv"))):
        s = os.path.basename(f).split("_")[0]
        run = os.path.basename(f)[len(s) + 1:].replace("_crop_ga208.tsv", "")
        cf = os.path.join(OUT_DIR, "cpm_tc", "sherlock", f"{s}_{run}_cpm.tsv")
        if not os.path.exists(cf):
            continue
        X = pd.read_csv(f, sep="\t").values.astype(float)[:, :200]
        X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0)
        T = len(X)
        sh = np.full(T, np.nan)
        for t in range(K, T - K):
            a, b = np.nanmean(X[t - K:t], 0), np.nanmean(X[t:t + K], 0)
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() > 10:
                sh[t] = 1 - np.corrcoef(a[ok], b[ok])[0, 1]
        shifts[(s, run)] = sh
        ars[(s, run)] = arousal(pd.read_csv(cf, sep="\t"))
        bt = (ev[ev.run == run].sort_values("start_tr").start_tr.values[1:] + 3).astype(int)
        isb = np.zeros(T, bool)
        for t in bt:
            isb[max(0, t - 2):t + 3] = True
        at_b.append((s, np.nanmean(sh[isb]), np.nanmean(sh[~isb])))
    ab = pd.DataFrame(at_b, columns=["sub", "at", "away"]).groupby("sub").mean()
    tt = stats.ttest_rel(ab["at"], ab["away"])
    print(f"  Sanity: shift at annotated boundaries (+-2 TRs) {ab['at'].mean():.3f} vs elsewhere "
          f"{ab['away'].mean():.3f} (t {tt.statistic:.2f}, p {tt.pvalue:.2g})")
    test_rows.append(dict(dataset="sherlock", part="B shift at boundaries vs elsewhere", measure="pattern shift",
                          value=round(ab["at"].mean() - ab["away"].mean(), 4), t=round(tt.statistic, 2),
                          p_t=float(f"{tt.pvalue:.2g}")))
    for m in ["fair3", "Movies"]:
        rs = {}
        for key in shifts:
            x, y = ars[key][m], shifts[key]
            ok = np.isfinite(x) & np.isfinite(y)
            rs.setdefault(key[0], []).append(np.arctanh(np.corrcoef(x[ok], y[ok])[0, 1]))
        z = np.array([np.mean(v) for v in rs.values()])
        tt = stats.ttest_1samp(z, 0)
        gr = []
        for run in sorted({k[1] for k in shifts}):
            keys = [k for k in shifts if k[1] == run]
            L = min(len(shifts[k]) for k in keys)
            gx = np.nanmean([ars[k][m][:L] for k in keys], 0)
            gy = np.nanmean([shifts[k][:L] for k in keys], 0)
            ok = np.isfinite(gx) & np.isfinite(gy)
            gr.append(np.corrcoef(gx[ok], gy[ok])[0, 1])
        print(f"  {m}: per-subject r(arousal, shift) mean {np.tanh(z.mean()):+.3f} (t {tt.statistic:.2f}, "
              f"p {tt.pvalue:.2g}); group time courses r = " + ", ".join(f"{g:+.3f}" for g in gr))
        test_rows.append(dict(dataset="sherlock", part="B r(arousal, pattern shift) per subject", measure=m,
                              value=round(np.tanh(z.mean()), 4), t=round(tt.statistic, 2), p_t=float(f"{tt.pvalue:.2g}"),
                              group_r=";".join(f"{g:.3f}" for g in gr)))


def part_c():
    import statsmodels.formula.api as smf
    warnings.simplefilter("ignore")
    print("\n=== Part C, Sherlock: spillover of the previous event's arousal onto recall ===")
    ev = pd.read_csv(os.path.join(OUT_DIR, "events_sherlock.tsv"), sep="\t").sort_values(["run", "start_tr"])
    rc = pd.read_csv(os.path.join(OUT_DIR, "recall_sherlock.tsv"), sep="\t")
    cp = pd.read_csv(os.path.join(OUT_DIR, "cpm_events_sherlock.tsv"), sep="\t")
    for m in FAIR:
        cp[m] = cp.groupby("sub")[m].transform(zs)
    cp["cpm"] = cp[FAIR].mean(1)
    ev["prev_event"] = ev.groupby("run").event.shift(1)
    rows = []
    for src in ["arousal_behav", "cpm"]:
        if src == "arousal_behav":
            a = ev[["event", "arousal_behav"]].rename(columns={"arousal_behav": "ar"})
            d = rc.merge(ev[["event", "prev_event", "duration_tr"]], on="event").merge(a, on="event")
            d = d.merge(a.rename(columns={"event": "prev_event", "ar": "ar_prev"}), on="prev_event")
        else:
            a = cp[["sub", "event", "cpm"]].rename(columns={"cpm": "ar"})
            d = rc.merge(ev[["event", "prev_event", "duration_tr"]], on="event").merge(a, on=["sub", "event"])
            d = d.merge(a.rename(columns={"event": "prev_event", "ar": "ar_prev"}), on=["sub", "prev_event"])
        d = d.merge(ev[["event", "duration_tr"]].rename(columns={"event": "prev_event", "duration_tr": "dur_prev"}),
                    on="prev_event")
        for c in ["recall_fidelity", "ar", "ar_prev", "duration_tr", "dur_prev"]:
            d[c] = zs(d[c].astype(float))
        fit = smf.mixedlm("recall_fidelity ~ ar_prev + ar + duration_tr + dur_prev", d, groups=d["sub"]).fit()
        for term in ["ar_prev", "ar"]:
            b, se, p = fit.params[term], fit.bse[term], fit.pvalues[term]
            rows.append(dict(arousal=src, term=term, b=round(b, 3), lo=round(b - 1.96 * se, 3),
                             hi=round(b + 1.96 * se, 3), p=float(f"{p:.2g}"), n_rows=len(d),
                             n_events=d.event.nunique()))
            print(f"  {src:13s} {term:8s} b = {b:+.3f} [{b - 1.96 * se:+.3f}, {b + 1.96 * se:+.3f}], p = {p:.2g}")
    print(f"  ({rows[0]['n_events']} events with a previous event in the same run; duration of both controlled)")
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(1)
    curve_rows, test_rows = [], []
    for ds in ["sherlock"]:
        part_a(ds, rng, curve_rows, test_rows)
    part_b(test_rows)
    sp = part_c()
    pd.DataFrame(curve_rows).to_csv(os.path.join(OUT_DIR, "bound_curve.tsv"), sep="\t", index=False, float_format="%.5f")
    pd.DataFrame(test_rows).to_csv(os.path.join(OUT_DIR, "bound_tests.tsv"), sep="\t", index=False)
    sp.to_csv(os.path.join(OUT_DIR, "bound_spillover.tsv"), sep="\t", index=False)
    print("\nSaved bound_curve.tsv, bound_tests.tsv, bound_spillover.tsv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
