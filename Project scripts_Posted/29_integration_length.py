#!/usr/bin/env python3
# Network integration with event length handled (equal-length segments, length-only null).
# Input:
#   output/parcel_ts/ (02)
#   output/events_, recall_<dataset>.tsv (03)
#   output/integration_*.tsv (04)
# Output: output/integration_fair_models_<dataset>.tsv, integration_length_null_<dataset>.tsv
# Run:    python3 29_integration_length.py sherlock|filmfest [--part A|B|AB]


import importlib
import argparse
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PARCEL_DIR = os.environ.get("PARCEL_DIR", "output/parcel_ts")
OUT_DIR = os.environ.get("RESULTS_DIR", "output")
FILMFEST_15 = ["sub-%02d" % i for i in [1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]]
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
LENGTHS = [6, 10, 15, 20, 30, 45, 60, 90]


def zs(v):
    v = np.asarray(v, float)
    return (v - np.nanmean(v)) / np.nanstd(v)


def mixed(d, form, terms):
    import statsmodels.formula.api as smf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = smf.mixedlm(form, d, groups=d["sub"]).fit(reml=True)
        except (np.linalg.LinAlgError, ValueError):
            f = smf.ols(form + " + C(sub)", d).fit()
    return {t: (f.params[t], f.bse[t], f.pvalues[t]) for t in terms}


def arousal_table(ds):
    ev = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    if ds == "sherlock":
        return ev, [("arousal_llm", None), ("arousal_behav", None)]
    cp = pd.read_csv(os.path.join(OUT_DIR, "cpm_events_filmfest.tsv"), sep="\t")
    for m in FAIR:
        cp[m] = cp.groupby("sub")[m].transform(lambda v: (v - v.mean()) / v.std())
    cp["ind"] = cp[FAIR].mean(1)
    s, n = cp.groupby("event")["ind"].transform("sum"), cp.groupby("event")["ind"].transform("count")
    cp["fair3_grp"] = (s - cp["ind"]) / (n - 1)
    return ev, [("fair3_grp", cp[["sub", "event", "fair3_grp"]])]


def part_a(ds):
    ev, arousals = arousal_table(ds)
    rc = pd.read_csv(os.path.join(OUT_DIR, f"recall_{ds}.tsv"), sep="\t")
    rng = np.random.default_rng(24)
    out = []
    for kind, suffix in [("whole events", ""), ("equal windows", "_win")]:
        f = os.path.join(OUT_DIR, f"integration_{ds}_thr015{suffix}.tsv")
        if not os.path.exists(f):
            print("  missing", f)
            continue
        I = pd.read_csv(f, sep="\t")[["sub", "event", "PC_avg"]].rename(columns={"PC_avg": "BT"})
        base = I.merge(rc[["sub", "event", "recall_fidelity"]], on=["sub", "event"]).merge(
            ev[["event", "duration_tr", "arousal_llm", "arousal_behav"]], on="event")
        for A, extra in arousals:
            d = base.merge(extra, on=["sub", "event"]) if extra is not None else base.copy()
            d = d.dropna(subset=["BT", "recall_fidelity", A, "duration_tr"]).copy()
            d["A"], d["M"], d["Y"] = zs(d[A]), zs(d["BT"]), zs(d["recall_fidelity"])
            d["L"] = zs(d["duration_tr"])
            d["Lraw"] = d["duration_tr"].astype(float)
            r_len = np.corrcoef(d["L"], d["M"])[0, 1]
            specs = [("no length", ""), ("linear length", " + L"), ("flexible length", " + bs(Lraw, df=4)")]
            if kind == "equal windows":
                specs = [("windows, linear length", " + L")]
            for name, cov in specs:
                ra = mixed(d, "M ~ A" + cov, ["A"])
                rb = mixed(d, "Y ~ A + M" + cov, ["M", "A"])
                rc_ = mixed(d, "Y ~ A" + cov, ["A"])
                (a, sa, pa), (b, sb, pb) = ra["A"], rb["M"]
                ab = rng.normal(a, sa, 20000) * rng.normal(b, sb, 20000)
                out.append(dict(dataset=ds, arousal=A, estimate=kind, model=name, n=len(d),
                                r_BT_length=round(r_len, 3),
                                a=round(a, 4), a_p=float(f"{pa:.2g}"), b=round(b, 4), b_p=float(f"{pb:.2g}"),
                                total=round(rc_["A"][0], 4), indirect=round(float(np.median(ab)), 4),
                                ind_lo=round(float(np.percentile(ab, 2.5)), 4),
                                ind_hi=round(float(np.percentile(ab, 97.5)), 4),
                                ind_p_gt0=round(float((ab > 0).mean()), 3)))
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(OUT_DIR, f"integration_fair_models_{ds}.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 220)
    print(f"\n{ds}: integration (BT) under different treatments of event length")
    print(R.to_string(index=False), flush=True)


def phase_randomize(X, rng):
    T = X.shape[0]
    F = np.fft.rfft(X, axis=0)
    ph = rng.uniform(0, 2 * np.pi, F.shape)
    ph[0] = 0
    if T % 2 == 0:
        ph[-1] = 0
    return np.fft.irfft(np.abs(F) * np.exp(1j * (np.angle(F) + ph)), n=T, axis=0)


def null_subject(job):
    ds, sub, runs, n_seg, n_iter, seed = job
    import bct
    _m = importlib.import_module("04_network_integration")
    event_graph = _m.event_graph
    consensus_louvain = _m.consensus_louvain
    rng = np.random.default_rng(seed)
    tag = "_crop" if ds == "sherlock" else ""
    rows = []
    for run in runs:
        f = os.path.join(PARCEL_DIR, ds, sub, f"{sub}_{run}{tag}_parcels216.tsv")
        if not os.path.exists(f):
            continue
        ts = pd.read_csv(f, sep="\t").values.astype(float)
        ts = (ts - np.nanmean(ts, 0)) / np.nanstd(ts, 0)
        ts = ts[:, ~np.isnan(ts).all(0)]
        ts = ts[~np.isnan(ts).any(1)]
        for L in LENGTHS:
            if len(ts) < L + 1:
                continue
            for k in range(n_seg):
                a = int(rng.integers(0, len(ts) - L))
                X = ts[a:a + L]
                for kind, Y in [("real", X), ("phase_randomized", phase_randomize(X, rng))]:
                    W = event_graph(Y, 0.15)
                    if W is None or W.sum() == 0:
                        continue
                    ci = consensus_louvain(W, n_iter, rng)
                    rows.append(dict(sub=sub, run=run, L=L, kind=kind, BT=bct.participation_coef(W, ci).mean(),
                                     n_modules=int(ci.max())))
    print(f"  {sub}: {len(rows)} segments", flush=True)
    return rows


def part_b(ds, n_seg, n_iter, jobs):
    ev = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    runs = list(dict.fromkeys(ev.run))
    subs = sorted(d for d in os.listdir(os.path.join(PARCEL_DIR, ds)) if d.startswith("sub-"))
    if ds == "filmfest":
        subs = [s for s in subs if s in FILMFEST_15]
    print(f"\n{ds}: length-only null, {len(subs)} subjects, {n_seg} segments per length and run, "
          f"{n_iter} Louvain runs", flush=True)
    jl = [(ds, s, runs, n_seg, n_iter, 2400 + i) for i, s in enumerate(subs)]
    with Pool(min(jobs, len(jl))) as pool:
        res = pool.map(null_subject, jl)
    D = pd.DataFrame([r for rr in res for r in rr])
    D.to_csv(os.path.join(OUT_DIR, f"integration_length_null_{ds}.tsv"), sep="\t", index=False, float_format="%.5f")
    S = D.groupby(["kind", "L"])["BT"].agg(["mean", "std", "count"]).round(4)
    print(S.to_string())
    for kind in ["real", "phase_randomized"]:
        d = D[D.kind == kind]
        sub_means = d.groupby(["sub", "L"])["BT"].mean().reset_index()
        rs = [np.corrcoef(np.log(g.L), g.BT)[0, 1] for _, g in sub_means.groupby("sub") if len(g) > 2]
        print(f"  {kind}: r(log length, BT) within subjects, mean {np.mean(rs):.3f} "
              f"(positive in {sum(r > 0 for r in rs)} of {len(rs)} subjects)")
    print("  event lengths (TRs) in this film: median %d, range %d-%d" %
          (ev.duration_tr.median(), ev.duration_tr.min(), ev.duration_tr.max()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["sherlock", "filmfest"])
    p.add_argument("--part", choices=["A", "B", "AB"], default="AB")
    p.add_argument("--n-seg", type=int, default=10, help="random segments per length, run and subject")
    p.add_argument("--n-iter", type=int, default=100, help="Louvain repetitions per graph")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if "A" in a.part:
        part_a(a.dataset)
    if "B" in a.part:
        part_b(a.dataset, a.n_seg, a.n_iter, a.jobs)
    print("\nSaved integration_fair_models_%s.tsv / integration_length_null_%s.tsv" % (a.dataset, a.dataset))


if __name__ == "__main__":
    sys.exit(main())
