#!/usr/bin/env python3
# Visual and auditory film features per TR and event; ISC after removing them.
# Input:
#   Neuroscout predictors (10)
#   output/parcel_ts/sherlock (02)
#   output/events_sherlock.tsv (03)
# Output: output/features_sherlock_tr.tsv, features_sherlock_events.tsv, mechanisms_stimres_sherlock.tsv
# Run:    python3 11_stimulus_features.py


import json
import warnings
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

API = "https://neuroscout.org/api"
RUN_ID = 1385
OUT_DIR = "output"
PARCEL_DIR = "output/parcel_ts"
TR = 1.5
FEATURES = ["brightness", "vibrance", "sharpness", "shot_change", "any_faces", "num_faces", "speech",
            "rms", "mfcc_0", "as-Silence"]
RUN = "task-sherlockPart1"


def get(path, tries=2):
    import time
    req = urllib.request.Request(API + path, headers={"User-Agent": "Mozilla/5.0 (research script)",
                                                      "Accept": "application/json"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            wait = 30 * (k + 1)
            print(f"    Neuroscout error ({e}); try {k + 1}/{tries}, waiting {wait} s", flush=True)
            time.sleep(wait)
    raise RuntimeError("Neuroscout did not answer: " + API + path)


def fetch(name, pid):
    cache = os.path.join(OUT_DIR, "neuroscout_cache")
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, f"{name}.json")
    if not os.path.exists(f):
        ev = get(f"/predictor-events?predictor_id={pid}&run_id={RUN_ID}")
        json.dump(ev, open(f, "w"))
    ev = pd.DataFrame(json.load(open(f)))
    ev["onset"] = ev.onset.astype(float)
    ev["duration"] = ev.duration.astype(float)
    ev["value"] = pd.to_numeric(ev.value, errors="coerce")
    return ev.dropna(subset=["value"])


def to_grid(ev, n_tr, name):
    out = np.zeros(n_tr)
    if name == "shot_change":
        idx = (ev.onset // TR).astype(int)
        for i, v in zip(idx, ev.value):
            if 0 <= i < n_tr:
                out[i] += v
        return out * 60 / TR
    for on, du, v in zip(ev.onset, ev.duration, ev.value):
        du = max(du, 1e-3)
        a, b = on, on + du
        for i in range(int(a // TR), min(int(b // TR) + 1, n_tr)):
            ov = min(b, (i + 1) * TR) - max(a, i * TR)
            if ov > 0:
                out[i] += v * ov / TR
    return out


def hrf(tr, length=32.0):
    from math import gamma as G
    t = np.arange(0, length, tr)
    pk = t ** 5 * np.exp(-t) / G(6)
    un = t ** 15 * np.exp(-t) / G(16)
    h = pk - un / 6.0
    return h / h.sum()


def colcorr(a, b):
    a = a - np.nanmean(a, 0)
    b = b - np.nanmean(b, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(a * b, 0) / np.sqrt(np.nansum(a * a, 0) * np.nansum(b * b, 0))


def main():
    preds = pd.read_csv(os.path.join(OUT_DIR, "neuroscout_sherlock_predictors.tsv"), sep="\t")
    ids = dict(zip(preds.name, preds.id))
    events = pd.read_csv(os.path.join(OUT_DIR, "events_sherlock.tsv"), sep="\t")
    ev1 = events[events.run == RUN].copy()
    n_tr = int(round(1419 / TR))
    grid = {"tr": np.arange(n_tr)}
    for name in FEATURES:
        print("  fetching", name, "...", flush=True)
        if name not in ids:
            print("  missing in Neuroscout:", name); continue
        try:
            ev = fetch(name, ids[name])
        except RuntimeError as e:
            print("  SKIPPED", name, "-", e, flush=True)
            continue
        grid[name] = to_grid(ev, n_tr, name)
        print(f"  {name:18s} {len(ev):6d} events from Neuroscout, TR mean {grid[name].mean():.3f}")
    g = pd.DataFrame(grid)
    ALIGN_TR = 3
    for c in g.columns:
        if c != "tr":
            g[c] = g[c].shift(-ALIGN_TR).fillna(g[c].mean())
    print(f"  features shifted {ALIGN_TR} TRs earlier to match the brain data")
    g.to_csv(os.path.join(OUT_DIR, "features_sherlock_tr.tsv"), sep="\t", index=False, float_format="%.5f")

    rows = []
    for _, e in ev1.iterrows():
        seg = g.iloc[int(e.start_tr):int(e.end_tr) + 1]
        r = {"event": e.event}
        r.update(seg.drop(columns="tr").mean().to_dict())
        rows.append(r)
    fe = pd.DataFrame(rows)
    fe.to_csv(os.path.join(OUT_DIR, "features_sherlock_events.tsv"), sep="\t", index=False, float_format="%.5f")
    print(f"\n{len(fe)} Sherlock Part 1 events with features (of {len(events)} events in total)")
    m = ev1.merge(fe, on="event")
    cols = [c for c in FEATURES if c in m]
    print("\nCorrelation of each feature with human arousal, LLM arousal and event length (Part 1 events):")
    print(m[cols + ["arousal_behav", "arousal_llm", "duration_tr"]].corr()
          .loc[cols, ["arousal_behav", "arousal_llm", "duration_tr"]].round(2).to_string())

    labels = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    subs = sorted(d for d in os.listdir(os.path.join(PARCEL_DIR, "sherlock")) if d.startswith("sub-"))
    ts, subs_used = [], []
    for s in subs:
        f = os.path.join(PARCEL_DIR, "sherlock", s, f"{s}_{RUN}_crop_parcels216.tsv")
        if os.path.exists(f):
            x = pd.read_csv(f, sep="\t").values.astype(float)
            ts.append((x - np.nanmean(x, 0)) / np.nanstd(x, 0))
            subs_used.append(s)
    T = min(len(x) for x in ts)
    avg = np.nanmean([x[:T] for x in ts], axis=0)
    print(f"\nTiming check: {len(ts)} subjects, brain run {T} TRs, Neuroscout run {n_tr} TRs")
    for feat, net in [("rms", "SomMot"), ("mfcc_0", "SomMot"), ("speech", "SomMot"),
                      ("brightness", "Vis"), ("shot_change", "Vis")]:
        if feat not in g:
            continue
        brain = np.nanmean(avg[:, labels.network.values == net], 1)
        rs = []
        for lag in range(0, 9):
            n = min(T, n_tr) - lag
            x, y = g[feat].values[:n], brain[lag:lag + n]
            ok = np.isfinite(x) & np.isfinite(y)
            rs.append(np.corrcoef(x[ok], y[ok])[0, 1])
        print(f"  {feat:12s} vs {net:7s} r at lag 0..8 TRs: " + " ".join(f"{r:+.2f}" for r in rs)
              + f"   peak at lag {int(np.nanargmax(rs))}")
    SHIFT_TR, MIN_TR = 3, 5
    feats = [c for c in FEATURES if c in g]
    h = hrf(TR)
    Xf = np.column_stack([np.convolve((g[c] - g[c].mean()) / (g[c].std() or 1), h)[:n_tr] for c in feats])
    Xf = np.column_stack([np.ones(n_tr), Xf])
    net = labels.network.values
    groups = {"cortex": np.where(net != "Subcortex")[0], "SalVentAttn": np.where(net == "SalVentAttn")[0],
              "Default": np.where(net == "Default")[0], "Vis": np.where(net == "Vis")[0],
              "SomMot": np.where(net == "SomMot")[0]}
    n = min(T, n_tr)
    raw = [x[:n] for x in ts]
    res = []
    for x in raw:
        r = np.full_like(x, np.nan)
        ok = np.isfinite(x).all(1)
        beta, *_ = np.linalg.lstsq(Xf[:n][ok], x[ok], rcond=None)
        r[ok] = x[ok] - Xf[:n][ok] @ beta
        res.append((r - np.nanmean(r, 0)) / np.nanstd(r, 0))
    rows = []
    for _, e in ev1.iterrows():
        a, b = int(e.start_tr) + SHIFT_TR, int(e.end_tr) + SHIFT_TR + 1
        if b > n or b - a < MIN_TR:
            continue
        for kind, data in [("raw", raw), ("res", res)]:
            seg = [d[a:b] for d in data]
            tot = np.nansum(seg, axis=0)
            for i, X in enumerate(seg):
                z = np.arctanh(np.clip(colcorr(X, (tot - X) / (len(seg) - 1)), -0.999999, 0.999999))
                if kind == "raw":
                    rows.append({"sub": subs_used[i], "event": e.event})
                row = rows[-len(seg) + i] if kind == "res" else rows[-1]
                for gname, idx in groups.items():
                    row[f"ISC_{gname}_{kind}"] = np.nanmean(z[idx])
    mr = pd.DataFrame(rows)
    mr.to_csv(os.path.join(OUT_DIR, "mechanisms_stimres_sherlock.tsv"), sep="\t", index=False, float_format="%.5f")
    print(f"\nFeature-regressed ISC: {mr.event.nunique()} events x {mr['sub'].nunique()} subjects")
    print("  mean ISC raw vs after removing features:")
    for gname in groups:
        print(f"    {gname:12s} {mr[f'ISC_{gname}_raw'].mean():.3f} -> {mr[f'ISC_{gname}_res'].mean():.3f}"
              f"   (r across rows = {mr[f'ISC_{gname}_raw'].corr(mr[f'ISC_{gname}_res']):.2f})")
    print("\nSaved features_sherlock_tr.tsv, features_sherlock_events.tsv, mechanisms_stimres_sherlock.tsv in", OUT_DIR)


if __name__ == "__main__":
    sys.exit(main())
