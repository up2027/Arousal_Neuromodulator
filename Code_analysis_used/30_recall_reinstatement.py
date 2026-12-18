#!/usr/bin/env python3
# Reinstatement of event patterns during spoken recall.
# Input:
#   output/afni_preproc/ (01, recall runs)
#   output/events_, recall_<dataset>.tsv (03)
#   output/mechanisms_<dataset>.tsv (07)
#   data/repos/ and data/openneuro/ (recall timing)
# Output: output/recall_timing_<dataset>.tsv, reinstatement_<dataset>.tsv, reinstatement_models_<dataset>.tsv
# Run:    python3 30_recall_reinstatement.py check|sherlock|filmfest


import argparse
import difflib
import glob
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

AFNI_OUT = os.environ.get("AFNI_OUT", "output/afni_preproc")
PARCEL_DIR = os.environ.get("PARCEL_DIR", "output/parcel_ts")
OUT_DIR = os.environ.get("RESULTS_DIR", "output")
SHERLOCK_README = os.environ.get("SHERLOCK_README", "data/openneuro/ds001132_sherlock/README")
FILMFEST_BIDS = os.environ.get("FILMFEST_BIDS", "data/openneuro/ds004042_filmfest")
REPO_DIR = os.environ.get("REPO_DIR", "data/repos")
TR = 1.5
SHIFT_TR = 3
MIN_TR = 3
FILMFEST_15 = ["sub-%02d" % i for i in [1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]]
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
CROP_BEGIN = {
    "task-sherlockPart1": {1: 20, 2: 20, 3: 20, 4: 6, 5: 20, 6: 20, 7: 20, 8: 20, 9: 20, 10: 20, 11: 20, 12: 20,
                           13: 20, 14: 20, 15: 20, 16: 20},
    "task-sherlockPart2": {1: 20, 2: 20, 3: 20, 4: 6, 5: 20, 6: 20, 7: 20, 8: 20, 9: 20, 10: 20, 11: 20, 12: 20,
                           13: 20, 14: 20, 15: 20, 16: 20},
    "task-freerecall": {1: 5, 2: 3, 3: 3, 4: 3, 5: -9, 6: -9, 7: -19, 8: -12, 9: -3, 10: -5, 11: -38,
                        12: -56, 13: -34, 14: -20, 15: -15, 16: -33},
}


def fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def sherlock_timing():
    t = open(SHERLOCK_README, encoding="latin1").read()
    rec = t.split("Onset/Offset of each RECALL scene")[1].split("To check your results")[0]
    parts = re.split(r"Subject (\d+):", rec)[1:]
    rows = []
    for i in range(0, len(parts), 2):
        s = int(parts[i])
        for l in parts[i + 1].strip().splitlines():
            r = l.split()
            if len(r) == 3 and r[0].isdigit():
                ev, on, off = map(int, r)
                rows.append((f"sub-{s:02d}", ev, "task-freerecall", on - 1, off - 1))
    return pd.DataFrame(rows, columns=["sub", "event", "run", "start_tr", "end_tr"])


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", str(s).lower()).strip()


def filmfest_timing(subjects):
    rdir = None
    for cand in glob.glob(os.path.join(REPO_DIR, "*", "recall_scenematched")):
        rdir = cand
        break
    if rdir is None:
        sys.exit("recall_scenematched folder not found; set REPO_DIR to the folder holding the filmfest repo")
    rows, report = [], []
    for s in subjects:
        files = sorted(f for f in os.listdir(rdir) if f.startswith(f"{s}_recall"))
        if not files:
            continue
        x = pd.concat([pd.read_excel(os.path.join(rdir, f)) for f in files])
        utt = []
        for run in ["task-recall_run-01", "task-recall_run-02"]:
            f = os.path.join(FILMFEST_BIDS, s, "func", f"{s}_{run}_events.tsv")
            if os.path.exists(f):
                e = pd.read_csv(f, sep="\t")
                e["run"] = run
                utt.append(e)
        if not utt:
            continue
        U = pd.concat(utt).reset_index(drop=True)
        U["key"] = U.recall_transcript.map(norm)
        n_ok = 0
        for _, r in x.iterrows():
            sc = [int(v) for v in re.findall(r"\d+", str(r.scenes))]
            if not sc:
                continue
            k = norm(r.text)
            hit = U.index[U.key == k]
            if len(hit) == 0:
                m = difflib.get_close_matches(k, U.key.tolist(), n=1, cutoff=0.8)
                hit = U.index[U.key == m[0]] if m else []
            if len(hit) == 0:
                continue
            u = U.loc[hit[0]]
            a = int(np.floor((u.onset - 3) / TR))
            b = int(np.ceil((u.onset + u.duration - 3) / TR)) - 1
            for ev in sc:
                rows.append((s, ev, u.run, a, b))
            n_ok += 1
        report.append((s, len(x), n_ok))
    T = pd.DataFrame(rows, columns=["sub", "event", "run", "start_tr", "end_tr"])
    print("  Film Festival recall rows matched to utterance times (sub, rows, matched):", report)
    return T


def masks_for(img_path, atlas_nii, labels):
    import nibabel as nib
    from nilearn import image
    ref = nib.load(img_path)
    atl = image.resample_to_img(atlas_nii, ref, interpolation="nearest")
    A = np.rint(np.asarray(atl.dataobj)).astype(int).squeeze()
    net = dict(zip(labels["index"], labels["network"]))
    M = {"cortex": (A >= 1) & (A <= 200)}
    for n in NETS:
        idx = [i for i, v in net.items() if v == n]
        M[n] = np.isin(A, idx)
    return M, A


def load_run(path, crop_begin=0):
    import nibabel as nib
    X = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    X = X.reshape(-1, X.shape[-1]).T
    if crop_begin > 0:
        X = X[crop_begin:]
    elif crop_begin < 0:
        X = np.vstack([np.full((-crop_begin, X.shape[1]), np.nan, np.float32), X])
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    sd[sd == 0] = 1
    return (X - mu) / sd


def seg_mean(X, a, b):
    a, b = a + SHIFT_TR, b + SHIFT_TR + 1
    a, b = max(a, 0), min(b, len(X))
    if b - a < MIN_TR:
        return None
    return np.nanmean(X[a:b], 0)


def subject_patterns(ds, sub, ev, rt, atlas_nii, labels):
    d = os.path.join(AFNI_OUT, ds, sub)
    num = int(sub.split("-")[1])
    movie_runs = list(dict.fromkeys(ev.run))
    out = {"movie": {}, "recall": {}, "rlen": {}}
    first = os.path.join(d, f"{sub}_{movie_runs[0]}_errts_MNI3mm.nii.gz")
    if not os.path.exists(first):
        return None
    M, A = masks_for(first, atlas_nii, labels)
    flatA = A.ravel()
    parc = [flatA == i for i in range(1, 217)]

    def patterns(vec):
        p = {k: vec[m.ravel()] for k, m in M.items()}
        p["parcels"] = np.array([np.nanmean(vec[q]) if q.any() else np.nan for q in parc])
        return p

    for run in movie_runs:
        f = os.path.join(d, f"{sub}_{run}_errts_MNI3mm.nii.gz")
        if not os.path.exists(f):
            continue
        X = load_run(f, CROP_BEGIN.get(run, {}).get(num, 0) if ds == "sherlock" else 0)
        for _, e in ev[ev.run == run].iterrows():
            v = seg_mean(X, int(e.start_tr), int(e.end_tr))
            if v is not None:
                out["movie"][e.event] = patterns(v)
        del X
    for run in rt.run.unique():
        f = os.path.join(d, f"{sub}_{run}_errts_MNI3mm.nii.gz")
        if not os.path.exists(f):
            continue
        X = load_run(f, CROP_BEGIN.get(run, {}).get(num, 0) if ds == "sherlock" else 0)
        g = rt[(rt["sub"] == sub) & (rt.run == run)]
        for evn, gg in g.groupby("event"):
            vs, n = [], 0
            for _, r in gg.iterrows():
                v = seg_mean(X, int(r.start_tr), int(r.end_tr))
                if v is not None:
                    vs.append(v * (r.end_tr - r.start_tr + 1))
                    n += r.end_tr - r.start_tr + 1
            if vs:
                out["recall"][evn] = patterns(np.nansum(vs, 0) / n)
                out["rlen"][evn] = n
        del X
    return out


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def measures(P):
    rows = []
    subs = list(P)
    for s in subs:
        for e, rp in P[s]["recall"].items():
            if e not in P[s]["movie"]:
                continue
            others_rec = [o for o in subs if o != s and e in P[o]["recall"]]
            others_mov = [o for o in subs if o != s and e in P[o]["movie"]]
            row = {"sub": s, "event": e, "recall_len": P[s]["rlen"][e], "n_others_recalled": len(others_rec)}
            for k in rp:
                r_own = rp[k]
                mis = [e2 for e2 in P[s]["movie"] if e2 != e]
                ers_m = fz(corr(r_own, P[s]["movie"][e][k]))
                ers_x = np.nanmean([fz(corr(r_own, P[s]["movie"][e2][k])) for e2 in mis]) if mis else np.nan
                row[f"ers_{k}"] = ers_m - ers_x
                if len(others_rec) >= 2:
                    G = np.nanmean([P[o]["recall"][e][k] for o in others_rec], 0)
                    oth_ev = [e2 for e2 in P[s]["recall"] if e2 != e and
                              sum(e2 in P[o]["recall"] for o in subs if o != s) >= 2]
                    mis_b = []
                    for e2 in oth_ev[:40]:
                        G2 = np.nanmean([P[o]["recall"][e2][k] for o in subs if o != s and e2 in P[o]["recall"]], 0)
                        mis_b.append(fz(corr(r_own, G2)))
                    row[f"brs_{k}"] = fz(corr(r_own, G)) - (np.nanmean(mis_b) if mis_b else np.nan)
                if len(others_mov) >= 2:
                    Gm = np.nanmean([P[o]["movie"][e][k] for o in others_mov], 0)
                    mis_m = []
                    for e2 in mis[:40]:
                        G2 = np.nanmean([P[o]["movie"][e2][k] for o in subs if o != s and e2 in P[o]["movie"]], 0)
                        mis_m.append(fz(corr(r_own, G2)))
                    row[f"ber_{k}"] = fz(corr(r_own, Gm)) - (np.nanmean(mis_m) if mis_m else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def mixed(d, y, xs):
    import statsmodels.formula.api as smf
    d = d[[y] + xs + ["sub"]].dropna().copy()
    if len(d) < 30:
        return None, len(d)
    for c in [y] + xs:
        sd = d[c].std()
        d[c] = (d[c] - d[c].mean()) / (sd if sd > 0 else 1)
    form = f"{y} ~ " + " + ".join(xs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = smf.mixedlm(form, d, groups=d["sub"]).fit(reml=True)
        except (np.linalg.LinAlgError, ValueError):
            f = smf.ols(form + " + C(sub)", d).fit()
    return {x: (f.params[x], f.bse[x], f.pvalues[x]) for x in xs}, len(d)


def add_covariates(ds, D):
    ev = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    rc = pd.read_csv(os.path.join(OUT_DIR, f"recall_{ds}.tsv"), sep="\t")
    D = D.merge(ev[["event", "duration_tr", "arousal_behav"]], on="event", how="left")
    D = D.merge(rc[["sub", "event", "recall_fidelity"]], on=["sub", "event"], how="left")
    mf = os.path.join(OUT_DIR, f"mechanisms_{ds}.tsv")
    if os.path.exists(mf):
        m = pd.read_csv(mf, sep="\t")
        keep = [c for c in ["ISC_cortex", "ISC_SalVentAttn"] if c in m.columns]
        D = D.merge(m[["sub", "event"] + keep], on=["sub", "event"], how="left")
    if ds == "sherlock":
        D["A"] = D["arousal_behav"]
    else:
        cp = pd.read_csv(os.path.join(OUT_DIR, "cpm_events_filmfest.tsv"), sep="\t")
        for k in FAIR:
            cp[k] = cp.groupby("sub")[k].transform(lambda v: (v - v.mean()) / v.std())
        cp["ind"] = cp[FAIR].mean(1)
        s, n = cp.groupby("event")["ind"].transform("sum"), cp.groupby("event")["ind"].transform("count")
        cp["fair3_grp"] = (s - cp["ind"]) / (n - 1)
        D = D.merge(cp[["sub", "event", "fair3_grp"]], on=["sub", "event"], how="left")
        D["A"] = D["fair3_grp"]
    return D


def models(ds, D):
    rng = np.random.default_rng(25)
    out = []
    ys = [c for c in D.columns if re.match(r"(ers|brs|ber)_", c)]
    cov = ["duration_tr", "recall_len"]

    def add(model, term, res, n, extra=None):
        if res is None:
            return
        b, se, p = res[term]
        r = dict(dataset=ds, model=model, term=term, beta=round(b, 4), lo=round(b - 1.96 * se, 4),
                 hi=round(b + 1.96 * se, 4), p=float(f"{p:.2g}"), n=n)
        if extra:
            r.update(extra)
        out.append(r)

    for y in ys:
        res, n = mixed(D, y, ["A"] + cov)
        add(f"{y} ~ arousal + length + recall_len", "A", res, n)
        if "ISC_cortex" in D:
            res, n = mixed(D, y, ["ISC_cortex", "A"] + cov)
            add(f"{y} ~ ISC_cortex + arousal + length + recall_len", "ISC_cortex", res, n)
            ra, _ = mixed(D.dropna(subset=[y]), "ISC_cortex", ["A", "duration_tr"])
            if ra is not None and res is not None:
                a, sa = ra["A"][0], ra["A"][1]
                b, sb = res["ISC_cortex"][0], res["ISC_cortex"][1]
                ab = rng.normal(a, sa, 20000) * rng.normal(b, sb, 20000)
                add(f"arousal -> ISC_cortex -> {y}", "ISC_cortex", res, n,
                    dict(indirect=round(float(np.median(ab)), 4), ind_lo=round(float(np.percentile(ab, 2.5)), 4),
                         ind_hi=round(float(np.percentile(ab, 97.5)), 4), ind_p_gt0=round(float((ab > 0).mean()), 3)))
        res, n = mixed(D, "recall_fidelity", [y, "A"] + cov)
        add(f"recall_fidelity ~ {y} + arousal + length + recall_len", y, res, n)
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(OUT_DIR, f"reinstatement_models_{ds}.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    main = R[R.model.str.contains("_cortex|_parcels|_Default|_SalVentAttn")]
    print(f"\n{ds}: reinstatement models (z-scored; random intercept per subject); all rows in the tsv")
    print(main.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("first", help="'check' or a dataset name")
    p.add_argument("dataset", nargs="?")
    p.add_argument("--subjects", nargs="*")
    a = p.parse_args()
    check = a.first == "check"
    ds = a.dataset if check else a.first
    if ds not in ("sherlock", "filmfest"):
        sys.exit("dataset must be sherlock or filmfest")
    ev = pd.read_csv(os.path.join(OUT_DIR, f"events_{ds}.tsv"), sep="\t")
    subs = a.subjects or sorted(os.path.basename(x) for x in glob.glob(os.path.join(AFNI_OUT, ds, "sub-*"))
                                if os.path.exists(os.path.join(x, "DONE")))
    if ds == "filmfest" and not a.subjects:
        subs = [s for s in subs if s in FILMFEST_15]
    rt = sherlock_timing() if ds == "sherlock" else filmfest_timing(subs)
    rt = rt[rt["sub"].isin(subs) & rt.event.isin(ev.event)]
    rt.to_csv(os.path.join(OUT_DIR, f"recall_timing_{ds}.tsv"), sep="\t", index=False)
    rec_task = "task-freerecall" if ds == "sherlock" else "task-recall_run-01"
    print(f"{ds}: {len(subs)} subjects with afni output; recall timing rows {len(rt)}, "
          f"events recalled per subject: {rt.groupby('sub').event.nunique().to_dict()}")
    for s in subs:
        have = os.path.exists(os.path.join(AFNI_OUT, ds, s, f"{s}_{rec_task}_errts_MNI3mm.nii.gz"))
        print(f"  {s}: recall errts {'found' if have else 'MISSING'}")
    if check:
        return
    labels = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    atlas_nii = os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_MNI2mm.nii.gz")
    P = {}
    for s in subs:
        r = subject_patterns(ds, s, ev, rt, atlas_nii, labels)
        if r is None or not r["recall"]:
            print(f"  {s}: no recall patterns, skipped", flush=True)
            continue
        P[s] = r
        print(f"  {s}: {len(r['movie'])} movie events, {len(r['recall'])} recalled events", flush=True)
    D = measures(P)
    D = add_covariates(ds, D)
    D.to_csv(os.path.join(OUT_DIR, f"reinstatement_{ds}.tsv"), sep="\t", index=False, float_format="%.5f")
    print(f"saved reinstatement_{ds}.tsv {D.shape}")
    cols = [c for c in D.columns if c.endswith("_cortex") and c[:3] in ("ers", "brs", "ber")]
    print("mean event-specific similarity (cortex; > 0 means reinstatement):")
    print(D[cols].describe().round(4).to_string())
    models(ds, D)


if __name__ == "__main__":
    sys.exit(main())
