#!/usr/bin/env python3
"""
Similarity of recall content across viewers, and whether it is higher in more arousing events.

Input:  output/events_<ds>.tsv, recall_<ds>.tsv, recall_sherlock_sentence_assignment.tsv,
  output/cpm_events_filmfest.tsv, data/filmfest/recall_scenematched/ (Film Festival texts, Lee & Chen events) or
  --ff-park-recall-dir (sub-XX_recall_concat.csv) if events_filmfest.tsv has no 'movie' column (Park events).
Run:    python3 71_recall_similarity.py --test   # Sherlock only, 200 permutations, writes nothing
        python3 71_recall_similarity.py   (needs sentence-transformers; ~5-15 min; after 03 and 30)
Output: output/recall_similarity/recall_similarity_{events_<ds>.tsv,models.tsv,summary.txt}
"""


import argparse
import os
import re

import numpy as np
import pandas as pd

DIR = "output"
OUT = os.path.join(DIR, "recall_similarity")
FAIR = ["Pupil_Rest", "EEG_Rest", "Pupil_Story"]


def zs(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)


class Emb:
    def __init__(self, test_fake=False):
        self.fake = test_fake
        if not test_fake:
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer("all-mpnet-base-v2")

    def __call__(self, texts):
        if self.fake:      # mock: bag-of-words hashing (for offline tests only)
            v = np.zeros((len(texts), 256))
            for i, t in enumerate(texts):
                for w in re.findall(r"\w+", str(t).lower()):
                    v[i, hash(w) % 256] += 1
            v += 1e-9
        else:
            v = np.asarray(self.m.encode(list(texts), batch_size=32, show_progress_bar=False))
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def texts_sherlock():
    a = pd.read_csv(os.path.join(DIR, "recall_sherlock_sentence_assignment.tsv"), sep="\t")
    a = a.sort_values(["sub", "sentence"])
    return {(s, int(e)): " ".join(g.text.astype(str)) for (s, e), g in a.groupby(["sub", "event"])}


def texts_filmfest(ev, park_dir):
    out = {}
    if "movie" in ev.columns:
        rdir = os.path.join("data", "filmfest", "recall_scenematched")
        evs = set(ev.event.astype(int))
        for s in range(1, 21):
            files = sorted(f for f in os.listdir(rdir) if f.startswith(f"sub-{s:02d}_recall"))
            if not files:
                continue
            r = pd.concat([pd.read_excel(os.path.join(rdir, f)) for f in files])
            b = {}
            for _, row in r.iterrows():
                for sc in re.findall(r"\d+", str(row.scenes)):
                    if int(sc) in evs:
                        b.setdefault(int(sc), []).append(str(row.text))
            out.update({(f"sub-{s:02d}", k): " ".join(v) for k, v in b.items()})
    else:
        for s in range(1, 21):
            f = os.path.join(park_dir, f"sub-{s:02d}_recall_concat.csv")
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f)
            for e, t in zip(ev.event, d["transcript"]):
                if isinstance(t, str) and t.strip():
                    out[(f"sub-{s:02d}", int(e))] = t
    return out


def arousal(ds, ev):
    if ds == "sherlock":
        return dict(zip(ev.event.astype(int), ev.arousal_behav))
    cp = pd.read_csv(os.path.join(DIR, "cpm_events_filmfest.tsv"), sep="\t")
    for m in FAIR:
        cp[m] = cp.groupby("sub")[m].transform(zs)
    cp["ind"] = cp[FAIR].mean(axis=1)
    return cp.groupby("event")["ind"].mean().to_dict()


def event_table(ds, emb, park_dir):
    ev = pd.read_csv(os.path.join(DIR, f"events_{ds}.tsv"), sep="\t")
    rc = pd.read_csv(os.path.join(DIR, f"recall_{ds}.tsv"), sep="\t")
    T = texts_sherlock() if ds == "sherlock" else texts_filmfest(ev, park_dir)
    A = arousal(ds, ev)
    av = dict(zip(ev.event.astype(int), emb(ev.annotation.astype(str).tolist())))
    keys = [k for k in T if k[1] in av]
    V = dict(zip(keys, emb([T[k] for k in keys])))
    fid_here = pd.DataFrame([(k[0], k[1], float(V[k] @ av[k[1]])) for k in keys], columns=["sub", "event", "fid_here"])
    chk = fid_here.merge(rc, on=["sub", "event"])
    chk = chk[chk.recalled == 1]
    r_chk = np.corrcoef(chk.fid_here, chk.recall_fidelity)[0, 1] if len(chk) > 2 else np.nan
    rows = []
    for e, g in ev.groupby("event"):
        e = int(e)
        ks = [k for k in keys if k[1] == e]
        if len(ks) < 3 or e not in A or not np.isfinite(A[e]):
            continue
        X = np.stack([V[k] for k in ks])
        a = av[e]
        Xr = X - np.outer(X @ a, a)
        Xr /= np.linalg.norm(Xr, axis=1, keepdims=True)
        iu = np.triu_indices(len(ks), 1)
        row = dict(event=e, arousal=A[e], duration=float(g.duration_tr.iloc[0]), n_recall=len(ks),
                   mean_fid=float((X @ a).mean()), sim_raw=float((X @ X.T)[iu].mean()),
                   sim_resid=float((Xr @ Xr.T)[iu].mean()))
        if "movie" in ev.columns:
            row["movie"] = g.movie.iloc[0]
        rows.append(row)
    return pd.DataFrame(rows), r_chk, len(chk)


def ols(d, y, covs, perm=0, rng=None):
    import statsmodels.api as sm
    Z = pd.DataFrame({c: zs(d[c]) for c in [y, "arousal"] + [c for c in covs if c != "movie"]})
    X = Z.drop(columns=[y])
    if "movie" in covs:
        X = pd.concat([X, pd.get_dummies(d["movie"], drop_first=True, dtype=float).set_index(X.index)], axis=1)
    X = sm.add_constant(X)
    f = sm.OLS(Z[y], X).fit(cov_type="HC3")
    b, se = f.params["arousal"], f.bse["arousal"]
    pp = np.nan
    if perm:
        Xp = X.copy(); null = []
        for _ in range(perm):
            Xp["arousal"] = rng.permutation(X["arousal"].values)
            null.append(sm.OLS(Z[y], Xp).fit().params["arousal"])
        pp = (1 + np.sum(np.abs(null) >= abs(b))) / (perm + 1)
    return dict(beta=b, se=se, lo=b - 1.96 * se, hi=b + 1.96 * se, p=f.pvalues["arousal"], p_perm=pp, n_events=len(d))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--fake-embed", action="store_true", help="offline mock only")
    ap.add_argument("--perm", type=int, default=5000)
    ap.add_argument("--ff-park-recall-dir", default=os.path.join(DIR, "park_recall"))
    a = ap.parse_args()
    rng = np.random.default_rng(81)
    emb = Emb(a.fake_embed)
    dss = ["sherlock"] if a.test else ["sherlock", "filmfest"]
    perm = 200 if a.test else a.perm
    rows, lines, tabs = [], [], {}
    for ds in dss:
        d, r_chk, n_chk = event_table(ds, emb, a.ff_park_recall_dir)
        tabs[ds] = d
        lines.append(f"{ds}: {len(d)} events with >= 3 recallers; recallers per event {d.n_recall.min()}-{d.n_recall.max()}; "
                     f"fidelity check r = {r_chk:.3f} over {n_chk} viewer-events")
        lines.append(f"  correlations (events): arousal-sim_raw {np.corrcoef(d.arousal, d.sim_raw)[0, 1]:.3f}, "
                     f"arousal-sim_resid {np.corrcoef(d.arousal, d.sim_resid)[0, 1]:.3f}, "
                     f"arousal-mean_fid {np.corrcoef(d.arousal, d.mean_fid)[0, 1]:.3f}, "
                     f"mean_fid-sim_raw {np.corrcoef(d.mean_fid, d.sim_raw)[0, 1]:.3f}")
        specs = [("M1", ["duration"]), ("M2", ["duration", "mean_fid", "n_recall"])]
        if "movie" in d.columns:
            specs.append(("M3", ["duration", "mean_fid", "n_recall", "movie"]))
        for y in ("sim_resid", "sim_raw"):
            for m, cv in specs:
                r = ols(d, y, cv, perm if m == "M2" else 0, rng)
                rows.append(dict(dataset=ds, outcome=y, model=m, covariates="+".join(cv), **r))
    M = pd.DataFrame(rows)
    for (y, m), g in M.groupby(["outcome", "model"]):
        if g.dataset.nunique() == 2:
            w = 1 / g.se ** 2
            b = (w * g.beta).sum() / w.sum(); se = np.sqrt(1 / w.sum())
            from scipy.stats import norm
            rows.append(dict(dataset="pooled", outcome=y, model=m, beta=b, se=se, lo=b - 1.96 * se, hi=b + 1.96 * se,
                             p=2 * norm.sf(abs(b / se))))
    M = pd.DataFrame(rows)
    with pd.option_context("display.width", 220):
        lines += ["", "Arousal -> recall similarity across viewers (event level, standardized beta, HC3; "
                      "PRIMARY = sim_resid M2):", M.round(4).to_string(index=False)]
    print("\n".join(lines), flush=True)
    if a.test:
        print("TEST ONLY: nothing written")
        return
    os.makedirs(OUT, exist_ok=True)
    for ds, d in tabs.items():
        d.to_csv(os.path.join(OUT, f"recall_similarity_events_{ds}.tsv"), sep="\t", index=False, float_format="%.6g")
    M.to_csv(os.path.join(OUT, "recall_similarity_models.tsv"), sep="\t", index=False, float_format="%.6g")
    open(os.path.join(OUT, "recall_similarity_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("STEP 81 DONE:", OUT)


if __name__ == "__main__":
    main()
