#!/usr/bin/env python3
# Event tables (timing, arousal ratings) and recall fidelity per participant and event.
# Input:
#   data/repos/arousal_integration (arousal ratings)
#   data/repos/sherlock-topic-model-paper (recall transcripts)
#   data/repos/filmfest (events, recall)
#   data/openneuro/ (dataset README and events files)
# Output: output/events_<dataset>.tsv, output/recall_<dataset>.tsv
# Run:    python3 03_events_and_recall.py sherlock|filmfest


import argparse
import os
import re
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = "data/repos"
OUT_DIR = "output"
SHERLOCK_README = "data/openneuro/ds001132_sherlock/README"
FILMFEST_BIDS = "data/openneuro/ds004042_filmfest"
TR = 1.5

REPOS = {
    "arousal_integration": "https://github.com/jadynpark/arousal_integration.git",
    "sherlock-topic-model-paper": "https://github.com/ContextLab/sherlock-topic-model-paper.git",
    "filmfest": "https://github.com/jchenlab-jhu/filmfest.git",
}


def repo(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.isdir(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        print(f"  cloning {name} ...")
        subprocess.run(["git", "clone", "--depth", "1", REPOS[name], path], check=True)
    return path


class Embedder:
    def __init__(self, kind):
        self.kind = kind
        if kind == "use":
            import tensorflow_hub as hub
            self.model = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-mpnet-base-v2")

    def __call__(self, texts):
        if self.kind == "use":
            v = np.asarray(self.model(list(texts)))
        else:
            v = np.asarray(self.model.encode(list(texts), batch_size=32, show_progress_bar=False))
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def read_llm_ratings(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    it = [c for c in d.columns if c.startswith("iter")]
    return pd.Series(d[it].mean(axis=1).values / 2.0, index=d["event"].values)


def parse_sherlock_readme(path):
    t = open(path, encoding="latin1").read()

    def scene_block(txt):
        rows = [l.split() for l in txt.strip().splitlines()]
        return [(int(r[0]), int(r[1]), int(r[2])) for r in rows if len(r) == 3 and r[0].isdigit()]

    m1 = t.split("Movie Scan 1")[1].split("Movie Scan 2")[0]
    m2 = t.split("Movie Scan 2")[1].split("Scene number (matching the movie)")[0]
    scenes = []
    for sc, on, off in scene_block(m1):
        scenes.append((sc, "task-sherlockPart1", on, off, on, off))
    for sc, on, off in scene_block(m2):
        scenes.append((sc + 27, "task-sherlockPart2", on, off, on + 946, off + 946))
    scenes = pd.DataFrame(scenes, columns=["event", "run", "on", "off", "on_all", "off_all"])

    rec = t.split("Onset/Offset of each RECALL scene")[1].split("To check your results")[0]
    parts = re.split(r"Subject (\d+):", rec)[1:]
    recall = {}
    for i in range(0, len(parts), 2):
        rows = [l.split() for l in parts[i + 1].strip().splitlines()]
        rows = [tuple(map(int, r)) for r in rows if len(r) == 3 and r[0].isdigit()]
        recall[int(parts[i])] = pd.DataFrame(rows, columns=["event", "on", "off"])
    return scenes, recall


def split_sentences(text):
    text = re.sub(r"\s+", " ", text.replace(chr(0xFFFD), "'"))
    s = re.split(r"(?<=[.!?])\s+", text)
    return [x.strip() for x in s if len(x.split()) >= 3]


def sherlock(args):
    rating_repo = repo("arousal_integration")
    stm = repo("sherlock-topic-model-paper")
    scenes, recall = parse_sherlock_readme(SHERLOCK_README)

    seg = pd.read_excel(os.path.join(stm, "data/raw/Sherlock_Segments_1000_NN_2017.xlsx"))
    seg = seg.dropna(subset=["Start Time (TRs, 1.5s)"])
    mid = (seg["Start Time (TRs, 1.5s)"] + seg["End Time (TRs, 1.5s)"]) / 2
    ann, seg_arousal = [], []
    arcols = [c for c in seg.columns if c.startswith("Arousal - Rater")]
    for _, r in scenes.iterrows():
        sel = (mid >= r.on_all - 0.5) & (mid <= r.off_all + 0.5)
        ann.append(" ".join(seg.loc[sel, "Scene Details - A Level "].dropna().astype(str)))
        seg_arousal.append(pd.to_numeric(seg.loc[sel, arcols].stack(), errors="coerce").mean())
    scenes["annotation"] = ann
    scenes["arousal_segments_4raters"] = seg_arousal

    llm = read_llm_ratings(os.path.join(rating_repo, "audiovisual/data/2_sherlock/arousal_ratings/Sherlock_arousal_LLM.csv"))
    beh = pd.read_csv(os.path.join(rating_repo, "audiovisual/data/2_sherlock/arousal_ratings/"
                                         "Sherlock_arousal_behav_allSubj.csv"), encoding="utf-8-sig")
    beh = pd.Series(beh.mean(axis=1, skipna=True).values, index=np.arange(1, len(beh) + 1))

    ev = scenes[scenes.event.isin(llm.index)].copy()
    ev["start_tr"] = ev.on - 1
    ev["end_tr"] = ev.off - 1
    ev["duration_tr"] = ev.off - ev.on + 1
    ev["arousal_llm"] = ev.event.map(llm)
    ev["arousal_behav"] = ev.event.map(beh)
    ev = ev[["event", "run", "start_tr", "end_tr", "duration_tr", "arousal_llm", "arousal_behav",
             "arousal_segments_4raters", "annotation"]]

    emb = Embedder(args.embed)
    ann_vec = dict(zip(ev.event, emb(ev.annotation.tolist())))
    rows, assign_rows = [], []
    for s in range(1, 17):
        nn = s if s <= 4 else s + 1
        txt = open(os.path.join(stm, f"data/raw/NN{nn} transcript.txt"), encoding="cp1252", errors="replace").read()
        sents = split_sentences(txt)
        rt = recall[s]
        rt = rt[rt.event.isin(ev.event)]
        if len(sents) == 0 or len(rt) == 0:
            continue
        words = np.cumsum([len(x.split()) for x in sents])
        frac = (words - np.array([len(x.split()) for x in sents]) / 2) / words[-1]
        t0, t1 = rt.on.min(), rt.off.max()
        est = t0 + frac * (t1 - t0)
        svec = emb(sents)
        assigned = {e: [] for e in rt.event.unique()}
        for k, (sent, tk) in enumerate(zip(sents, est)):
            dist = np.maximum(0, np.maximum(rt.on.values - tk, tk - rt.off.values))
            cand = rt.event.values[dist <= args.window]
            if len(cand) == 0:
                cand = rt.event.values[[np.argmin(dist)]]
            cand = np.unique(cand)
            sims = [svec[k] @ ann_vec[c] for c in cand]
            best = cand[int(np.argmax(sims))]
            assigned[best].append(sent)
            assign_rows.append((f"sub-{s:02d}", k, round(tk, 1), best, round(max(sims), 3), sent))
        texts = {e: " ".join(v) for e, v in assigned.items() if v}
        fid = {}
        if texts:
            vv = emb(list(texts.values()))
            fid = {e: float(v @ ann_vec[e]) for e, v in zip(texts.keys(), vv)}
        for e in ev.event:
            rec = int(e in set(rt.event))
            rows.append((f"sub-{s:02d}", e, rec, fid.get(e, 0.0) if rec else 0.0))
        print(f"  sub-{s:02d}: {len(sents)} sentences, {rt.event.nunique()} scenes recalled")
    rc = pd.DataFrame(rows, columns=["sub", "event", "recalled", "recall_fidelity"])
    pd.DataFrame(assign_rows, columns=["sub", "sentence", "est_tr", "event", "similarity", "text"]).to_csv(
        os.path.join(OUT_DIR, f"recall_sherlock{args.tag}_sentence_assignment.tsv"), sep="\t", index=False)
    return ev, rc


def mmss(x):
    x = float(x)
    m = int(np.floor(x + 1e-9))
    return m * 60 + round((x - m) * 100)


def filmfest_leechen(args):
    ff = repo("filmfest")
    a = pd.read_excel(os.path.join(ff, "annotations/FilmFestival_movie_annotation_JL.xlsx"))
    a["Scanning run"] = a["Scanning run"].ffill()
    a["Movie title"] = a["Movie title"].ffill()
    a["seg"] = a["Segment number"].ffill()
    coarse = a.dropna(subset=["Segment number"]).copy()
    coarse["run"] = np.where(coarse["Scanning run"].str.contains("1"), "task-movie_run-01", "task-movie_run-02")
    coarse["start_sec"] = coarse["Segment start time (min.sec)"].apply(mmss)
    n_run1 = (coarse.run == "task-movie_run-01").sum()
    coarse["event"] = np.where(coarse.run == "task-movie_run-01", coarse["Segment number"],
                               coarse["Segment number"] + n_run1).astype(int)
    text = a.groupby(["Scanning run", "seg"], sort=False)["Description"].apply(
        lambda x: " ".join(x.dropna().astype(str))).reset_index()
    coarse = coarse.merge(text, on=["Scanning run", "seg"], suffixes=("", "_all"))
    rows = []
    for run, g in coarse.groupby("run", sort=False):
        evpath = os.path.join(FILMFEST_BIDS, f"{run}_events.tsv")
        run_end = None
        if os.path.exists(evpath):
            evf = pd.read_csv(evpath, sep="\t")
            run_end = (evf.onset + evf.duration).max() - 3
        g = g.sort_values("start_sec")
        ends = list(g.start_sec.values[1:]) + [run_end if run_end else g.start_sec.values[-1] + 30]
        for (_, r), e in zip(g.iterrows(), ends):
            rows.append((r.event, run, r["Movie title"], r.start_sec, e, r.Description_all))
    ev = pd.DataFrame(rows, columns=["event", "run", "movie", "start_sec", "end_sec", "annotation"])
    ev = ev[~ev.movie.str.contains("Cartoon")]
    first = ev.groupby("movie", sort=False).head(1).index
    ev = ev.drop(first)
    ev["start_tr"] = np.floor(ev.start_sec / TR).astype(int)
    ev["end_tr"] = np.ceil(ev.end_sec / TR).astype(int) - 1
    ev["duration_tr"] = ev.end_tr - ev.start_tr + 1
    ev["arousal_llm"] = np.nan
    ev["arousal_behav"] = np.nan
    print(f"  {len(ev)} Lee & Chen events (expected 202)")

    emb = Embedder(args.embed)
    ann_vec = dict(zip(ev.event, emb(ev.annotation.tolist())))
    rows = []
    rdir = os.path.join(ff, "recall_scenematched")
    for s in range(1, 21):
        files = sorted(f for f in os.listdir(rdir) if f.startswith(f"sub-{s:02d}_recall"))
        if not files:
            continue
        r = pd.concat([pd.read_excel(os.path.join(rdir, f)) for f in files])
        bucket = {}
        for _, row in r.iterrows():
            for sc in re.findall(r"\d+", str(row.scenes)):
                sc = int(sc)
                if sc in ann_vec:
                    bucket.setdefault(sc, []).append(str(row.text))
        texts = {k: " ".join(v) for k, v in bucket.items()}
        fid = {}
        if texts:
            vv = emb(list(texts.values()))
            fid = {k: float(v @ ann_vec[k]) for k, v in zip(texts.keys(), vv)}
        for e in ev.event:
            rows.append((f"sub-{s:02d}", e, int(e in fid), fid.get(e, 0.0)))
        print(f"  sub-{s:02d}: {len(fid)} events recalled")
    rc = pd.DataFrame(rows, columns=["sub", "event", "recalled", "recall_fidelity"])
    ev = ev[["event", "run", "start_tr", "end_tr", "duration_tr", "arousal_llm", "arousal_behav", "movie", "annotation"]]
    return ev, rc


def filmfest_original_events(args):
    rating_repo = repo("arousal_integration")
    ev = pd.read_csv(args.original_events_csv)
    ev["start_tr"] = np.floor(ev.start_sec / TR).astype(int)
    ev["end_tr"] = np.ceil(ev.end_sec / TR).astype(int) - 1
    ev["duration_tr"] = ev.end_tr - ev.start_tr + 1
    llm = read_llm_ratings(os.path.join(rating_repo, "audiovisual/data/1_filmfestival/arousal_ratings/FilmFest_arousal_LLM.csv"))
    beh = pd.read_csv(os.path.join(rating_repo, "audiovisual/data/1_filmfestival/arousal_ratings/"
                                         "FilmFest_arousal_behav_allSubj.csv"), encoding="utf-8-sig")
    ev["arousal_llm"] = ev.event.map(llm)
    ev["arousal_behav"] = ev.event.map(pd.Series(beh.mean(axis=1).values, index=np.arange(1, len(beh) + 1)))
    emb = Embedder(args.embed)
    av = emb(ev.annotation.astype(str).tolist())
    rows = []
    for s in range(1, 21):
        f = os.path.join(args.original_recall_dir, f"sub-{s:02d}_recall_concat.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        for k, (e, t) in enumerate(zip(ev.event, d["transcript"])):
            ok = isinstance(t, str) and t.strip() != ""
            rows.append((f"sub-{s:02d}", e, int(ok), float(emb([t])[0] @ av[k]) if ok else 0.0))
    rc = pd.DataFrame(rows, columns=["sub", "event", "recalled", "recall_fidelity"])
    return ev, rc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["sherlock", "filmfest"])
    p.add_argument("--embed", choices=["st", "use"], default="st")
    p.add_argument("--window", type=float, default=25, help="Sherlock: +/- TRs around a sentence's time")
    p.add_argument("--events", choices=["leechen", "original"], default="leechen", help="Film Festival events")
    p.add_argument("--original-events-csv")
    p.add_argument("--original-recall-dir")
    p.add_argument("--tag", default="", help="suffix for the recall file only, e.g. _use -> recall_<ds>_use.tsv "
                   "(events_<ds>.tsv is not rewritten when a tag is given)")
    args = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.dataset == "sherlock":
        ev, rc = sherlock(args)
    elif args.events == "original":
        ev, rc = filmfest_original_events(args)
    else:
        ev, rc = filmfest_leechen(args)
    if not args.tag:
        ev.to_csv(os.path.join(OUT_DIR, f"events_{args.dataset}.tsv"), sep="\t", index=False)
    rc.to_csv(os.path.join(OUT_DIR, f"recall_{args.dataset}{args.tag}.tsv"), sep="\t", index=False)
    print(f"Saved recall_{args.dataset}{args.tag}.tsv ({len(ev)} events) to {OUT_DIR}"
          + ("" if args.tag else f" and events_{args.dataset}.tsv"))
    print("Mean recall fidelity:", rc.recall_fidelity.mean().round(3),
          " proportion recalled:", rc.recalled.mean().round(3))


if __name__ == "__main__":
    sys.exit(main())
