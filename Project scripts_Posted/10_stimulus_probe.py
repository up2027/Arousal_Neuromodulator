#!/usr/bin/env python3
# List the Sherlock stimulus features available from Neuroscout.
# Input:
#   neuroscout.org API (public)
# Output: output/neuroscout_sherlock_predictors.tsv
# Run:    python3 10_stimulus_probe.py


import json
import os
import sys
import urllib.request

API = "https://neuroscout.org/api"
OUT_DIR = "output"


def get(path):
    with urllib.request.urlopen(API + path, timeout=120) as r:
        return json.loads(r.read().decode())


def main():
    ds = get("/datasets")
    print("Neuroscout datasets:")
    for d in ds:
        print(f"  {d['id']:>3}  {d['name']:35s} tasks: {[t['name'] for t in d.get('tasks', [])]}")
    sher = [d for d in ds if d["name"] == "Sherlock"]
    if not sher:
        print("No dataset called Sherlock"); return 1
    d = sher[0]
    print("\nSherlock dataset fields:", {k: v for k, v in d.items() if k not in ("tasks", "description")})
    print("description:", json.dumps(d.get("description", ""))[:600])
    for t in d.get("tasks", []):
        print("  task:", json.dumps(t)[:400])
    runs = get(f"/runs?dataset_id={d['id']}")
    print(f"\n{len(runs)} runs. First 5:")
    for r in runs[:5]:
        print("  ", json.dumps(r)[:300])
    rid = runs[0]["id"]
    preds = get(f"/predictors?run_id={rid}")
    print(f"\n{len(preds)} predictors for run {rid}")
    os.makedirs(OUT_DIR, exist_ok=True)
    f = os.path.join(OUT_DIR, "neuroscout_sherlock_predictors.tsv")
    with open(f, "w") as fh:
        fh.write("id\tname\tsource\tdescription\n")
        for p in preds:
            src = (p.get("source") or p.get("extracted_feature", {}) or "")
            fh.write(f"{p['id']}\t{p['name']}\t{json.dumps(src)[:80]}\t{(p.get('description') or '')[:100]}\n")
    names = sorted(p["name"] for p in preds)
    print("names:", ", ".join(names))
    print("Saved", f)


if __name__ == "__main__":
    sys.exit(main())
