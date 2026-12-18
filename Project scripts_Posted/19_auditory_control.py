#!/usr/bin/env python3
# Auditory-cortex activity per event (Sherlock), used as a covariate.
# Input:
#   output/parcel_ts/sherlock/*_ga208.tsv (14)
#   output/events_sherlock.tsv (03)
# Output: output/auditory_sherlock.tsv
# Run:    python3 19_auditory_control.py



import glob
import os
import sys
import urllib.request
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PARCEL_DIR = "output/parcel_ts/sherlock"
OUT_DIR = "output"
SCH17 = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/"
         "Schaefer2018_LocalGlobal/Parcellations/MNI/Centroid_coordinates/"
         "Schaefer2018_200Parcels_17Networks_order_FSLMNI152_2mm.Centroid_RAS.csv")
SHIFT, MIN_TR = 3, 5


def fz(r):
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def colcorr(a, b):
    a = a - np.nanmean(a, 0)
    b = b - np.nanmean(b, 0)
    den = np.sqrt(np.nansum(a * a, 0) * np.nansum(b * b, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(a * b, 0) / den


def main():
    f = os.path.join("data", "repos", "Schaefer200_17N_centroids.csv")
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        urllib.request.urlretrieve(SCH17, f)
    net17 = pd.read_csv(f)["ROI Name"].str.split("_").str[2].values
    groups = {"Aud": np.where(net17 == "SomMotB")[0], "SomMotA": np.where(net17 == "SomMotA")[0],
              "SalVentAttn17": np.where(np.isin(net17, ["SalVentAttnA", "SalVentAttnB"]))[0]}
    print("ROIs per group:", {k: len(v) for k, v in groups.items()})
    ev = pd.read_csv(os.path.join(OUT_DIR, "events_sherlock.tsv"), sep="\t")
    data = {}
    for p in sorted(glob.glob(os.path.join(PARCEL_DIR, "sub-*", "*_crop_ga208.tsv"))):
        s = os.path.basename(p).split("_")[0]
        run = os.path.basename(p)[len(s) + 1:].replace("_crop_ga208.tsv", "")
        x = pd.read_csv(p, sep="\t").values[:, :200].astype(float)
        data.setdefault(s, {})[run] = (x - np.nanmean(x, 0)) / np.nanstd(x, 0)
    subs = sorted(data)
    print(f"Sherlock: {len(subs)} subjects, {len(ev)} events")
    rows = []
    for _, e in ev.iterrows():
        a, b = int(e.start_tr) + SHIFT, int(e.end_tr) + SHIFT + 1
        have = [s for s in subs if e.run in data[s]]
        T = min(len(data[s][e.run]) for s in have)
        if b > T or b - a < MIN_TR:
            continue
        seg = {s: data[s][e.run][a:b] for s in have}
        total = sum(np.nan_to_num(seg[s]) for s in have)
        for s in have:
            X = seg[s]
            z = fz(colcorr(X, (total - np.nan_to_num(X)) / (len(have) - 1)))
            row = {"sub": s, "event": e.event}
            for g, idx in groups.items():
                row[f"ISC_{g}"] = np.nanmean(z[idx])
            row["Aud_act"] = np.nanmean(X[:, groups["Aud"]])
            rows.append(row)
    d = pd.DataFrame(rows)
    tot = d.groupby("event").Aud_act.transform("sum")
    n = d.groupby("event").Aud_act.transform("count")
    d["Aud_act_grp"] = (tot - d.Aud_act) / (n - 1)
    d.to_csv(os.path.join(OUT_DIR, "auditory_sherlock.tsv"), sep="\t", index=False, float_format="%.5f")
    g = d.groupby("event").mean(numeric_only=True).join(ev.set_index("event")[["arousal_behav", "duration_tr"]])
    print(f"{d['sub'].nunique()} subjects, {d.event.nunique()} events")
    print("Event level r (group means):")
    print(g[["ISC_Aud", "ISC_SomMotA", "ISC_SalVentAttn17", "Aud_act", "arousal_behav", "duration_tr"]]
          .corr().round(2).to_string())
    print("\nSaved auditory_sherlock.tsv. Next: Rscript 20_auditory_control_models.R quick")
    return 0


if __name__ == "__main__":
    sys.exit(main())
