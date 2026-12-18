#!/usr/bin/env python3
# Collect the result tables in output/ into one Excel workbook (one sheet per table).
# Input:
#   output/**/*.tsv (written by scripts 02-74)
# Output: output/results_tables.xlsx, output/results_tables_index.tsv
# Run:    python3 75_collect_tables_xlsx.py [--max-rows 200000]


import argparse
import glob
import os

import pandas as pd

OUT = "output"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=200000)
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(OUT, "**", "*.tsv"), recursive=True)
                   if "parcel_ts" not in f and "afni_preproc" not in f and os.sep + "physio" + os.sep not in f)
    rows, used = [], set()
    with pd.ExcelWriter(os.path.join(OUT, "results_tables.xlsx")) as xw:
        for f in files:
            try:
                d = pd.read_csv(f, sep="\t")
            except Exception:
                continue
            if len(d) > a.max_rows:
                rows.append(dict(file=os.path.relpath(f, OUT), sheet="", rows=len(d), note="too many rows, kept as tsv"))
                continue
            base = os.path.splitext(os.path.basename(f))[0][:28]
            sheet, k = base, 1
            while sheet in used:
                k += 1
                sheet = f"{base[:26]}_{k}"
            used.add(sheet)
            d.to_excel(xw, sheet_name=sheet, index=False)
            rows.append(dict(file=os.path.relpath(f, OUT), sheet=sheet, rows=len(d), note=""))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_tables_index.tsv"), sep="\t", index=False)
    print("done:", os.path.join(OUT, "results_tables.xlsx"), len(used), "sheets")


if __name__ == "__main__":
    main()
