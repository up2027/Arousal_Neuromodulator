#!/usr/bin/env python3
# Draw every figure of the paper and the Supplementary Information in one run, from the tables in output/.
# Input:
#   output/ tables written by 02-66 (no imaging data is read again)
# Output: output/figures/ (Figs. 1-5, S1-S6) and output/meta_analysis/ (Fig. S7)
# Run:    python3 76_make_all_figures.py [--skip-icons]

import argparse
import os
import subprocess
import sys

STEPS = [
    ("26_brain_surfaces.py", [], "brain icons used by Figs. 1, 2, S1-S6"),
    ("51_figures.py", [], "Fig. 1 and Figs. S1, S3, S4, S5, S6"),
    ("52_figures_main.py", [], "Figs. 2 (panels b-e) and 4"),
    ("53_figure_bodily_arousal.py", [], "Fig. 3"),
    ("25_region_network_effects.py", ["--plot"], "Fig. S2"),
    ("61_shared_response_map.py", ["--plot-only"], "Fig. 2 (panel a)"),
    ("62_figure2_compose.py", [], "Fig. 2 assembled"),
    ("56_meta_analysis.py", [], "Fig. S7"),
    ("77_figure_s3.py", [], "Fig. S3"),
    ("67_figure3_mechanism.py", [], "Fig. 5"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-icons", action="store_true", help="skip 26 if output/figures/brain_icons exists")
    a = ap.parse_args()
    done, failed = [], []
    for script, args, what in STEPS:
        if a.skip_icons and script.startswith("26_") and os.path.isdir(os.path.join("output", "figures", "brain_icons")):
            continue
        print(f"\n=== {script}: {what}", flush=True)
        r = subprocess.run([sys.executable, script] + args)
        (done if r.returncode == 0 else failed).append(script)
    print("\ndone:", ", ".join(done))
    if failed:
        print("failed:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
