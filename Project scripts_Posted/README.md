# Analysis code

Scripts for all analyses in the manuscript and its Supplementary Information. 

## Software
- AFNI (01, 22, 59), AWS CLI (00, 33, 42)
- Python 3.8 or later: numpy, pandas, scipy, statsmodels, nibabel, nilearn, matplotlib, bctpy, sentence-transformers,
  Pillow (62), openpyxl (75)
- R 4.x: lme4, lmerTest, brms, bayestestR, dplyr, tidyr, sandwich, lmtest


## Input data

| Data | Source | Used by |
|---|---|---|
| Sherlock fMRI | OpenNeuro ds001132 | 00-32, 68, 69 |
| Film Festival fMRI | OpenNeuro ds004042 | 00-32, 68, 69 |
| Event arousal ratings (human and language-model ratings) | github.com/jadynpark/arousal_integration | 03 |
| Sherlock recall transcripts | github.com/ContextLab/sherlock-topic-model-paper | 03, 30, 68, 69 |
| Film Festival events and recall | github.com/jchenlab-jhu/filmfest | 03, 30, 68, 69 |
| Connectome-based arousal models, 208-region atlas | github.com/kannonb7/GeneralizedArousal | 14, 34, 63 |
| Schaefer 200-region atlas | github.com/ThomasYeoLab/CBIG | 02, 15, 19, 43, 63 |
| Tian subcortex atlas (S1) | github.com/yetianmed/subcortex | 02 |
| Film features | neuroscout.org | 10, 11 |
| NNDb-Teens fMRI, pupil, pulse | OpenNeuro ds008714 | 33-37, 46, 65 |
| Emo-FilM fMRI and physiology | OpenNeuro ds004892 | 33-37, 46 |
| Emo-FilM annotations | OpenNeuro ds004872 | 33, 36 |
| Locus coeruleus atlas (Ye et al., 2021), for the brainstem mask | NITRC, saved in `data/atlas_lc/` | 38 |
| HCP 7T movie data | Human Connectome Project S1200 (s3://hcp-openaccess; HCP account needed) | 42-44, 46, 47, 50, 57, 63, 65 |
| Brainstem Navigator atlas v1.1 (Bianciardi et al.) | NITRC (licence page), saved in `data/atlas_bstem/` | 57 |
| Propofol sedation fMRI (Kandeepan et al., 2020; Naci et al., 2018) | OpenNeuro ds003171 | 59, 60, 64 |
| Spoken-story pupil size and recall (event level) | behavioral sample of Park et al. (2026), from those authors on request; saved in `data/paranoia/` | 70 |

## Run order

Scripts are numbered in run order. Each script lists its inputs, outputs and command line at the top.

| Scripts | Analysis |
|---|---|
| 00-02 | Download, preprocessing, region time series (Sherlock, Film Festival) |
| 03 | Events, arousal ratings, recall fidelity |
| 04-09 | Event-level models: network integration, ISC and recall, mediation |
| 10-13, 19-20, 41 | Film-feature and sensory controls |
| 14-18 | Decoded arousal, viewer pairs, event boundaries |
| 21-23 | Robustness (5 mm smoothing, equal-length windows, brms) |
| 24-27 | Pattern change, regional maps, network-level pattern change (Note S3) |
| 28 | Window measures (idiosyncratic variance and autocorrelation, autoregressive and input coefficients) |
| 29-32, 45, 48, 49 | Integration and event length (Note S10), reinstatement at recall, crossed random effects, pooled and viewer-level models |
| 33-37 | Bodily arousal datasets (NNDb-Teens, Emo-FilM) |
| 38 | Brainstem mask used by 43 |
| 39-40 | Simulations (Note S4) |
| 42-44, 46, 47, 50 | HCP 7T replication, physiological noise, pupil timing, gaze (Notes S6-S8) |
| 51-53 | Figures |
| 54 | Systemic-signal control: viewer's own global-signal amplitude and local measures (Note S6; after 36, 44, optionally 46) |
| 55-56 | Effect sizes in raw units and random-effects meta-analysis across the five datasets (Note S12, Fig. S7) |
| 57 | Brainstem nuclei in the HCP 7T data (Note S15; after 43, 44) |
| 58 | Variance model fitted to bodily arousal (Note S13; after 36, 44, 54) |
| 59-60 | Propofol sedation: preprocessing and analysis (Note S14; 60 after 02, 28, 58) |
| 61-62 | Shared-response map and Figure 2 assembly (Fig. 2a; 62 after 52, 61) |
| 63 | HCP 7T variance model with arousal decoded from brain connectivity (Note S4; after 14, 43, 44) |
| 64 | Propofol variance model with head motion, jackknife over participants (Note S14; after 58, 60) |
| 65 | Phasic and tonic pupil size, eye-movement synchrony (Note S7; after 36, 44) |
| 66 | State-space model in the two films (Note S4; after 02, 03, 28) |
| 67 | Figure 5 (after 58, 63, 64, 66) |
| 68 | Shared and idiosyncratic parts of the encoding pattern and their reinstatement during recall (Note S11; after 01, 03, 30) |
| 69 | Hyperalignment control for 68: region-wise Procrustes alignment, cross-validated by movie run (Note S11; after 68) |
| 70 | Spoken-story sample: shared and individual pupil size and recall fidelity (Note S1; independent of the others) |
| 71 | Similarity of recall across viewers (Note S11; after 03, 30) |
| 72 | Propofol dose-response variance model across sedation levels (Note S14; after 60, 64) |
| 73 | Propofol within-participant trend in the model-free measures (Note S14; after 60) |
| 74 | Sensitivity of the propofol dose test at this sample size (Note S14; independent of the others) |
| 75 | Collect all result tables into one Excel file, `output/results_tables.xlsx` |
| 76 | Draw every figure in one run, from the tables in `output/` (run last) |
| 77 | Figure S3: arousal and ISC per network, mediation and robustness variants

## Figures

`76_make_all_figures.py` draws all of them in one run, from the tables in `output/`; the table below gives
the script behind each figure.

| Figure | Script | File in output/figures/ |
|---|---|---|
| Fig. 1 | 51_figures.py | Figure1 |
| Fig. 2 | 61_shared_response_map.py (panel a), 52_figures_main.py (panels b-e), 62_figure2_compose.py (assembly) | Figure_shared_response, Figure2_idiosyncratic, Figure2_main |
| Fig. 3 | 53_figure_bodily_arousal.py | Figure9 |
| Fig. 4 | 52_figures_main.py | Figure4_consequences |
| Fig. 5 | 67_figure3_mechanism.py | Figure3_mechanism |
| Fig. S1 | 51_figures.py | Figure5 |
| Fig. S2 | 25_region_network_effects.py | Figure7 |
| Fig. S3 | 77_figure_s3.py | FigureS3 |
| Fig. S4 | 51_figures.py | Figure4 |
| Fig. S5 | 51_figures.py | Figure2 |
| Fig. S6 | 51_figures.py | Figure8 |
| Fig. S7 | 56_meta_analysis.py | FigS7_meta_analysis (in output/meta_analysis/) |

