#!/usr/bin/env python3
"""
Sensitivity of the propofol dose test at this sample size.

Design: the dose model (72) gives the change in log viewer-specific variance per SD of alertness (b1 = -.147) with a
viewer-jackknife SE of .0753 (95% CI [-.294, .001]). Simulated studies of 17 participants: each participant has a
dose slope drawn from N(beta, tau^2); the study estimate is the mean slope, tested with the same delete-5 jackknife
(300 random subsets, SE = sqrt((n-d)/d * var), z test). tau is set so that the jackknife SE equals the observed .0753.
Power = share of simulated studies with p < .05 and the estimate in the true direction, for true slopes 0 to -.40.
Runs in seconds; no imaging data needed.
Input:  none (uses the estimates above)
Output: output/propofol/propofol_sensitivity.txt
"""


import os, sys
import numpy as np
from scipy.stats import norm

N, D, NB, NSIM = 17, 5, 300, 2000
SE_OBS, B_OBS = 0.0753, -0.147
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join("output", "propofol")
rng = np.random.default_rng(83)
tau = SE_OBS * np.sqrt(N)            # SE of a mean of N slopes = tau / sqrt(N)
infl = (N - D) / D
subsets = [rng.choice(N, N - D, replace=False) for _ in range(NB)]


def one_study(beta):
    s = rng.normal(beta, tau, N)
    est = s.mean()
    jk = np.array([s[k].mean() for k in subsets])
    se = np.sqrt(infl * jk.var())
    return est, se


lines = [f"Sensitivity: N = {N}, delete-{D} jackknife ({NB} subsets), {NSIM} simulated studies per effect; "
         f"tau = {tau:.4f} (so that SE = {SE_OBS})"]
calib = np.array([one_study(0.0)[1] for _ in range(NSIM)])
lines.append(f"Calibration: mean jackknife SE under the null = {calib.mean():.4f} (target {SE_OBS}); "
             f"false-positive rate at beta = 0 reported below")
lines.append("true_b1\tpower\tmean_est\tmean_SE")
res = []
for beta in [0, -.05, -.10, -.147, -.15, -.20, -.21, -.25, -.30, -.35, -.40]:
    E = np.array([one_study(beta) for _ in range(NSIM)])
    z = E[:, 0] / E[:, 1]
    p = 2 * norm.sf(np.abs(z))
    pw = np.mean((p < .05) & ((E[:, 0] < 0) if beta < 0 else True))
    res.append((beta, pw))
    lines.append(f"{beta:.3f}\t{pw:.3f}\t{E[:, 0].mean():.4f}\t{E[:, 1].mean():.4f}")
bb = np.linspace(0, -.5, 501)
pw_an = norm.cdf(np.abs(bb) / SE_OBS - 1.96)
mde80 = bb[np.argmax(pw_an >= .80)]
lines.append(f"Analytic z-test check: power at observed b1 {B_OBS} = {norm.cdf(abs(B_OBS) / SE_OBS - 1.96):.3f}; "
             f"smallest |b1| with 80% power = {abs(mde80):.3f} (= 2.80 x SE)")
lines.append(f"Awake vs deep: b1 -.187, SE {(.0035 + .3779) / 3.92:.4f}; analytic power "
             f"{norm.cdf(.187 / ((.0035 + .3779) / 3.92) - 1.96):.3f}")
txt = "\n".join(lines)
print(txt)
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "propofol_sensitivity.txt"), "w").write(txt + "\n")
