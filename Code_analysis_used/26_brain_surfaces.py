#!/usr/bin/env python3
# Brain surface images of the networks used in the figures.
# Input:
#   output/parcel_ts/atlas (02)
#   fsaverage5 surfaces (downloaded by nilearn)
# Output: output/figures/brain_icons/
# Run:    python3 26_brain_surfaces.py


import io
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PARCEL_DIR = os.environ.get("PARCEL_DIR", "output/parcel_ts")
OUT_DIR = os.environ.get("RESULTS_DIR", "output")
YEO = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
YEO_COL = {"Vis": "#781286", "SomMot": "#4682B4", "DorsAttn": "#00760E", "SalVentAttn": "#C43AFA",
           "Limbic": "#B5C96A", "Cont": "#E69422", "Default": "#CD3E4E"}


def vertex_labels(atl, aff, pial):
    inv = np.linalg.inv(aff)
    cen = pial.mean(0)
    d = cen - pial
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    votes = []
    for t in [0, 1, 2, 3]:
        p = pial + t * d
        ijk = np.rint(np.c_[p, np.ones(len(p))] @ inv.T)[:, :3].astype(int)
        for k in range(3):
            ijk[:, k] = np.clip(ijk[:, k], 0, atl.shape[k] - 1)
        votes.append(atl[ijk[:, 0], ijk[:, 1], ijk[:, 2]])
    V = np.array(votes).T
    out = np.zeros(len(V), int)
    for i, v in enumerate(V):
        v = v[v > 0]
        if len(v):
            vals, cnt = np.unique(v, return_counts=True)
            out[i] = vals[np.argmax(cnt)]
    return out


def render(xyz, faces, sulc, face_rgb, azim):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    light = np.array([np.cos(np.radians(azim)), np.sin(np.radians(azim)), .35])
    light /= np.linalg.norm(light)
    tri = xyz[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    shade = .6 + .4 * np.clip(nrm @ light, 0, 1)
    fc = np.c_[face_rgb * shade[:, None], np.ones(len(faces))]
    f = plt.figure(figsize=(3, 2.2))
    ax = f.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(tri, facecolors=fc, edgecolors="none", linewidths=0, antialiased=False))
    c, r = xyz.mean(0), (xyz.max(0) - xyz.min(0)).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=0, azim=azim)
    ax.axis("off")
    buf = io.BytesIO()
    f.savefig(buf, format="png", dpi=300, facecolor="white")
    plt.close(f)
    buf.seek(0)
    im = plt.imread(buf)[..., :3]
    keep = (im < .985).any(2)
    rows, cols = np.where(keep.any(1))[0], np.where(keep.any(0))[0]
    im, keep = im[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], keep[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return np.dstack([im, keep.astype(float)])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    import nibabel as nib
    from nilearn import datasets, surface
    lab = pd.read_csv(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_labels.tsv"), sep="\t")
    img = nib.load(os.path.join(PARCEL_DIR, "atlas", "Schaefer200_7net_TianS1_216_MNI2mm.nii.gz"))
    atl = np.asarray(img.dataobj).astype(int)
    net_of = dict(zip(lab["index"], lab["network"]))
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    out = os.path.join(OUT_DIR, "figures", "brain_icons")
    os.makedirs(out, exist_ok=True)
    surf = {}
    for hemi in ["left", "right"]:
        pial = np.asarray(surface.load_surf_mesh(fs[f"pial_{hemi}"])[0])
        infl = surface.load_surf_mesh(fs[f"infl_{hemi}"])
        xyz, faces = np.asarray(infl[0]), np.asarray(infl[1])
        sulc = np.asarray(surface.load_surf_data(fs[f"sulc_{hemi}"]))
        vnet = np.array([net_of.get(v, "") for v in vertex_labels(atl, img.affine, pial)])
        fn = np.where(vnet[faces[:, 1]] == vnet[faces[:, 2]], vnet[faces[:, 1]], vnet[faces[:, 0]])
        surf[hemi] = (xyz, faces, sulc, fn)
        np.savez_compressed(os.path.join(out, f"surf_{hemi}.npz"), xyz=xyz, faces=faces, sulc=sulc, fnet=fn)

    def picture(nets, views):
        ims = []
        for hemi, az in views:
            xyz, faces, sulc, fn = surf[hemi]
            gray = np.where(sulc[faces].mean(1) > 0, .62, .84)
            rgb = np.repeat(gray[:, None], 3, 1)
            for n in nets:
                rgb[fn == n] = to_rgb(YEO_COL[n])
            ims.append(render(xyz, faces, sulc, rgb, az))
        h = max(v.shape[0] for v in ims)
        pad = [np.vstack([v, np.zeros((h - v.shape[0], v.shape[1], 4))]) for v in ims]
        gap = np.zeros((h, int(.06 * pad[0].shape[1]), 4))
        row = [pad[0]]
        for v in pad[1:]:
            row += [gap, v]
        return np.clip(np.hstack(row), 0, 1)

    left2 = [("left", 180), ("left", 0)]
    four = [("left", 180), ("left", 0), ("right", 180), ("right", 0)]
    for name, nets in [("networks", YEO)] + [(n, [n]) for n in YEO]:
        plt.imsave(os.path.join(out, f"{name}.png"), picture(nets, left2))
        print(f"  saved brain_icons/{name}.png", flush=True)
    plt.imsave(os.path.join(out, "networks_4view.png"), picture(YEO, four))
    plt.imsave(os.path.join(out, "SalVentAttn_4view.png"), picture(["SalVentAttn"], four))
    print("  saved brain_icons/networks_4view.png, SalVentAttn_4view.png, surf_left/right.npz")
    print("Done. Now run: python3 51_figures.py")


if __name__ == "__main__":
    sys.exit(main())
