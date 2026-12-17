"""Reconstruction output & improvement on one sample.

Shows the workflow's explicit outputs — phase map AND phase-gradient map — and
the improvement from a single noisy frame (before) to the 16-frame reconstruction
(after), scored against the known synthetic truth.

Run from repo root:  python scripts/recon_improvement.py
"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from holo_challenge import noise_sim as ns
from holo_challenge.core import reconstruct

B = 8  # ignore frame edge for metrics


def rms(a, b):
    d = (a - b)[B:-B, B:-B]; return float(np.sqrt(np.mean(d ** 2)))


def gmag(a, sigma=1.5):
    a = gaussian_filter(a, sigma)          # differentiation amplifies noise; smooth lightly first
    gy, gx = np.gradient(a); return np.hypot(gy, gx)


def grms(a, b):
    d = (gmag(a) - gmag(b))[B:-B, B:-B]; return float(np.sqrt(np.mean(d ** 2)))


def main(seed=107, out="results/recon_improvement.png"):
    cfg = ns.NoiseConfig(counts=28, visibility=0.33, pairs=16, drift_px=0.6,
                         fringe_phase_std=0.12, fringe_freq_std=0.02,
                         damage_phase_frac=0.0, damage_vis_frac=0.0, stigmator_strength=0.0)
    o, r, _, _ = ns.simulate(seed, cfg)
    truth = ns.base_scene(seed)[0]; truth = truth - truth.mean()
    p1 = reconstruct(o[0], r[0]).phase; p1 -= p1.mean()                               # before: 1 frame
    p16 = np.mean([reconstruct(o[i], r[i]).phase for i in range(cfg.pairs)], 0)       # after: 16 frames
    p16 -= p16.mean()
    r1, r16 = rms(p1, truth), rms(p16, truth)
    g1, g16 = grms(p1, truth), grms(p16, truth)
    print(f"phase RMSE  {r1:.3f} -> {r16:.3f} rad  ({100*(1-r16/r1):.0f}% lower)")
    print(f"grad  RMSE  {g1:.4f} -> {g16:.4f}       ({100*(1-g16/g1):.0f}% lower)")

    fig, ax = plt.subplots(2, 3, figsize=(15, 9.6)); vph = 1.1; gvmax = np.percentile(gmag(truth), 99)
    rowp = [("Ground truth", truth, None), ("Before · 1 frame", p1, r1), ("After · reconstructed (16)", p16, r16)]
    for j, (t, img, e) in enumerate(rowp):
        ax[0, j].imshow(img, origin="lower", cmap="RdBu_r", vmin=-vph, vmax=vph)
        ax[0, j].set_title(t + ("" if e is None else f"\nphase RMSE = {e:.3f} rad"), fontsize=12.5)
        ax[1, j].imshow(gmag(img), origin="lower", cmap="magma", vmin=0, vmax=gvmax)
        ge = None if j == 0 else (g1 if j == 1 else g16)
        ax[1, j].set_title(("∇phase — ground truth" if j == 0 else f"∇phase magnitude\ngrad RMSE = {ge:.4f}"), fontsize=12)
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("PHASE", fontsize=13, fontweight="bold")
    ax[1, 0].set_ylabel("PHASE GRADIENT", fontsize=13, fontweight="bold")
    fig.suptitle(f"Reconstruction output & improvement on one sample  —  "
                 f"phase RMSE {r1:.3f} → {r16:.3f} ({100*(1-r16/r1):.0f}% lower),  "
                 f"gradient RMSE {g1:.4f} → {g16:.4f} ({100*(1-g16/g1):.0f}%)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    import os; os.makedirs("results", exist_ok=True)
    fig.savefig(out, dpi=135, bbox_inches="tight"); print("saved", out)


if __name__ == "__main__":
    main()
