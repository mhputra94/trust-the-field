"""Demo langkah 1-3: simulate noisy hologram stack -> reconstruct -> error vs clean.
Jalankan dari root repo:  python scripts/demo_noise.py
"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from holo_challenge import noise_sim as ns
from holo_challenge.core import reconstruct, measurement

def only(base, **kw):
    c = ns.clean_config(base)
    for k, v in kw.items(): setattr(c, k, v)
    return c

def main(seed=0, out="results/noise_demo.png"):
    base = ns.NoiseConfig()
    variants = [
        ("clean",        ns.clean_config(base)),
        ("+drift",       only(base, drift_px=0.8)),
        ("+fringe vib",  only(base, fringe_phase_std=0.30, fringe_freq_std=0.05)),
        ("+beam damage", only(base, damage_phase_frac=0.15, damage_vis_frac=0.20)),
        ("+stigmator",   only(base, stigmator_strength=0.02)),
        ("ALL noise",    base),
    ]
    truth = ns.base_scene(seed)[0]; mtrue = measurement(truth)
    import os; os.makedirs(os.path.dirname(out), exist_ok=True)
    fig, ax = plt.subplots(3, len(variants), figsize=(3.5*len(variants), 10.5))
    print(f"{'variant':16s} meas-error(rad)")
    for j, (name, cfg) in enumerate(variants):
        o, r, ph, lg = ns.simulate(seed=seed, cfg=cfg)
        recs = [reconstruct(o[i], r[i]).phase for i in range(cfg.pairs)]
        pa = np.mean(recs, axis=0); pa -= pa.mean()
        merr = abs(measurement(pa) - mtrue)
        err = pa - truth; err -= err.mean()
        ax[0, j].imshow(o[0], cmap="gray"); ax[0, j].set_title(f"{name}\nhologram", fontsize=9)
        ax[1, j].imshow(pa, cmap="twilight", vmin=-1.2, vmax=1.2); ax[1, j].set_title(f"recon (avg {cfg.pairs})", fontsize=9)
        ax[2, j].imshow(err, cmap="RdBu_r", vmin=-0.6, vmax=0.6); ax[2, j].set_title(f"error  {merr:.3f} rad", fontsize=9)
        for i in range(3): ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        print(f"  {name:14s} {merr:.4f}")
    fig.suptitle("Steps 1-3: physical noise simulator | hologram -> reconstruction -> error", fontsize=13)
    fig.tight_layout(); fig.savefig(out, dpi=120, bbox_inches="tight")
    print("saved", out)

if __name__ == "__main__":
    main()
