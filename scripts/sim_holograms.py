"""Generate simulated off-axis holograms as Noise2Noise pairs for HoloDenoiser
PRETRAINING (paper Section 4.1 / Eq 4).

Per sample we build a clean hologram intensity from a random fringe carrier +
random smooth phase, then draw TWO independent Poisson realizations (noise1,
noise2) at a random electron dose -- an N2N pair with the same underlying signal.
The noise-free intensity is saved as the clean reference. Optional Linear-mode
degradation (MTF blur + Gaussian readout noise) mimics the integrating detector.

Writes HoloDenoiser's layout (template "Vacuum{}_dr{}_noise2{}"):
  <out>/VacuumSim_dr{dr}_noise2train/  fov_k.tif          (noise1, train)
  <out>/VacuumSim_dr{dr}_noise2val/    fov_k.tif          (noise1, val)
  <out>/VacuumSim_dr{dr}_noise2/       fov_k_noise2.tif   (noise2 target)
  <out>/VacuumSim_dr{dr}_clean/        fov_k_clean.tif    (clean, noise-free)

Run:
    python scripts/sim_holograms.py --out data/SimHolo --n 10000 --dr 10
Then pretrain with:
    --train_data_multi "<ABS>/data/SimHolo/Vacuum{}_dr{}_noise2{}" --rates Sim --doserates 10
"""
import argparse, os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile

SIZE = 512


def smooth_phase(rng, size, amp):
    """Random smooth low-frequency phase field, peak amplitude ~amp rad."""
    f = rng.standard_normal((size, size)).astype(np.float32)
    f = gaussian_filter(f, sigma=rng.uniform(20, 60))
    f -= f.mean()
    m = np.abs(f).max() + 1e-6
    return (f / m) * amp


def one_hologram(rng, size, linear):
    counts = float(rng.uniform(5, 80))          # electron dose (mean counts)
    V = float(rng.uniform(0.2, 0.5))            # fringe visibility
    spacing = float(rng.uniform(4, 16))         # pixels per fringe
    theta = float(rng.uniform(0, np.pi))        # fringe orientation
    f = size / spacing                          # cycles across the frame
    y, x = np.indices((size, size), dtype=np.float32)
    carrier = 2 * np.pi * f * (np.cos(theta) * x / size + np.sin(theta) * y / size)
    phase = smooth_phase(rng, size, rng.uniform(0.0, 3.0))
    clean = counts * (1.0 + V * np.cos(carrier + phase))      # noise-free intensity
    clean = np.clip(clean, 0, None).astype(np.float32)
    if linear:                                               # integrating-detector degradation
        clean = gaussian_filter(clean, sigma=0.8)            # MTF broadening
    n1 = rng.poisson(clean).astype(np.float32)
    n2 = rng.poisson(clean).astype(np.float32)
    if linear:
        n1 = n1 + rng.normal(0, 18.0 / 36.4, size=(size, size)).astype(np.float32)  # readout ~18 ADU / gain
        n2 = n2 + rng.normal(0, 18.0 / 36.4, size=(size, size)).astype(np.float32)
    return n1, n2, clean


def main(a):
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    d_tr = out / f"VacuumSim_dr{a.dr}_noise2train"
    d_va = out / f"VacuumSim_dr{a.dr}_noise2val"
    d_n2 = out / f"VacuumSim_dr{a.dr}_noise2"
    d_cl = out / f"VacuumSim_dr{a.dr}_clean"
    for d in (d_tr, d_va, d_n2, d_cl):
        d.mkdir(parents=True, exist_ok=True)

    n_val = max(1, a.n // 10)
    for k in range(a.n):
        n1, n2, clean = one_hologram(rng, SIZE, a.linear)
        split_dir = d_va if k < n_val else d_tr
        tifffile.imwrite(split_dir / f"fov_{k}.tif", n1)
        tifffile.imwrite(d_n2 / f"fov_{k}_noise2.tif", n2)
        tifffile.imwrite(d_cl / f"fov_{k}_clean.tif", clean)
        if (k + 1) % 500 == 0:
            print(f"  {k+1}/{a.n} generated", flush=True)
    print(f"\nDONE: {a.n} pairs ({a.n-n_val} train / {n_val} val) under {out}")
    print("\nPretrain with:")
    print(f'  --train_data_multi "{out.resolve()}/Vacuum{{}}_dr{{}}_noise2{{}}" \\')
    print(f'  --val_data_multi   "{out.resolve()}/Vacuum{{}}_dr{{}}_noise2{{}}" \\')
    print(f'  --rates Sim --doserates {a.dr}')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/SimHolo")
    ap.add_argument("--n", type=int, default=10000, help="number of N2N pairs")
    ap.add_argument("--dr", default="10", help="doserate label (folder token)")
    ap.add_argument("--linear", action="store_true", help="add Linear-mode MTF+readout degradation")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
