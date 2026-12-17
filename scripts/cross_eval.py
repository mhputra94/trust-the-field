"""Apples-to-apples 3-way comparison on ONE honest benchmark.

All methods are scored by SYNTHETIC phase RMSE vs ground truth (the only metric
with both a real specimen signal AND a known answer, so over-smoothing is
penalised). Identical scenes (seed 123, n=60) as train_denoiser.evaluate_synth,
so numbers line up with earlier runs.

Methods:
  raw 1-frame            : no processing            (baseline)
  training-free avg 16   : averaging, NO training, NO dataset
  NN trained on vacuum   : training WITHOUT synthetic (Noise2Noise on real data)
  NN trained on synthetic: training WITH synthetic (supervised)

Run on the GPU box:
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src python -u scripts/cross_eval.py
"""
import json, sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent           # .../scripts
_ROOT = _HERE.parent                              # repo root
sys.path[:0] = [str(_HERE), str(_ROOT / "src")]   # find train_denoiser + holo_challenge

import numpy as np
import torch

from holo_challenge import noise_sim as ns
from train_denoiser import UNet, recon_phase, DEV, B


def load(path, holo=False):
    if not Path(path).exists():
        return None
    net = UNet(32, blurpool=holo, fourier=holo, per_image_scale=holo).to(DEV)
    net.load_state_dict(torch.load(path, map_location=DEV))
    net.eval()
    return net


@torch.no_grad()
def run(n=60, out="results/denoiser"):
    rng = np.random.default_rng(123)
    f = lambda a, b: float(np.sqrt(np.mean(((a - b)[B:-B, B:-B]) ** 2)))

    nn_vac = load(Path(out) / "denoiser_vacuum.pt")
    nn_syn = load(Path(out) / "denoiser_synthetic.pt")
    nn_holo = load(Path(out) / "denoiser_synthetic_holo.pt", holo=True)

    den = lambda net, arr: net(torch.tensor(arr[None, None], device=DEV)).cpu().numpy()[0, 0]

    raw, avg, dvac, dsyn, dholo = [], [], [], [], []
    syn_on_avg, avg_of_syn = [], []   # NN given 16x frames, two ways
    for _ in range(n):
        seed = int(rng.integers(0, 2**31))
        o, r, _, _ = ns.simulate(seed, ns.NoiseConfig(
            counts=28, visibility=0.33, pairs=16,
            drift_px=0.0, fringe_phase_std=0.12, fringe_freq_std=0.02))
        t = ns.base_scene(seed)[0]; t = (t - t.mean()).astype(np.float32)
        frames = [recon_phase(o[i], r[i]) for i in range(16)]
        p1 = frames[0]; p16 = np.mean(frames, 0)
        raw.append(f(p1, t)); avg.append(f(p16, t))
        if nn_vac is not None:
            dvac.append(f(den(nn_vac, p1), t))
        if nn_syn is not None:
            dsyn.append(f(den(nn_syn, p1), t))
            # same 16 frames as averaging, fed to the NN two ways:
            syn_on_avg.append(f(den(nn_syn, p16), t))                       # average -> NN
            avg_of_syn.append(f(np.mean([den(nn_syn, fr) for fr in frames], 0), t))  # NN each -> average
        if nn_holo is not None:
            dholo.append(f(den(nn_holo, p1), t))

    rows = [
        ("raw 1-frame (baseline)",          np.mean(raw),  "1x"),
        ("training-free averaging 16",      np.mean(avg),  "16x"),
    ]
    if dvac:
        rows.append(("NN trained on vacuum (no synth)", np.mean(dvac), "1x"))
    if dsyn:
        rows.append(("NN trained on synthetic",         np.mean(dsyn), "1x"))
        rows.append(("averaging 16 -> NN(synth)",       np.mean(syn_on_avg), "16x"))
        rows.append(("NN(synth) per-frame -> avg 16",   np.mean(avg_of_syn), "16x"))
    if dholo:
        rows.append(("NN synthetic + holo arch (1fr)",  np.mean(dholo), "1x"))

    print(f"\nSYNTHETIC phase RMSE vs truth  (same 128x128, {n} scenes)\n")
    print(f"  {'method':34s} {'RMSE':>8s}  frames")
    print("  " + "-" * 52)
    for name, val, fr in sorted(rows, key=lambda z: z[1]):
        print(f"  {name:34s} {val:8.4f}  {fr}")

    res = {name: {"rmse": float(val), "frames": fr} for name, val, fr in rows}
    (Path(out) / "cross_eval.json").write_text(json.dumps(res, indent=2))
    print("\nsaved", Path(out) / "cross_eval.json")


if __name__ == "__main__":
    run()
