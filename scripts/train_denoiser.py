"""Phase denoiser (optional ML track) — small U-Net, compared against raw
reconstruction at the SAME resolution. Needs PyTorch + GPU; not part of the
CPU-only challenge path.

Regimes:
  --data synthetic : supervised. noise_sim gives clean truth -> learn
                     noisy-single-frame phase -> clean phase. Unlimited, scorable.
  --data vacuum    : Noise2Noise on the real HoloDenoiser data (Zenodo 22226804).
                     Each group (Counting/Linear x dose10/20) holds the same vacuum
                     field of view at exposures 0.1..10. Vacuum phase is flat, so a
                     network trained to map phase(exp_a) -> phase(exp_b) of one group
                     learns the shared clean phase (noise averages out). The high
                     exposure (exp10) is a near-clean reference for evaluation; since
                     the true phase is flat, residual std IS the phase noise.

Run on a GPU machine:
    python scripts/train_denoiser.py --data synthetic --epochs 40
    python scripts/train_denoiser.py --data vacuum --root /path/to/Extracted --epochs 300
"""
import argparse, json, glob, os
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from holo_challenge import noise_sim as ns
from holo_challenge.core import reconstruct
from holo_challenge.public import dominant_carrier
from holo_challenge.reconstruct_v2 import refine_carrier, sideband_wave_float

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIZE, B = 128, 8


# ---------------- small residual U-Net (~2M params) ----------------
def cblock(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.ReLU(True),
                         nn.Conv2d(co, co, 3, padding=1), nn.ReLU(True))


# ---- HoloDenoiser-inspired modules (ported to PyTorch, Luo et al. 2026) ----
class BlurPool(nn.Module):
    """Anti-aliased downsample: fixed binomial blur then stride-2. Reduces the
    aliasing that a plain MaxPool introduces (HoloDenoiser AntialiasDownsample)."""
    def __init__(s, ch):
        super().__init__()
        k = torch.tensor([1., 2., 1.]); k = (k[:, None] * k[None, :]); k = k / k.sum()
        s.register_buffer("k", k[None, None].repeat(ch, 1, 1, 1)); s.ch = ch
    def forward(s, x):
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, s.k, stride=2, groups=s.ch)


class FourierUnit(nn.Module):
    """Global spectral conv: FFT -> 1x1 conv on stacked real/imag -> iFFT. Gives the
    net a frequency-domain view of the hologram (HoloDenoiser FourierUnit/FFC)."""
    def __init__(s, ch):
        super().__init__()
        s.conv = nn.Conv2d(ch * 2, ch * 2, 1)
    def forward(s, x):
        B, C, H, W = x.shape
        f = torch.fft.rfft2(x.float(), norm="ortho")
        y = F.relu(s.conv(torch.cat([f.real, f.imag], 1)))
        r, i = torch.chunk(y, 2, 1)
        return torch.fft.irfft2(torch.complex(r, i), s=(H, W), norm="ortho").to(x.dtype)


class SpectralBlock(nn.Module):
    """FFC-style fusion: local 3x3 conv + global Fourier branch, residual."""
    def __init__(s, ch):
        super().__init__()
        s.local = nn.Conv2d(ch, ch, 3, padding=1); s.glob = FourierUnit(ch)
    def forward(s, x):
        return F.relu(x + s.local(x) + s.glob(x))


class UNet(nn.Module):
    def __init__(s, base=32, blurpool=False, fourier=False, per_image_scale=False):
        super().__init__()
        s.per_image_scale = per_image_scale
        s.e1, s.e2, s.e3 = cblock(1, base), cblock(base, base*2), cblock(base*2, base*4)
        s.bott = cblock(base*4, base*8)
        s.spec = SpectralBlock(base*8) if fourier else None
        s.u3 = nn.ConvTranspose2d(base*8, base*4, 2, 2); s.d3 = cblock(base*8, base*4)
        s.u2 = nn.ConvTranspose2d(base*4, base*2, 2, 2); s.d2 = cblock(base*4, base*2)
        s.u1 = nn.ConvTranspose2d(base*2, base, 2, 2);   s.d1 = cblock(base*2, base)
        s.out = nn.Conv2d(base, 1, 1)
        if blurpool:
            s.p1, s.p2, s.p3 = BlurPool(base), BlurPool(base*2), BlurPool(base*4)
        else:
            s.p1 = s.p2 = s.p3 = nn.MaxPool2d(2)
    def forward(s, x):
        inp = x
        if s.per_image_scale:                       # normalise each sample by its std
            sc = x.flatten(1).std(1).clamp_min(1e-6).view(-1, 1, 1, 1)
            x = x / sc
        e1 = s.e1(x); e2 = s.e2(s.p1(e1)); e3 = s.e3(s.p2(e2)); b = s.bott(s.p3(e3))
        if s.spec is not None:
            b = s.spec(b)
        d3 = s.d3(torch.cat([s.u3(b), e3], 1)); d2 = s.d2(torch.cat([s.u2(d3), e2], 1))
        d1 = s.d1(torch.cat([s.u1(d2), e1], 1))
        res = s.out(d1)
        if s.per_image_scale:
            res = res * sc
        return inp + res   # residual: predict clean = input - noise


# ---------------- data ----------------
def recon_phase(o, r):
    p = reconstruct(o, r).phase; return (p - p.mean()).astype(np.float32)


def synth_batch(rng, n):
    X, Y = [], []
    for _ in range(n):
        seed = int(rng.integers(0, 2**31)); sev = rng.uniform(0, 1)
        cfg = ns.NoiseConfig(counts=float(rng.uniform(20, 60)), visibility=float(rng.uniform(0.28, 0.45)),
                             pairs=1, drift_px=0.0, fringe_phase_std=float(sev*0.2),
                             fringe_freq_std=float(sev*0.03), damage_phase_frac=0.0,
                             damage_vis_frac=0.0, stigmator_strength=0.0)
        o, r, _, _ = ns.simulate(seed, cfg)
        t = ns.base_scene(seed)[0]; t = (t - t.mean()).astype(np.float32)
        X.append(recon_phase(o[0], r[0])); Y.append(t)
    return (torch.tensor(np.stack(X)[:, None], device=DEV),
            torch.tensor(np.stack(Y)[:, None], device=DEV))


def vacuum_groups(root):
    """Return {group: {exposure: phase512}} from the raw Extracted/ tree."""
    from PIL import Image
    groups = {}
    for gdir in sorted(glob.glob(os.path.join(root, "*", "ROI"))):
        g = Path(gdir).parent.name; phases = {}
        for objf in sorted(glob.glob(os.path.join(gdir, "*obj*.tif")) + glob.glob(os.path.join(gdir, "*ob *.tif"))):
            reff = objf.replace("obj", "ref").replace("ob ", "re ")
            if not os.path.exists(reff): continue
            o = np.asarray(Image.open(objf), float); r = np.asarray(Image.open(reff), float)
            c = refine_carrier(r, dominant_carrier(r)[0], 6)
            ow, _ = sideband_wave_float(o, c, 12); rw, _ = sideband_wave_float(r, c, 12)
            ph = np.angle(ow * np.conj(rw)); ph = np.unwrap(np.unwrap(ph, 0), 1)
            # exposure key from filename (e.g. exp1.0, exp10)
            key = Path(objf).name.split("_")[0].split("-")[0].replace("exp", "")
            phases[key] = (ph - ph.mean()).astype(np.float32)
        if len(phases) >= 2: groups[g] = phases
    return groups


# ---------------- train ----------------
def train(args):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    holo = (args.arch == "holo")
    net = UNet(32, blurpool=holo, fourier=holo, per_image_scale=holo).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 2e-4)
    print(f"device={DEV}  params={sum(p.numel() for p in net.parameters())/1e6:.2f}M  "
          f"regime={args.data}  arch={args.arch}")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    groups = None
    if args.data == "vacuum":
        groups = vacuum_groups(args.root)
        print("groups:", {g: sorted(v, key=float) for g, v in groups.items()})

    for ep in range(args.epochs):
        net.train(); L = []
        for step in range(args.steps):
            if args.data == "synthetic":
                x, y = synth_batch(rng, args.batch)
            else:
                xs, ys = [], []
                gkeys = list(groups)
                for _ in range(args.batch):
                    g = groups[gkeys[rng.integers(len(gkeys))]]
                    ek = list(g); a, b = rng.choice(len(ek), 2, replace=False)  # two exposures, same FOV
                    pa, pb = g[ek[a]], g[ek[b]]; H, W = pa.shape
                    i, j = rng.integers(0, H-SIZE), rng.integers(0, W-SIZE)
                    xs.append(pa[i:i+SIZE, j:j+SIZE]); ys.append(pb[i:i+SIZE, j:j+SIZE])
                x = torch.tensor(np.stack(xs)[:, None], device=DEV)
                y = torch.tensor(np.stack(ys)[:, None], device=DEV)
            loss = F.l1_loss(net(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); L.append(loss.item())
            if (step + 1) % args.log_every == 0:
                print(f"  epoch {ep+1}/{args.epochs}  step {step+1}/{args.steps}  "
                      f"L1={np.mean(L):.4f}", flush=True)
        print(f"epoch {ep+1}/{args.epochs}  done  L1={np.mean(L):.4f}", flush=True)

    tag = f"{args.data}" + ("_holo" if holo else "")
    torch.save(net.state_dict(), out / f"denoiser_{tag}.pt")
    print("saved", out / f"denoiser_{tag}.pt")
    (evaluate_synth if args.data == "synthetic" else lambda n, o: evaluate_vacuum(n, o, groups))(net, out)


# ---------------- eval ----------------
@torch.no_grad()
def evaluate_synth(net, out, n=60):
    net.eval(); rng = np.random.default_rng(123)
    f = lambda a, b: float(np.sqrt(np.mean(((a-b)[B:-B, B:-B])**2)))
    raw, den, avg = [], [], []
    for _ in range(n):
        seed = int(rng.integers(0, 2**31))
        o, r, _, _ = ns.simulate(seed, ns.NoiseConfig(counts=28, visibility=0.33, pairs=16,
                                  drift_px=0.0, fringe_phase_std=0.12, fringe_freq_std=0.02))
        t = ns.base_scene(seed)[0]; t = (t - t.mean()).astype(np.float32)
        p1 = recon_phase(o[0], r[0]); p16 = np.mean([recon_phase(o[i], r[i]) for i in range(16)], 0)
        d = net(torch.tensor(p1[None, None], device=DEV)).cpu().numpy()[0, 0]
        raw.append(f(p1, t)); den.append(f(d, t)); avg.append(f(p16, t))
    print(f"\nSYNTHETIC phase RMSE (same 128x128, {n} scenes):")
    print(f"  raw 1-frame        {np.mean(raw):.4f}")
    print(f"  denoiser 1-frame   {np.mean(den):.4f}")
    print(f"  averaging 16       {np.mean(avg):.4f}  [16x frames]")
    (out/"denoiser_eval.json").write_text(json.dumps(
        {"raw_1frame": float(np.mean(raw)), "denoiser_1frame": float(np.mean(den)),
         "averaging_16": float(np.mean(avg)), "scenes": n}, indent=2))


@torch.no_grad()
def evaluate_vacuum(net, out, groups):
    """Vacuum truth is flat -> residual std is the phase noise. Denoise the lowest
    exposure; compare its std (= noise) to raw and to the high-exposure reference."""
    net.eval(); rows = {}
    for g, ph in groups.items():
        ek = sorted(ph, key=float); lo, hi = ek[0], ek[-1]
        raw = ph[lo]
        d = net(torch.tensor(raw[None, None], device=DEV)).cpu().numpy()[0, 0]
        c = lambda a: float(a[B:-B, B:-B].std())
        rows[g] = {"low_exp": lo, "raw_std": c(raw), "denoised_std": c(d),
                   "high_exp_ref_std": c(ph[hi])}
        print(f"  {g:16s} low=exp{lo}: raw std {c(raw):.4f} -> denoised {c(d):.4f}  (high-exp ref {c(ph[hi]):.4f})")
    (out/"denoiser_vacuum_eval.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "vacuum"], default="synthetic")
    ap.add_argument("--arch", choices=["plain", "holo"], default="plain",
                    help="plain=mini U-Net; holo=+blurpool +Fourier branch +per-image scale")
    ap.add_argument("--root", default="data/public/Extracted", help="vacuum Extracted/ dir")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--log_every", type=int, default=10, help="print every N steps")
    ap.add_argument("--out", default="results/denoiser")
    train(ap.parse_args())
