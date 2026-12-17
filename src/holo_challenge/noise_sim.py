"""
Physical noise / artifact simulator for off-axis electron holography.
Extends the MicHack3 starter (holo_challenge.synthetic) with the degradations
the judge asked for:

    1. shot noise              (Poisson, already in starter)
    2. sample drift            (specimen random-walk between frames)
    3. fringe vibration        (biprism instability -> carrier phase/freq jitter)
    4. beam damage             (progressive specimen + visibility decay with dose)
    5. stigmator distortion    (astigmatic geometric warp of the image)

Each artifact is toggleable via NoiseConfig; set its magnitude to 0 to disable.
Clean truth phase is identical to the starter, so noisy vs clean is comparable.

CPU only, no training. Returns the hologram stack + a per-frame metadata log
(injected drift, fringe offsets, dose) for *evaluation* -- the reconstruction /
trust method must NOT read this log.
"""

import numpy as np
from dataclasses import dataclass, asdict
from scipy.ndimage import shift as ndshift, map_coordinates

SIZE = 128
CARRIER_CYC = 28          # fringe carrier, cycles across the frame (matches starter)


# ----------------------------------------------------------------------
# base scene: exact starter phase + reference aberration (so clean == starter)
# ----------------------------------------------------------------------
def base_scene(seed=0, size=SIZE):
    rng = np.random.default_rng(seed)
    y, x = np.indices((size, size)) / size
    phase = (0.25 + 0.15 * rng.random()) * np.sin(2 * np.pi * x + rng.uniform(-0.3, 0.3))
    phase += 0.12 * np.sin(2 * np.pi * y) * np.cos(2 * np.pi * x)
    background = 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
    return phase.astype(np.float64), background.astype(np.float64)


@dataclass
class NoiseConfig:
    counts: float = 30.0          # mean electron counts (shot-noise level)
    visibility: float = 0.35      # fringe contrast
    pairs: int = 16               # object/reference frames in the stack
    # --- artifacts (0 disables) ---
    drift_px: float = 0.8         # per-frame random-walk step std (pixels)
    fringe_phase_std: float = 0.30  # per-frame carrier phase jitter (rad)
    fringe_freq_std: float = 0.05   # per-frame carrier frequency jitter (cycles)
    damage_phase_frac: float = 0.15  # specimen phase loss over the full stack
    damage_vis_frac: float = 0.20    # visibility loss over the full stack
    stigmator_strength: float = 0.02  # max astigmatic strain (fraction of frame)
    stigmator_angle_deg: float = 45.0


# ----------------------------------------------------------------------
# stigmator (astigmatic) geometric warp
# ----------------------------------------------------------------------
def _astig_warp(img, strength, angle_deg):
    if strength <= 0:
        return img
    size = img.shape[0]
    y, x = np.indices(img.shape).astype(np.float64)
    cy = cx = (size - 1) / 2.0
    xr, yr = x - cx, y - cy
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    # astigmatic strain: stretch one diagonal, compress the orthogonal one
    u = c * xr + s * yr
    v = -s * xr + c * yr
    u2 = u * (1 + strength)
    v2 = v * (1 - strength)
    xs = c * u2 - s * v2 + cx
    ys = s * u2 + c * v2 + cy
    return map_coordinates(img, [ys, xs], order=1, mode="nearest")


# ----------------------------------------------------------------------
# main simulator
# ----------------------------------------------------------------------
def simulate(seed=0, cfg=NoiseConfig(), size=SIZE, return_log=True):
    rng = np.random.default_rng(seed)
    phase0, background = base_scene(seed, size)
    y, x = np.indices((size, size)) / size

    objects = np.empty((cfg.pairs, size, size), np.float32)
    references = np.empty((cfg.pairs, size, size), np.float32)
    log = {"drift": [], "fringe_phase": [], "fringe_freq": [], "dose_frac": []}

    drift = np.zeros(2)  # cumulative (dy, dx)
    for k in range(cfg.pairs):
        prog = k / max(cfg.pairs - 1, 1)  # 0..1 cumulative-dose progress

        # (2) sample drift: cumulative random walk of the specimen
        if cfg.drift_px > 0:
            drift = drift + rng.normal(0, cfg.drift_px, size=2)
        phase_k = ndshift(phase0, drift, order=1, mode="nearest") if cfg.drift_px > 0 else phase0

        # (4) beam damage: specimen phase + fringe contrast decay with dose
        phase_k = phase_k * (1.0 - cfg.damage_phase_frac * prog)
        vis_k = cfg.visibility * (1.0 - cfg.damage_vis_frac * prog)

        # (3) fringe vibration: per-frame carrier phase + frequency jitter
        dphi_o = rng.normal(0, cfg.fringe_phase_std) if cfg.fringe_phase_std > 0 else 0.0
        dphi_r = rng.normal(0, cfg.fringe_phase_std) if cfg.fringe_phase_std > 0 else 0.0
        dfrq_o = rng.normal(0, cfg.fringe_freq_std) if cfg.fringe_freq_std > 0 else 0.0
        dfrq_r = rng.normal(0, cfg.fringe_freq_std) if cfg.fringe_freq_std > 0 else 0.0
        carrier_o = 2 * np.pi * (CARRIER_CYC + dfrq_o) * x + dphi_o
        carrier_r = 2 * np.pi * (CARRIER_CYC + dfrq_r) * x + dphi_r

        # object carries specimen phase; reference is vacuum (aberration only)
        oi = cfg.counts * (1 + vis_k * np.cos(carrier_o + background + phase_k))
        ri = cfg.counts * (1 + vis_k * np.cos(carrier_r + background))

        # (5) stigmator distortion: astigmatic warp of the recorded image
        if cfg.stigmator_strength > 0:
            oi = _astig_warp(oi, cfg.stigmator_strength, cfg.stigmator_angle_deg)
            ri = _astig_warp(ri, cfg.stigmator_strength, cfg.stigmator_angle_deg)

        # (1) shot noise: independent Poisson sampling
        objects[k] = rng.poisson(np.clip(oi, 0, None)).astype(np.float32)
        references[k] = rng.poisson(np.clip(ri, 0, None)).astype(np.float32)

        log["drift"].append(drift.copy())
        log["fringe_phase"].append((dphi_o, dphi_r))
        log["fringe_freq"].append((dfrq_o, dfrq_r))
        log["dose_frac"].append(prog)

    log = {k: np.array(v) for k, v in log.items()}
    out = (objects, references, phase0)
    return (out + (log,)) if return_log else out


def clean_config(cfg=NoiseConfig()):
    """Same counts/visibility/pairs but every artifact off (shot noise stays)."""
    return NoiseConfig(counts=cfg.counts, visibility=cfg.visibility, pairs=cfg.pairs,
                       drift_px=0, fringe_phase_std=0, fringe_freq_std=0,
                       damage_phase_frac=0, damage_vis_frac=0, stigmator_strength=0)


if __name__ == "__main__":
    o, r, ph, lg = simulate(seed=0)
    print("stack", o.shape, "phase range", round(float(ph.min()), 2), round(float(ph.max()), 2))
    print("final drift (dy,dx) px:", np.round(lg["drift"][-1], 2))
    print("cfg:", asdict(NoiseConfig()))
