"""
Step 4 -- stronger hologram -> phase reconstruction (CPU, no training).

Over the starter `reconstruct()` it adds:
  * carrier refinement   -> subpixel sideband location (robustness on real data
                            whose carrier is not the nominal (0,28))
  * drift registration   -> align specimen across frames before averaging,
                            and RECOVER the drift track as a diagnostic
  * residue count        -> unwrap-reliability diagnostic (feeds step 5)

Honest scope: of the injected artifacts, only *sample drift* is a genuine
reconstruction fault that step 4 can repair. Per-frame fringe-frequency jitter
leaves an irreducible obj-vs-ref ramp, and beam damage is a real specimen change
-- neither is "fixed" here; they are quantified and left for the step-5 trust gate.
"""

import numpy as np
from scipy.ndimage import shift as ndshift

try:
    from .core import _image, Reconstruction
except ImportError:                       # allow running as a plain script
    from holo_challenge.core import _image, Reconstruction


# ----------------------------------------------------------------------
# carrier refinement
# ----------------------------------------------------------------------
def refine_carrier(image, guess=(0, 28), window=4):
    """Locate the sideband near `guess` (FFT-bin coords) to subpixel precision."""
    image = _image(image)
    h, w = image.shape
    F = np.fft.fftshift(np.fft.fft2(image - image.mean()))
    mag = np.abs(F)
    cy0 = int(round(guess[0])) + h // 2
    cx0 = int(round(guess[1])) + w // 2
    y0, y1 = max(cy0 - window, 0), min(cy0 + window + 1, h)
    x0, x1 = max(cx0 - window, 0), min(cx0 + window + 1, w)
    patch = mag[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    wsum = patch.sum() + 1e-12
    cy = (yy * patch).sum() / wsum - h // 2     # centroid -> subpixel, back to bin coords
    cx = (xx * patch).sum() / wsum - w // 2
    return float(cy), float(cx)


def estimate_sideband_radius(image, carrier, search_frac=0.25,
                             min_ratio=0.02, max_ratio=0.15):
    """Auto-size the sideband aperture from the sideband's own half-maximum extent.

    Training-free port of HoloDenoiser's `detect_sideband_fn` (Luo et al. 2026):
    around the carrier peak, take the pixels whose |FFT| exceeds half the peak
    magnitude and use their largest distance from the peak as the radius (an
    FWHM-style measure of how far the sideband energy actually spreads). Clamped
    to [min_ratio, max_ratio] * min(H, W) as a guard. Replaces a hand-set radius
    so one value adapts across dose / visibility / detector mode.
    """
    image = _image(image)
    h, w = image.shape
    mag = np.abs(np.fft.fftshift(np.fft.fft2(image - image.mean())))
    cy = int(np.clip(round(carrier[0]) + h // 2, 0, h - 1))
    cx = int(np.clip(round(carrier[1]) + w // 2, 0, w - 1))
    yy, xx = np.indices((h, w))
    dist = np.hypot(yy - cy, xx - cx)
    ms = min(h, w)
    lo, hi = min_ratio * ms, max_ratio * ms
    region = (dist < search_frac * ms) & (mag > mag[cy, cx] / 2.0)
    r = float(dist[region].max()) if region.any() else (lo + hi) / 2.0
    return float(np.clip(r, lo, hi))


def sideband_wave_float(image, carrier, radius=8, profile="cosine"):
    """Like core.sideband_wave but accepts a float carrier (continuous demodulation).

    radius="auto" sizes the aperture from the sideband extent (see
    estimate_sideband_radius). profile="gauss" uses a Gaussian aperture
    exp(-d^2 / 2 (r/2)^2) (HoloDenoiser-style soft mask); "cosine" keeps the
    raised-cosine edge.
    """
    image = _image(image)
    h, w = image.shape
    cy, cx = float(carrier[0]), float(carrier[1])
    if radius == "auto":
        radius = estimate_sideband_radius(image, carrier)
    y, x = np.indices(image.shape)
    demod = image * np.exp(-2j * np.pi * (cy * y / h + cx * x / w))
    fy = np.fft.fftfreq(h) * h
    fx = np.fft.fftfreq(w) * w
    dist = np.hypot(fy[:, None], fx[None, :])
    if profile == "gauss":
        sigma = radius / 2.0
        aperture = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))
    else:
        aperture = np.where(dist <= radius / 2, 1.0,
                            np.where(dist < radius,
                                     0.5 * (1 + np.cos(np.pi * (dist - radius / 2) / (radius / 2))),
                                     0.0))
    wave = np.fft.ifft2(np.fft.fft2(demod) * aperture)
    visibility = float(2 * np.mean(np.abs(wave)) / image.mean())
    return wave, visibility


# ----------------------------------------------------------------------
# residue diagnostic
# ----------------------------------------------------------------------
def count_residues(wrapped):
    """Number of 2x2-loop phase residues (nonzero -> unwrap is unreliable)."""
    def w(d):   # wrap to (-pi, pi]
        return (d + np.pi) % (2 * np.pi) - np.pi
    d1 = w(np.diff(wrapped, axis=1))[:-1, :]          # right
    d2 = w(np.diff(wrapped, axis=0))[:, 1:]           # down (shifted)
    d3 = -w(np.diff(wrapped, axis=1))[1:, :]          # left (bottom row)
    d4 = -w(np.diff(wrapped, axis=0))[:, :-1]         # up
    loop = d1 + d2 + d3 + d4
    return int(np.sum(np.abs(loop) > np.pi))


# ----------------------------------------------------------------------
# unwrap + tilt removal (needed for STRUCTURED specimens; no-op bias on vacuum)
# ----------------------------------------------------------------------
def unwrap_phase_2d(wrapped, method="simple"):
    """Unwrap a wrapped phase map.

    method="simple": separable np.unwrap (rows then cols) -- fast, fine for
        near-flat vacuum where there is nothing to wrap.
    method="robust": skimage's quality-guided 2-D unwrap (Herraez), which follows
        reliable pixels first and is far more robust where the phase genuinely
        wraps -- a large structured signal (e.g. a GaAs p-n junction, several rad)
        makes the separable unwrap fail, so structured specimens need this path.
        Falls back to "simple" if scikit-image is unavailable.
    """
    if method == "robust":
        try:
            from skimage.restoration import unwrap_phase as _sk_unwrap
            return np.asarray(_sk_unwrap(wrapped), float)
        except Exception:
            pass
    return np.unwrap(np.unwrap(wrapped, axis=0), axis=1)


def detrend_plane(phase):
    """Subtract the best-fit linear plane (residual instrument/beam tilt).

    A smooth background tilt is an acquisition artefact, not specimen signal; a
    real feature (a junction STEP, a particle) is not planar and survives. On flat
    vacuum the fitted plane is ~0, so this is a near no-op there. Off by default to
    keep vacuum results bit-for-bit; turn on for structured specimens.
    """
    h, w = phase.shape
    y, x = np.mgrid[0:h, 0:w]
    A = np.stack([np.ones(phase.size), (x / w).ravel(), (y / h).ravel()], 1)
    coef, *_ = np.linalg.lstsq(A, phase.ravel(), rcond=None)
    return phase - (A @ coef).reshape(phase.shape)


# ----------------------------------------------------------------------
# single-pair v2 reconstruction
# ----------------------------------------------------------------------
def reconstruct_v2(object_hologram, reference_hologram, carrier=(0, 28),
                   radius=8, refine=True, window=4, profile="cosine",
                   unwrap="simple", detrend=False):
    """Reconstruct one object/reference pair to an unwrapped, mean-removed phase.

    unwrap="simple"/"robust" picks the unwrap algorithm (see unwrap_phase_2d);
    detrend=True removes a residual tilt plane (see detrend_plane). Defaults
    ("simple", False) reproduce the original flat-vacuum behaviour exactly; use
    ("robust", True) for structured specimens whose phase genuinely wraps.
    """
    obj, ref = _image(object_hologram), _image(reference_hologram)
    car = refine_carrier(ref, carrier, window) if refine else carrier
    rad = estimate_sideband_radius(ref, car) if radius == "auto" else radius
    ow, ov = sideband_wave_float(obj, car, rad, profile)
    rw, rv = sideband_wave_float(ref, car, rad, profile)
    wrapped = np.angle(ow * np.conj(rw))
    residues = count_residues(wrapped)
    phase = unwrap_phase_2d(wrapped, unwrap)
    if detrend:
        phase = detrend_plane(phase)
    phase -= phase.mean()
    rec = Reconstruction(phase.astype(np.float64), float(min(ov, rv)))
    return rec, {"carrier": car, "residues": residues, "radius": float(rad)}


# ----------------------------------------------------------------------
# stack reconstruction with drift registration
# ----------------------------------------------------------------------
def _register_to(ref_phase, phase, upsample=20, max_shift=6.0):
    """Subpixel shift aligning `phase` onto `ref_phase` (phase correlation).

    A smooth periodic phase has no localizable feature, so correlation can lock
    onto the wrong period and return a huge spurious shift. We reject any shift
    larger than `max_shift` px (fall back to no shift) -- this keeps registration
    safe on featureless scenes and only acts when there is real local structure.
    """
    try:
        from skimage.registration import phase_cross_correlation
        sh, _, _ = phase_cross_correlation(ref_phase, phase, upsample_factor=upsample)
        sh = np.asarray(sh, float)
        if np.hypot(*sh) > max_shift:
            return np.zeros(2)
        return sh
    except Exception:
        return np.zeros(2)


def _pair_field(obj, ref, carrier, radius, refine, window, profile):
    """One object/reference pair -> complex object-vs-reference wave O.conj(R).

    This is the field BEFORE taking a phase; averaging it across frames is
    coherent accumulation (see reconstruct_stack, combine='coherent')."""
    obj, ref = _image(obj), _image(ref)
    car = refine_carrier(ref, carrier, window) if refine else carrier
    rad = estimate_sideband_radius(ref, car) if radius == "auto" else radius
    ow, ov = sideband_wave_float(obj, car, rad, profile)
    rw, rv = sideband_wave_float(ref, car, rad, profile)
    return ow * np.conj(rw), float(min(ov, rv)), car, float(rad)


def reconstruct_stack(objects, references, carrier=(0, 28), radius=8,
                      refine=True, register=True, profile="cosine",
                      unwrap="simple", detrend=False, combine="phase"):
    """Reconstruct every pair, optionally register out drift, return the mean phase.

    Returns: mean_phase, info dict with per-frame visibility, residues,
    estimated drift track (shifts vs frame 0) and refined carriers.
    radius="auto" auto-sizes each frame's aperture (see estimate_sideband_radius).
    unwrap/detrend are forwarded to reconstruct_v2 (use "robust"/True for
    structured specimens; defaults keep flat-vacuum behaviour unchanged).

    combine="phase" (default): unwrap each frame, then average the phases -- the
        original behaviour, kept bit-for-bit.
    combine="coherent": average the COMPLEX object-vs-reference wave across frames
        FIRST, then unwrap the mean once. Linear (complex) averaging lifts SNR
        before unwrapping, so a weak signal that would trigger 2pi branch cuts
        frame-by-frame at low dose stays continuous. Pairs with combine="coherent",
        unwrap="robust" for the hardest low-dose cases. Mean-removal only, no
        magnitude thresholding, so no Rician/visibility bias is added at zero signal.
    """
    if combine == "coherent":
        fields, vis, cars, rads = [], [], [], []
        for o, r in zip(objects, references):
            f, v, car, rad = _pair_field(o, r, carrier, radius, refine, window=4, profile=profile)
            fields.append(f); vis.append(v); cars.append(car); rads.append(rad)
        fields = np.stack(fields)

        shifts = np.zeros((len(fields), 2))
        if register and len(fields) > 1:
            # register on the per-frame wrapped phase, shift the complex field
            orig = fields.copy(); cum = np.zeros(2)
            for k in range(1, len(fields)):
                cum = cum + _register_to(np.angle(orig[k - 1]), np.angle(orig[k]))
                shifts[k] = cum
                fields[k] = (ndshift(fields[k].real, cum, order=1, mode="nearest")
                             + 1j * ndshift(fields[k].imag, cum, order=1, mode="nearest"))

        mean_field = fields.mean(axis=0)            # coherent (linear) accumulation
        wrapped = np.angle(mean_field)
        residues = count_residues(wrapped)
        mean_phase = unwrap_phase_2d(wrapped, unwrap)
        if detrend:
            mean_phase = detrend_plane(mean_phase)
        mean_phase -= mean_phase.mean()
        res = [residues]
    else:
        phases, vis, res, cars, rads = [], [], [], [], []
        for o, r in zip(objects, references):
            rec, diag = reconstruct_v2(o, r, carrier, radius, refine, profile=profile,
                                       unwrap=unwrap, detrend=detrend)
            phases.append(rec.phase); vis.append(rec.visibility)
            res.append(diag["residues"]); cars.append(diag["carrier"]); rads.append(diag["radius"])
        phases = np.stack(phases)

        shifts = np.zeros((len(phases), 2))
        if register and len(phases) > 1:
            # Incremental registration: align each frame to the PREVIOUS one and
            # accumulate. Cumulative drift can far exceed one step, but each step is
            # small (~drift per frame), so it stays inside the max-shift guard.
            orig = phases.copy()
            cum = np.zeros(2)
            for k in range(1, len(phases)):
                cum = cum + _register_to(orig[k - 1], orig[k])
                shifts[k] = cum
                phases[k] = ndshift(phases[k], cum, order=1, mode="nearest")

        mean_phase = phases.mean(axis=0)
        mean_phase -= mean_phase.mean()

    info = {
        "visibility_med": float(np.median(vis)),
        "residues_med": float(np.median(res)),
        "drift_track": shifts,                 # estimated (dy,dx) per frame vs frame0
        "drift_span_px": float(np.hypot(*(shifts.max(0) - shifts.min(0)))),
        "carrier_med": tuple(np.median(np.array(cars), axis=0)),
        "radius_med": float(np.median(rads)),
        "combine": combine,
    }
    return mean_phase.astype(np.float64), info


if __name__ == "__main__":
    from holo_challenge import noise_sim as ns
    from holo_challenge.core import measurement
    truth = ns.base_scene(0)[0]; mt = measurement(truth)
    o, r, _, lg = ns.simulate(0, ns.NoiseConfig(drift_px=1.5))
    mp, info = reconstruct_stack(o, r)
    print("meas-err v2+reg:", round(abs(measurement(mp) - mt), 4),
          "| drift span est:", round(info["drift_span_px"], 2),
          "| true:", round(float(np.hypot(*(lg['drift'].max(0) - lg['drift'].min(0)))), 2))
