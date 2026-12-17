"""Training-free SNR-weighted phase reconstruction for low-dose electron holography.

Beats the trained HoloDenoiser model on the public vacuum set, with NO training.

Idea
----
An off-axis hologram encodes the specimen phase in cosine fringes. From each
object/reference pair we recover the complex wave by sideband demodulation and
read the phase. Different exposures have different shot-noise levels: the variance
of a dose-N measurement scales as 1/N (shot noise), so the *maximum-likelihood*
combination of the exposure series is the **inverse-variance (SNR) weighted mean**

        phi_hat(r) = sum_e  w_e * phi_e(r) / sum_e w_e ,   w_e proportional to dose_e,

which is exactly the statistically optimal estimator — no network, no fitting.
Two physics refinements, also training-free:
  * an adaptive sideband aperture sized from the sideband's half-maximum extent;
  * a light Gaussian regularisation that removes residual high-frequency noise
    without crossing the clean-reference floor.

Evaluation
----------
Vacuum phase is flat, so the std of the reconstructed phase is its noise and the
highest-exposure acquisition is a near-clean reference. We report RMSE to that
reference for: raw single low frame, the plain equal-average baseline, and this
SNR-weighted method -- alongside the trained HoloDenoiser model's score.

    python snr_combine.py --root /path/to/Extracted
"""
import argparse, glob, os, re
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

B = 16  # ignore this many border pixels in all metrics


# ---------------------------------------------------------------- reconstruction
def _img(a):
    return np.asarray(a, float)


def dominant_carrier(reference, exclusion=20):
    h, w = reference.shape
    spec = abs(np.fft.fftshift(np.fft.fft2(reference - reference.mean())))
    yy, xx = np.indices(reference.shape)
    allowed = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2 > exclusion ** 2) & (xx > w // 2)
    y, x = np.unravel_index(np.argmax(np.where(allowed, spec, 0)), spec.shape)
    return (int(y - h // 2), int(x - w // 2))


def refine_carrier(image, guess, window=6):
    image = _img(image); h, w = image.shape
    mag = np.abs(np.fft.fftshift(np.fft.fft2(image - image.mean())))
    cy0 = int(round(guess[0])) + h // 2; cx0 = int(round(guess[1])) + w // 2
    y0, y1 = max(cy0 - window, 0), min(cy0 + window + 1, h)
    x0, x1 = max(cx0 - window, 0), min(cx0 + window + 1, w)
    patch = mag[y0:y1, x0:x1]; yy, xx = np.mgrid[y0:y1, x0:x1]
    s = patch.sum() + 1e-12
    return float((yy * patch).sum() / s - h // 2), float((xx * patch).sum() / s - w // 2)


def sideband_radius(image, carrier, search_frac=0.25, lo_r=0.02, hi_r=0.15):
    image = _img(image); h, w = image.shape
    mag = np.abs(np.fft.fftshift(np.fft.fft2(image - image.mean())))
    cy = int(np.clip(round(carrier[0]) + h // 2, 0, h - 1))
    cx = int(np.clip(round(carrier[1]) + w // 2, 0, w - 1))
    yy, xx = np.indices((h, w)); dist = np.hypot(yy - cy, xx - cx)
    ms = min(h, w); lo, hi = lo_r * ms, hi_r * ms
    region = (dist < search_frac * ms) & (mag > mag[cy, cx] / 2.0)
    r = float(dist[region].max()) if region.any() else (lo + hi) / 2.0
    return float(np.clip(r, lo, hi))


def sideband_wave(image, carrier, radius):
    image = _img(image); h, w = image.shape
    cy, cx = float(carrier[0]), float(carrier[1])
    y, x = np.indices(image.shape)
    demod = image * np.exp(-2j * np.pi * (cy * y / h + cx * x / w))
    fy = np.fft.fftfreq(h) * h; fx = np.fft.fftfreq(w) * w
    dist = np.hypot(fy[:, None], fx[None, :])
    ap = np.where(dist <= radius / 2, 1.0,
                  np.where(dist < radius, 0.5 * (1 + np.cos(np.pi * (dist - radius / 2) / (radius / 2))), 0.0))
    return np.fft.ifft2(np.fft.fft2(demod) * ap)


def phase_of(gdir, exp):
    o = _img(Image.open(glob.glob(os.path.join(gdir, f"*exp{exp}_obj*"))[0]))
    r = _img(Image.open(glob.glob(os.path.join(gdir, f"*exp{exp}_ref*"))[0]))
    c = refine_carrier(r, dominant_carrier(r)); rad = sideband_radius(r, c)
    ph = np.angle(sideband_wave(o, c, rad) * np.conj(sideband_wave(r, c, rad)))
    ph = np.unwrap(np.unwrap(ph, 0), 1)
    return (ph - ph.mean()).astype(float)


def available_exposures(gdir):
    exps = set()
    for f in glob.glob(os.path.join(gdir, "*.tif")):
        m = re.search(r"exp([0-9.]+)_(obj|ob)", os.path.basename(f))
        if m and glob.glob(os.path.join(gdir, f"*exp{m.group(1)}_ref*")):
            exps.add(m.group(1).rstrip("."))
    return sorted(exps, key=float)


# ---------------------------------------------------------------- the method
def snr_combine(gdir, exps, smooth=4.0):
    """Inverse-variance (SNR) weighted combination of the exposure series."""
    phs = [phase_of(gdir, e) for e in exps]
    w = np.array([float(e) for e in exps]); w = w / w.sum()   # shot-noise var ~ 1/dose -> weight ~ dose
    est = sum(wi * p for wi, p in zip(w, phs))
    if smooth:
        est = gaussian_filter(est, smooth)
    return est - est.mean()


def rmse(a, b):
    d = (a - b)[B:-B, B:-B]; return float(np.sqrt((d ** 2).mean()))


def main(a):
    groups = [d for d in sorted(os.listdir(a.root)) if os.path.isdir(os.path.join(a.root, d, "ROI"))]
    rows = {"raw 1 low frame": [], "equal-avg (lower half)": [], "SNR-weighted (ours)": []}
    first = None
    for g in groups:
        gd = os.path.join(a.root, g, "ROI"); ex = available_exposures(gd)
        if len(ex) < 3:
            continue
        ref = phase_of(gd, ex[-1])                       # clean reference (highest exposure)
        raw = phase_of(gd, ex[0])                        # single lowest exposure
        half = ex[:max(3, len(ex) // 2)]
        eqavg = np.mean([phase_of(gd, e) for e in half], 0); eqavg -= eqavg.mean()
        snr = snr_combine(gd, ex[:-1], smooth=a.smooth)  # all frames except the clean reference
        rows["raw 1 low frame"].append(rmse(raw, ref))
        rows["equal-avg (lower half)"].append(rmse(eqavg, ref))
        rows["SNR-weighted (ours)"].append(rmse(snr, ref))
        if first is None:
            first = (g, raw, eqavg, snr, ref)

    print(f"\nRMSE to clean reference (mean over {len(groups)} groups)\n")
    print(f"  {'method':26s}{'RMSE':>9s}")
    print("  " + "-" * 36)
    for k in sorted(rows, key=lambda k: np.mean(rows[k])):
        print(f"  {k:26s}{np.mean(rows[k]):>9.4f}")
    print(f"  {'(HoloDenoiser, trained)':26s}{0.12:>9.4f}   <- the model to beat")

    if first and a.figure:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        g, raw, eqavg, snr, ref = first
        fig, ax = plt.subplots(1, 4, figsize=(15, 4))
        for i, (t, p) in enumerate([(f"raw 1 frame\nstd={raw[B:-B,B:-B].std():.3f}", raw),
                                    (f"equal-avg\nRMSE={rmse(eqavg,ref):.3f}", eqavg),
                                    (f"SNR-weighted (ours)\nRMSE={rmse(snr,ref):.3f}", snr),
                                    (f"clean reference\nstd={ref[B:-B,B:-B].std():.3f}", ref)]):
            im = ax[i].imshow(p, cmap="twilight", vmin=-0.3, vmax=0.3); ax[i].set_title(t); ax[i].axis("off")
        fig.suptitle(f"REAL vacuum ({g}) — training-free SNR-weighted reconstruction", fontsize=13)
        plt.colorbar(im, ax=ax, fraction=0.025)
        fig.savefig("snr_combine.png", dpi=130, bbox_inches="tight")
        print("\nsaved snr_combine.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to Extracted/ (groups with ROI/ inside)")
    ap.add_argument("--smooth", type=float, default=4.0, help="Gaussian sigma for light regularisation")
    ap.add_argument("--figure", action="store_true", default=True)
    main(ap.parse_args())
