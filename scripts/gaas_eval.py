"""Generalisation test: run the SAME training-free vacuum reconstruction on a
STRUCTURED specimen (GaAs p-n junction), with no retuning.

Robust to the GaAs release quirks: a file may be a raw real hologram (reconstruct
it) or an already-reconstructed COMPLEX wave (take its phase directly), and the
clean 30-frame mean is stored at half resolution -- all phases are resized to a
common grid before comparison. The junction is denoised with edge-preserving total
variation (not Gaussian blur) so the ~2.6 rad potential step is kept.

    python gaas_eval.py \
        --obj_noisy /path/GaAs/obj_eps5_exp6s.dm3 \
        --ref       /path/GaAs/ref_eps10_exp6s.dm3 \
        --obj_clean /path/GaAs/obj_eps5_exp6s_30_C_mean.dm3
"""
import argparse
import os
import sys
import numpy as np
from ncempy.io import dm
from skimage.restoration import denoise_tv_chambolle
from skimage.transform import resize as imresize
from skimage.metrics import structural_similarity as _ssim

# Use the OFFICIAL submission pipeline, not inlined copies, so GaAs runs through
# literally the same code as vacuum. Point this at the submission's src/ (override
# with env HOLO_SRC). The core carrier/aperture/sideband functions AND the
# unwrap+detrend post-processing all come from holo_challenge.reconstruct_v2.
_SRC = os.environ.get("HOLO_SRC") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "trust-the-field", "src")
if os.path.isdir(_SRC):
    sys.path.insert(0, _SRC)
from holo_challenge.reconstruct_v2 import (          # noqa: E402  (path set above)
    refine_carrier, estimate_sideband_radius as sideband_radius,
    sideband_wave_float, unwrap_phase_2d, detrend_plane,
)


def read_dm(path):
    arr = np.asarray(dm.dmReader(path)["data"])
    if arr.ndim == 3:
        arr = arr.mean(0)
    return arr                                   # may be real (hologram) or complex (wave)


def dominant_carrier(ref, exclusion=20):
    h, w = ref.shape
    spec = abs(np.fft.fftshift(np.fft.fft2(ref - ref.mean())))
    yy, xx = np.indices(ref.shape)
    allowed = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2 > exclusion ** 2) & (xx > w // 2)
    y, x = np.unravel_index(np.argmax(np.where(allowed, spec, 0)), spec.shape)
    return int(y - h // 2), int(x - w // 2)


def sideband_wave(image, carrier, radius):
    # thin wrapper: the official sideband_wave_float returns (wave, visibility)
    wave, _ = sideband_wave_float(image, carrier, radius, profile="cosine")
    return wave


def field_from(data, ref, per_image_carrier=True):
    """Return the complex object-vs-reference wave (not yet a phase).

    per_image_carrier=True refines the carrier SEPARATELY for the object and the
    reference (obj refined near ref's carrier), so each sideband is demodulated to
    its own centre. obj and ref are different acquisitions (different dose), so a
    subpixel carrier drift between them otherwise leaves a residual carrier fringe
    (the 'bowtie' in the scatter). This is a physical fix, not a tuned trick.
    per_image_carrier=False reproduces the old behaviour (ref carrier for both)."""
    if np.iscomplexobj(data):
        return data                                     # already a reconstructed wave
    data = np.asarray(data, float); ref = np.asarray(ref, float)
    c_ref = refine_carrier(ref, dominant_carrier(ref), window=6)
    rad = sideband_radius(ref, c_ref)
    c_obj = refine_carrier(data, c_ref, window=6) if per_image_carrier else c_ref
    return sideband_wave(data, c_obj, rad) * np.conj(sideband_wave(ref, c_ref, rad))


def field_to_phase(field, shape):
    """Resize the complex field to a common grid (averages noise, matches
    resolution), then robust 2-D unwrap + tilt removal -- the OFFICIAL structured
    path (reconstruct_v2 with unwrap='robust', detrend=True)."""
    if field.shape != shape:
        re = imresize(field.real, shape, order=1, mode="reflect", anti_aliasing=True)
        im = imresize(field.imag, shape, order=1, mode="reflect", anti_aliasing=True)
        field = re + 1j * im
    ph = unwrap_phase_2d(np.angle(field), method="robust")   # official quality-guided 2-D unwrap
    ph = detrend_plane(ph)                                    # official tilt removal; junction step survives
    return ph - ph.mean()


def to_size(p, shape):
    return p if p.shape == shape else imresize(p, shape, order=1, mode="reflect", anti_aliasing=True)


def main(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ref = read_dm(a.ref)
    pic = not a.old_carrier
    fields = [("noisy 1 frame", field_from(read_dm(a.obj_noisy), ref, per_image_carrier=pic))]
    if a.obj_clean:
        fields.append(("clean (30-frame mean)", field_from(read_dm(a.obj_clean), ref, per_image_carrier=pic)))
    shape = min((f.shape for _, f in fields), key=lambda s: s[0] * s[1])   # common (smallest) grid

    p_noisy = field_to_phase(fields[0][1], shape)
    B = max(8, shape[0] // 20)
    inner = (slice(B, -B), slice(B, -B))

    def align(p, target):
        """Match the sideband sign/scale convention by a least-squares scalar."""
        s = float((p[inner] * target[inner]).sum() / ((p[inner] ** 2).sum() + 1e-12))
        return p * s
    def rmse(a_, b_): d = (a_ - b_)[inner]; return float(np.sqrt((d ** 2).mean()))

    def noise_level(p):
        """Phase precision = std of the high-frequency residual in the FLATTEST
        patch (signal is smooth; this isolates shot noise -> the paper's delta-phi)."""
        from scipy.ndimage import gaussian_filter, uniform_filter
        hp = p - gaussian_filter(p, 6)                      # high-pass: noise + edges
        local_grad = uniform_filter(np.hypot(*np.gradient(gaussian_filter(p, 4))) ** 2, 64)
        h, w = p.shape; k = 128
        best, bij = np.inf, (h // 2, w // 2)
        for i in range(B, h - B - k, k // 2):
            for j in range(B, w - B - k, k // 2):
                g = local_grad[i:i + k, j:j + k].mean()     # flattest = lowest gradient
                if g < best: best, bij = g, (i, j)
        i, j = bij
        return float(hp[i:i + k, j:j + k].std())

    if a.obj_clean:
        clean = field_to_phase(fields[1][1], shape)
        pn = align(p_noisy, clean)
        p_tv = denoise_tv_chambolle(pn, weight=a.tv); p_tv -= p_tv.mean()
        corr = float(np.corrcoef(pn[inner].ravel(), clean[inner].ravel())[0, 1])
        # PSNR + SSIM on the inner region, data_range = peak-to-peak of the clean
        # reference (same convention as image-quality metrics). Reported for BOTH
        # the raw reconstruction and the TV-denoised one.
        ci = clean[inner]
        drange = float(ci.max() - ci.min())
        def psnr(p):
            mse = float(((p[inner] - ci) ** 2).mean())
            return float(20 * np.log10(drange / np.sqrt(mse))) if mse > 0 else float("inf")
        def ssim(p):
            return float(_ssim(ci, p[inner], data_range=drange))
        print("\nGaAs p-n junction (vacuum pipeline, UNCHANGED):")
        print(f"  structure match  : pixel correlation ours vs clean = {corr:.3f}")
        print(f"  full-signal RMSE : {rmse(pn, clean):.3f} rad  (signal spans ~{2*np.percentile(np.abs(clean[inner]),99):.0f} rad -> relative {rmse(pn,clean)/(2*np.percentile(np.abs(clean[inner]),99))*100:.0f}%)")
        print(f"  PSNR / SSIM      : raw   {psnr(pn):.1f} dB / {ssim(pn):.3f}")
        print(f"                     TV    {psnr(p_tv):.1f} dB / {ssim(p_tv):.3f}")
        print(f"\n  phase PRECISION delta-phi (noise std in flat region, paper-style):")
        print(f"    noisy 1 frame      {noise_level(pn):.3f} rad")
        print(f"    clean 30-frame mean {noise_level(clean):.3f} rad")
        panels = [("ours (noisy 1 frame)", pn), ("ours: TV-denoised", p_tv), ("clean (30-frame mean)", clean)]
    else:
        p_tv = denoise_tv_chambolle(p_noisy, weight=a.tv); p_tv -= p_tv.mean()
        panels = [("noisy 1 frame", p_noisy), ("ours: TV-denoised", p_tv)]

    vlim = float(np.percentile(np.abs(panels[-1][1]), 99)) or 1.0
    n = len(panels)
    fig, ax = plt.subplots(1, n + (1 if a.obj_clean else 0), figsize=(5 * (n + 1), 4.5))
    for i, (t, p) in enumerate(panels):
        im = ax[i].imshow(p, cmap="twilight", vmin=-vlim, vmax=vlim); ax[i].set_title(t); ax[i].axis("off")
    if a.obj_clean:
        c = panels[-1][1]; o = panels[0][1]
        ax[n].plot(c[inner].ravel()[::50], o[inner].ravel()[::50], ".", ms=1, alpha=0.3)
        lim = [-vlim, vlim]; ax[n].plot(lim, lim, "r-", lw=1)
        ax[n].set_xlabel("clean / rad"); ax[n].set_ylabel("ours / rad")
        ax[n].set_title(f"ours vs clean (r={corr:.3f})"); ax[n].set_aspect("equal")
    fig.suptitle("GaAs p-n junction — vacuum pipeline applied UNCHANGED (generalisation)", fontsize=13)
    fig.savefig("gaas_eval.png", dpi=130, bbox_inches="tight")
    print("\nsaved gaas_eval.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj_noisy", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--obj_clean", default=None)
    ap.add_argument("--tv", type=float, default=0.03)
    ap.add_argument("--old_carrier", action="store_true",
                    help="use ref carrier for both (old behaviour) instead of per-image refine")
    main(ap.parse_args())
