"""Evaluate a trained HoloDenoiser model with OUR phase pipeline, so it sits in
the same honest comparison as training-free averaging and the mini U-Net.

HoloDenoiser denoises HOLOGRAMS. We denoise the object + reference holograms with
it, reconstruct phase with our pipeline, and score the phase against the clean
(high-exposure) reference. Metrics are computed in the PHASE domain (radians),
where they are meaningful on vacuum -- unlike HoloDenoiser's built-in intensity-
domain PSNR, which is degenerate here (flat field + cross-dose scale mismatch).

Run in the HoloDenoiser (TensorFlow) env, pointing PYTHONPATH at our repo's src:
    PYTHONPATH=/ABS/michack3-trustworthy-holography/src \
    python scripts/eval_holodenoiser.py \
        --root /ABS/michack3.../data/Extracted \
        --model /ABS/HoloDenoiser/results_holo/HoloDenoiser/best_model.keras
"""
import argparse, glob, os, re
import numpy as np
from PIL import Image
import tensorflow as tf
from skimage.metrics import structural_similarity as ssim

from holo_challenge.public import dominant_carrier
from holo_challenge.reconstruct_v2 import refine_carrier, sideband_wave_float, estimate_sideband_radius

B = 16


def obj_ref_by_exposure(gdir):
    objs, refs = {}, {}
    for f in glob.glob(os.path.join(gdir, "*.tif")):
        b = os.path.basename(f)
        mo = re.search(r"exp([0-9.]+)[_-](obj|ob)", b)
        mr = re.search(r"exp([0-9.]+)[_-](ref|re)", b)
        if mo: objs[mo.group(1).rstrip(".")] = f
        elif mr: refs[mr.group(1).rstrip(".")] = f
    exps = sorted(set(objs) & set(refs), key=float)
    return exps, objs, refs


def denoise(model, img):
    x = img.astype(np.float32)[None, ..., None]
    return model.predict(x, verbose=0)[0, ..., 0]


def phase(o, r, radius="auto"):
    c = refine_carrier(r, dominant_carrier(r)[0], 6)
    rad = estimate_sideband_radius(r, c) if radius == "auto" else radius
    ow, _ = sideband_wave_float(o, c, rad); rw, _ = sideband_wave_float(r, c, rad)
    ph = np.angle(ow * np.conj(rw)); ph = np.unwrap(np.unwrap(ph, 0), 1)
    return (ph - ph.mean()).astype(np.float64)


def load(p):
    return np.asarray(Image.open(p), float)


def metrics(ph, ref):
    c = ph[B:-B, B:-B]; cr = ref[B:-B, B:-B]
    rmse = float(np.sqrt(((c - cr) ** 2).mean()))
    dr = float(cr.max() - cr.min()) or 1.0
    psnr = float(20 * np.log10(dr / rmse)) if rmse > 0 else float("inf")
    ss = float(ssim(cr, c, data_range=dr))
    return rmse, psnr, ss, float(c.std())


def main(a):
    model = tf.keras.models.load_model(a.model, compile=False)
    groups = [d for d in sorted(os.listdir(a.root)) if os.path.isdir(os.path.join(a.root, d, "ROI"))]
    rows = {}
    for g in groups:
        exps, objs, refs = obj_ref_by_exposure(os.path.join(a.root, g, "ROI"))
        if len(exps) < 3:
            print(f"skip {g}"); continue
        lo, hi = exps[0], exps[-1]
        ref_ph = phase(load(objs[hi]), load(refs[hi]))                      # clean (high exposure)
        raw_ph = phase(load(objs[lo]), load(refs[lo]))                      # raw low exposure
        den_ph = phase(denoise(model, load(objs[lo])),
                       denoise(model, load(refs[lo])))                      # HoloDenoiser then our recon
        rows[g] = {"raw": metrics(raw_ph, ref_ph), "holo": metrics(den_ph, ref_ph)}
        print(f"{g:16s} raw  RMSE={rows[g]['raw'][0]:.4f} PSNR={rows[g]['raw'][1]:5.1f} "
              f"SSIM={rows[g]['raw'][2]:.3f} std={rows[g]['raw'][3]:.4f}")
        print(f"{'':16s} holo RMSE={rows[g]['holo'][0]:.4f} PSNR={rows[g]['holo'][1]:5.1f} "
              f"SSIM={rows[g]['holo'][2]:.3f} std={rows[g]['holo'][3]:.4f}")

    agg = lambda who, i: float(np.mean([rows[g][who][i] for g in rows]))
    print("\n== AVERAGE over groups (phase domain, vs clean) ==")
    print(f"  {'method':12s}{'RMSE':>9s}{'PSNR':>8s}{'SSIM':>8s}{'std':>9s}")
    for who, lbl in [("raw", "raw low"), ("holo", "HoloDenoiser")]:
        print(f"  {lbl:12s}{agg(who,0):>9.4f}{agg(who,1):>8.1f}{agg(who,2):>8.3f}{agg(who,3):>9.4f}")
    print("\n(compare against training-free averaging: real_denoise.py --aperture auto)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Extracted/ dir")
    ap.add_argument("--model", required=True, help="best_model.keras")
    main(ap.parse_args())
