"""Training-free denoising on the REAL vacuum data vs the clean (high-dose)
reference — no neural network, no training.

Vacuum phase is flat, so the high-exposure acquisition is a near-clean reference
and residual std is the phase noise. Per group we compare, at the SAME spatial
resolution: raw single low-dose frame, OUR training-free averaging of several low
exposures, and a Gaussian blur (the resolution-trading "cheat"), against the clean
reference. With --all it runs every group, reports the average, and plots the
pixel-wise error distribution.

Run from repo root:
    python scripts/real_denoise.py --root data/Extracted --all
    python scripts/real_denoise.py --root data/Extracted --group Counting-dose10
"""
import argparse, json, glob, os, re
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from PIL import Image
from holo_challenge.public import dominant_carrier
from holo_challenge.reconstruct_v2 import refine_carrier, sideband_wave_float, estimate_sideband_radius

B = 16


def available_exposures(gdir):
    """Exposures that have BOTH an object and a reference TIFF, sorted by dose."""
    exps = {}
    for f in glob.glob(os.path.join(gdir, "*.tif")):
        m = re.search(r"exp([0-9.]+)[_-](obj|ob|ref|re)\b", os.path.basename(f))
        if not m:
            m = re.search(r"exp([0-9.]+)[_-](obj|ob|ref|re)", os.path.basename(f))
        if not m:
            continue
        e, role = m.group(1).rstrip("."), m.group(2)
        exps.setdefault(e, set()).add("obj" if role in ("obj", "ob") else "ref")
    both = sorted([e for e, rs in exps.items() if {"obj", "ref"} <= rs], key=float)
    return both


def phase_of(gdir, exp, radius=12, profile="cosine", report_radius=False):
    objs = (glob.glob(os.path.join(gdir, f"*exp{exp}_obj*.tif")) + glob.glob(os.path.join(gdir, f"*exp{exp}-ob*.tif")))
    refs = (glob.glob(os.path.join(gdir, f"*exp{exp}_ref*.tif")) + glob.glob(os.path.join(gdir, f"*exp{exp}-re*.tif")))
    o = np.asarray(Image.open(objs[0]), float); r = np.asarray(Image.open(refs[0]), float)
    c = refine_carrier(r, dominant_carrier(r)[0], 6)
    rad = estimate_sideband_radius(r, c) if radius == "auto" else radius
    ow, _ = sideband_wave_float(o, c, rad, profile); rw, _ = sideband_wave_float(r, c, rad, profile)
    ph = np.angle(ow * np.conj(rw)); ph = np.unwrap(np.unwrap(ph, 0), 1)
    ph = (ph - ph.mean()).astype(float)
    return (ph, float(rad)) if report_radius else ph


def run_group(gdir, radius=12, profile="cosine"):
    exps = available_exposures(gdir)
    if len(exps) < 3:
        return None
    low, high = exps[0], exps[-1]
    avg_exps = exps[:max(3, len(exps) // 2)]            # average the lower half
    raw, rad_used = phase_of(gdir, low, radius, profile, report_radius=True)
    ref = phase_of(gdir, high, radius, profile)
    avg = np.mean([phase_of(gdir, e, radius, profile) for e in avg_exps], 0)
    blur = gaussian_filter(raw, 2.0)
    std = lambda x: float(x[B:-B, B:-B].std())
    rms = lambda x: float(np.sqrt(((x - ref)[B:-B, B:-B] ** 2).mean()))
    return dict(low=low, high=high, avg_exps=avg_exps, radius=rad_used,
                raw=raw, avg=avg, blur=blur, ref=ref,
                m={"raw_std": std(raw), "avg_std": std(avg), "blur_std": std(blur), "ref_std": std(ref),
                   "raw_rmse": rms(raw), "avg_rmse": rms(avg), "blur_rmse": rms(blur),
                   "n_avg": len(avg_exps), "radius": rad_used})


SETTINGS = {"old": (12, "cosine"), "auto": ("auto", "cosine")}


def run_all(groups, root, radius, profile):
    """Run every group for one aperture setting; return (results, first, raw_errs, avg_errs)."""
    results, raw_errs, avg_errs, first = {}, [], [], None
    for g in groups:
        R = run_group(os.path.join(root, g, "ROI"), radius, profile)
        if R is None:
            print(f"skip {g} (too few complete exposures)"); continue
        results[g] = R["m"]; first = first or (g, R)
        raw_errs.append((R["raw"] - R["ref"])[B:-B, B:-B].ravel())
        avg_errs.append((R["avg"] - R["ref"])[B:-B, B:-B].ravel())
    return results, first, raw_errs, avg_errs


def main(a):
    groups = ([d for d in sorted(os.listdir(a.root)) if os.path.isdir(os.path.join(a.root, d, "ROI"))]
              if a.all else [a.group])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.aperture == "both":
        rows = []
        for name in ("old", "auto"):
            rad, prof = SETTINGS[name]
            res, _, _, _ = run_all(groups, a.root, rad, prof)
            std = float(np.mean([res[g]["avg_std"] for g in res]))
            rmse = float(np.mean([res[g]["avg_rmse"] for g in res]))
            radm = float(np.median([res[g]["radius"] for g in res])) if res else float("nan")
            rows.append((name, radm, std, rmse))
        refm = float(np.mean([res[g]["ref_std"] for g in res]))
        print(f"\nREAL data A/B — training-free averaging, aperture OLD vs AUTO ({len(groups)} groups)\n")
        print(f"  {'aperture':10s}{'radius':>9s}{'our_std':>10s}{'RMSE→clean':>13s}")
        print("  " + "-" * 42)
        for name, radm, std, rmse in rows:
            lbl = "fixed 12" if name == "old" else f"auto {radm:.1f}"
            print(f"  {name:10s}{lbl.split()[-1]:>9s}{std:>10.4f}{rmse:>13.4f}")
        print(f"  (clean reference std = {refm:.4f})")
        (out / "real_denoise_ab.json").write_text(json.dumps(
            {name: {"radius": radm, "our_std": std, "rmse_to_clean": rmse}
             for name, radm, std, rmse in rows}, indent=2))
        print("\nsaved", out / "real_denoise_ab.json")
        return

    radius, profile = SETTINGS.get(a.aperture, (12, "cosine"))
    results, raw_errs, avg_errs = {}, [], []
    first = None
    for g in groups:
        R = run_group(os.path.join(a.root, g, "ROI"), radius, profile)
        if R is None:
            print(f"skip {g} (too few complete exposures)"); continue
        results[g] = R["m"]; first = first or (g, R)
        raw_errs.append((R["raw"] - R["ref"])[B:-B, B:-B].ravel())
        avg_errs.append((R["avg"] - R["ref"])[B:-B, B:-B].ravel())

    # averages across groups
    keys = ["raw_std", "avg_std", "blur_std", "ref_std", "raw_rmse", "avg_rmse", "blur_rmse"]
    avg_over = {k: float(np.mean([results[g][k] for g in results])) for k in keys}
    print(f"\n{'group':18s}{'raw_std':>9s}{'our_std':>9s}{'blur_std':>9s}{'ref_std':>9s}{'our_RMSE→clean':>16s}")
    for g, m in results.items():
        print(f"  {g:16s}{m['raw_std']:>9.4f}{m['avg_std']:>9.4f}{m['blur_std']:>9.4f}{m['ref_std']:>9.4f}{m['avg_rmse']:>16.4f}")
    print(f"  {'AVERAGE':16s}{avg_over['raw_std']:>9.4f}{avg_over['avg_std']:>9.4f}{avg_over['blur_std']:>9.4f}{avg_over['ref_std']:>9.4f}{avg_over['avg_rmse']:>16.4f}")
    (out / "real_denoise.json").write_text(json.dumps({"per_group": results, "average": avg_over}, indent=2))

    # figure 1: 4-panel on the first group
    g0, R = first; v = 0.3; err = R["avg"] - R["ref"]
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    panels = [(R["raw"], f"REAL noisy (exp{R['low']})\nstd={R['m']['raw_std']:.3f}", "RdBu_r"),
              (R["avg"], f"OUR method (training-free)\nstd={R['m']['avg_std']:.3f}", "RdBu_r"),
              (R["ref"], f"clean reference (exp{R['high']})\nstd={R['m']['ref_std']:.3f}", "RdBu_r"),
              (err, f"error map (ours − clean)\nRMSE={R['m']['avg_rmse']:.3f}", "PuOr")]
    for axi, (img, t, cm) in zip(ax, panels):
        im = axi.imshow(img, origin="lower", cmap=cm, vmin=-v, vmax=v); axi.set_title(t); axi.axis("off")
    fig.colorbar(im, ax=ax[3], fraction=0.046, pad=0.04)
    fig.suptitle(f"REAL vacuum ({g0}) — training-free noise removal vs clean reference", fontsize=13, y=1.04)
    fig.tight_layout(); fig.savefig(out / "real_denoise_cmp.png", dpi=135, bbox_inches="tight")

    # figure 2: aggregate — per-group bars + pixel error distribution over ALL groups
    raw_all = np.concatenate(raw_errs); avg_all = np.concatenate(avg_errs)
    fig2, (axb, axh) = plt.subplots(1, 2, figsize=(15, 5))
    gl = list(results); x = np.arange(len(gl))
    axb.bar(x-0.2, [results[g]["raw_std"] for g in gl], 0.4, label="raw (noisy)", color="C3")
    axb.bar(x+0.2, [results[g]["avg_std"] for g in gl], 0.4, label="our method", color="C2")
    axb.axhline(avg_over["ref_std"], ls=":", c="C0", label="clean ref (avg)")
    axb.set_xticks(x); axb.set_xticklabels(gl, rotation=20, ha="right", fontsize=8)
    axb.set_ylabel("phase std (rad)"); axb.set_title("Noise per group: raw vs our method"); axb.legend(fontsize=8)
    axh.hist(raw_all, bins=120, range=(-v, v), density=True, alpha=0.55, color="C3", label=f"raw error (σ={raw_all.std():.3f})")
    axh.hist(avg_all, bins=120, range=(-v, v), density=True, alpha=0.65, color="C2", label=f"our error (σ={avg_all.std():.3f})")
    axh.set_xlabel("pixel error vs clean (rad)"); axh.set_ylabel("density")
    axh.set_title("Error distribution over ALL groups"); axh.legend(fontsize=9)
    fig2.suptitle("Aggregate over all vacuum groups", fontsize=13)
    fig2.tight_layout(); fig2.savefig(out / "real_denoise_aggregate.png", dpi=135, bbox_inches="tight")
    print("saved", out / "real_denoise_cmp.png", "+", out / "real_denoise_aggregate.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Extracted")
    ap.add_argument("--group", default="Counting-dose10")
    ap.add_argument("--all", action="store_true", help="run every group + aggregate + error distribution")
    ap.add_argument("--aperture", choices=["old", "auto", "both"], default="both",
                    help="old=fixed r=12, auto=adaptive sideband radius, both=A/B table")
    ap.add_argument("--out", default="results/real_denoise")
    main(ap.parse_args())
