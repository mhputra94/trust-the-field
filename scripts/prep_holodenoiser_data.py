"""Reshape the Zenodo `Extracted/` vacuum data into the folder layout that
HoloDenoiser's data_generator_tif.py expects.

HoloDenoiser denoises HOLOGRAMS with Noise2Noise: it needs, per field of view,
two INDEPENDENT noisy captures (noise1 = input, noise2 = target) and an optional
clean reference (for validation PSNR). Vacuum is one flat field per group, so we
build N2N pairs from different exposures of the SAME group (same field, independent
noise) and use the highest exposure as the clean reference. This mirrors our own
vacuum-N2N setup and HoloDenoiser's multi-dose design.

Required layout the generator reads (base template "Vacuum{}_dr{}_noise2{}",
filled with rate, doserate, and data_type 'train'/'val'):

  <out>/Vacuum{rate}_dr{doserate}_noise2train/  fov_k.tif          (noise1, training)
  <out>/Vacuum{rate}_dr{doserate}_noise2val/    fov_k.tif          (noise1, validation)
  <out>/Vacuum{rate}_dr{doserate}_noise2/       fov_k_noise2.tif   (noise2 target)
  <out>/Vacuum{rate}_dr{doserate}_clean/        fov_clean.tif      (clean reference)

Group name -> (rate token, doserate):
  Counting-dose10 -> rate=Counting doserate=10 ; Linear-dose20 -> rate=Linear doserate=20 ...

NOTE: HoloDenoiser's exact pairing protocol is in the paper; this is a reasonable
reconstruction. After running, start a short training and check the generator's
"source image count" is > 0 (if 0, the paths/names are wrong).

Run from repo root:
    python scripts/prep_holodenoiser_data.py --root data/Extracted --out data/HoloData
Then train with:
    --train_data_multi "<ABS>/data/HoloData/Vacuum{}_dr{}_noise2{}" --rates Counting Linear --doserates 10 20
"""
import argparse, glob, os, re, shutil, itertools
from pathlib import Path


def obj_by_exposure(gdir):
    """{exposure: object-hologram path} for exposures that have an object TIFF."""
    exps = {}
    for f in glob.glob(os.path.join(gdir, "*.tif")):
        b = os.path.basename(f)
        m = re.search(r"exp([0-9.]+)[_-](obj|ob)\b", b) or re.search(r"exp([0-9.]+)[_-](obj|ob)", b)
        if m:
            exps[m.group(1).rstrip(".")] = f
    return dict(sorted(exps.items(), key=lambda kv: float(kv[0])))


def parse_group(name):
    """'Counting-dose10' -> ('Counting', '10')."""
    m = re.match(r"([A-Za-z]+)[-_]?dose(\d+)", name)
    if not m:
        return None
    return m.group(1), m.group(2)


def main(a):
    root, out = Path(a.root), Path(a.out)
    groups = [d for d in sorted(os.listdir(root)) if os.path.isdir(root / d / "ROI")]
    if not groups:
        print(f"no groups with ROI/ under {root}"); return

    total = {"train": 0, "val": 0}
    for g in groups:
        pg = parse_group(g)
        if pg is None:
            print(f"skip {g} (cannot parse rate/doserate)"); continue
        rate, dr = pg
        exps = obj_by_exposure(root / g / "ROI")
        if len(exps) < 3:
            print(f"skip {g} (only {len(exps)} exposures)"); continue
        ek = list(exps)
        clean_src = exps[ek[-1]]                                  # highest exposure = clean ref

        # all ordered exposure pairs (both directions) = independent noisy captures of same FOV
        pairs = [(a_, b_) for a_, b_ in itertools.permutations(ek, 2)]

        d_tr = out / f"Vacuum{rate}_dr{dr}_noise2train"
        d_va = out / f"Vacuum{rate}_dr{dr}_noise2val"
        d_n2 = out / f"Vacuum{rate}_dr{dr}_noise2"
        d_cl = out / f"Vacuum{rate}_dr{dr}_clean"
        for d in (d_tr, d_va, d_n2, d_cl):
            d.mkdir(parents=True, exist_ok=True)

        shutil.copy(clean_src, d_cl / "fov_clean.tif")           # shared clean (digit stripped -> fov_clean)

        n_val = max(1, len(pairs) // 5)                          # ~20% to validation
        for k, (ea, eb) in enumerate(pairs):
            split = "val" if k < n_val else "train"
            dst_in = (d_va if split == "val" else d_tr) / f"fov_{k}.tif"
            shutil.copy(exps[ea], dst_in)                         # noise1
            shutil.copy(exps[eb], d_n2 / f"fov_{k}_noise2.tif")  # noise2 (other exposure, same FOV)
            total[split] += 1
        print(f"{g:16s} rate={rate:9s} dr={dr}: {len(exps)} exps -> {len(pairs)} pairs "
              f"({len(pairs)-n_val} train / {n_val} val)")

    rates = sorted({parse_group(g)[0] for g in groups if parse_group(g)})
    drs = sorted({parse_group(g)[1] for g in groups if parse_group(g)})
    print(f"\nTOTAL: {total['train']} train + {total['val']} val images under {out}")
    print("\nTrain with:")
    print(f'  --train_data_multi "{out.resolve()}/Vacuum{{}}_dr{{}}_noise2{{}}" \\')
    print(f'  --val_data_multi   "{out.resolve()}/Vacuum{{}}_dr{{}}_noise2{{}}" \\')
    print(f'  --rates {" ".join(rates)} --doserates {" ".join(drs)}')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Extracted")
    ap.add_argument("--out", default="data/HoloData")
    main(ap.parse_args())
