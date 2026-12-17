"""Convert the full-resolution vacuum .dm4 holograms into tiled 512x512
Noise2Noise pairs for HoloDenoiser FINE-TUNING.

Each group (e.g. VacuumCounting-dose10-exposure control) holds obj/ref holograms
of the SAME vacuum field at 10 exposures. A patch location across two exposures of
the same series (obj-obj or ref-ref) is the same field with independent noise = an
N2N pair; the highest exposure gives the clean reference. Full-res images tile into
dozens of 512 patches, yielding thousands of training samples.

Writes HoloDenoiser's layout (template "Vacuum{}_dr{}_noise2{}"):
  <out>/Vacuum{Mode}_dr{dose}_noise2train/  t_k.tif          (noise1)
  <out>/Vacuum{Mode}_dr{dose}_noise2val/    t_k.tif          (noise1, val)
  <out>/Vacuum{Mode}_dr{dose}_noise2/       t_k_noise2.tif   (noise2 target)
  <out>/Vacuum{Mode}_dr{dose}_clean/        t_k_clean.tif    (clean, highest exp)

Run (needs ncempy):
    python scripts/dm4_to_tiles.py --root /mnt/Database/Putra/HOLO --out /mnt/Database/Putra/HOLO/FineData
"""
import argparse, glob, os, re
from pathlib import Path
import numpy as np
import tifffile
from ncempy.io import dm


def read_dm4(path):
    arr = dm.dmReader(path)["data"]
    return np.asarray(arr, np.float32)


def series_by_exposure(gdir, role):
    """{exposure: path} for obj or ref .dm4 in a group dir."""
    out = {}
    for f in glob.glob(os.path.join(gdir, "*.dm4")):
        b = os.path.basename(f)
        m = re.search(rf"exp([0-9.]+)_{role}\b", b) or re.search(rf"exp([0-9.]+)_{role}", b)
        if m:
            out[m.group(1).rstrip(".")] = f
    return dict(sorted(out.items(), key=lambda kv: float(kv[0])))


def parse_group(name):
    m = re.search(r"(Counting|Linear)\D*dose(\d+)", name)
    return (m.group(1), m.group(2)) if m else None


def tiles(img, size, stride):
    H, W = img.shape
    for i in range(0, H - size + 1, stride):
        for j in range(0, W - size + 1, stride):
            yield i, j


def main(a):
    root, out = Path(a.root), Path(a.out)
    groups = [d for d in sorted(os.listdir(root))
              if os.path.isdir(root / d) and parse_group(d) and "dose" in d]
    if not groups:
        print(f"no vacuum groups under {root}"); return

    total = {"train": 0, "val": 0}
    for g in groups:
        mode, dose = parse_group(g)
        gdir = root / g
        d_tr = out / f"Vacuum{mode}_dr{dose}_noise2train"
        d_va = out / f"Vacuum{mode}_dr{dose}_noise2val"
        d_n2 = out / f"Vacuum{mode}_dr{dose}_noise2"
        d_cl = out / f"Vacuum{mode}_dr{dose}_clean"
        for d in (d_tr, d_va, d_n2, d_cl):
            d.mkdir(parents=True, exist_ok=True)

        k = 0
        for role in ("obj", "ref"):
            ser = series_by_exposure(gdir, role)
            if len(ser) < 3:
                continue
            ek = list(ser)
            clean_img = read_dm4(ser[ek[-1]])                     # highest exposure
            imgs = {e: read_dm4(ser[e]) for e in ek}
            pairs = [(ek[i], ek[i + 1]) for i in range(len(ek) - 1)]  # consecutive exposures
            if a.all_pairs:
                pairs = [(ek[i], ek[j]) for i in range(len(ek)) for j in range(len(ek)) if i != j]
            for ea, eb in pairs:
                a_img, b_img = imgs[ea], imgs[eb]
                for (i, j) in tiles(a_img, a.size, a.stride):
                    sl = (slice(i, i + a.size), slice(j, j + a.size))
                    split = "val" if (k % 10 == 0) else "train"
                    tifffile.imwrite((d_va if split == "val" else d_tr) / f"t_{k}.tif", a_img[sl])
                    tifffile.imwrite(d_n2 / f"t_{k}_noise2.tif", b_img[sl])
                    tifffile.imwrite(d_cl / f"t_{k}_clean.tif", clean_img[sl])
                    total[split] += 1
                    k += 1
        print(f"{g:40s} mode={mode} dr={dose}: {k} patch-pairs", flush=True)

    print(f"\nTOTAL: {total['train']} train + {total['val']} val patches under {out}")
    rates = sorted({parse_group(g)[0] for g in groups})
    drs = sorted({parse_group(g)[1] for g in groups})
    print("\nFine-tune with:")
    print(f'  --train_data_multi "{out.resolve()}/Vacuum{{}}_dr{{}}_noise2{{}}" \\')
    print(f'  --val_data_multi   "{out.resolve()}/Vacuum{{}}_dr{{}}_noise2{{}}" \\')
    print(f'  --rates {" ".join(rates)} --doserates {" ".join(drs)}')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/Database/Putra/HOLO")
    ap.add_argument("--out", default="/mnt/Database/Putra/HOLO/FineData")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--stride", type=int, default=512, help="patch stride (512=no overlap, 256=50% overlap)")
    ap.add_argument("--all_pairs", action="store_true", help="all exposure pairs (default: consecutive only)")
    main(ap.parse_args())
