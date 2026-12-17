# Running HoloDenoiser (Luo et al. 2026) end-to-end

HoloDenoiser is a **separate, published** TensorFlow/Keras denoiser — NOT our method.
If you use it, cite it: Luo, Wang, Yu et al., *Advanced Science* (2026) e77380,
DOI 10.1002/advs.77380; data DOI 10.5281/zenodo.22226803.

It denoises **holograms** (not reconstructed phase) with Noise2Noise, using a
carrier/sideband-aware hybrid spatial–spectral CNN. Below: fresh environment →
data prep → training → evaluation.

---

## 0. Prerequisites
- A GPU box (you have one; use `CUDA_VISIBLE_DEVICES=3`).
- The HoloDenoiser code unzipped somewhere, e.g. `~/HoloDenoiser-main/`.
- Your Zenodo vacuum data already extracted at `data/Extracted/` (the
  `Counting-dose10/ROI/*obj*.tif …` tree you already have).

---

## 1. Fresh environment (TensorFlow 2.16 / Keras 3.7)
Keep it **separate** from our PyTorch env — different framework.

```bash
conda create -n holod python=3.11 -y
conda activate holod
cd ~/HoloDenoiser-main
pip install -r requirements.txt
```

Check TensorFlow sees the GPU:
```bash
CUDA_VISIBLE_DEVICES=3 python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```
If the list is **empty**, install the CUDA-bundled wheel instead:
```bash
pip install "tensorflow[and-cuda]==2.16.1"
```

---

## 2. Prepare the data into HoloDenoiser's layout
HoloDenoiser needs, per field of view, two **independent noisy** captures
(noise1 = input, noise2 = target) + a clean reference. Our helper builds that from
your `Extracted/` exposures (different exposures of the same vacuum field = the N2N
pairs; highest exposure = clean). Run from **our repo root**:

```bash
python scripts/prep_holodenoiser_data.py --root data/Extracted --out data/HoloData
```

It prints the exact `--train_data_multi` / `--rates` / `--doserates` to use, and
creates (for each group, e.g. Counting / dose 10):
```
data/HoloData/VacuumCounting_dr10_noise2train/  fov_k.tif          (noise1, train)
data/HoloData/VacuumCounting_dr10_noise2val/    fov_k.tif          (noise1, val)
data/HoloData/VacuumCounting_dr10_noise2/       fov_k_noise2.tif   (noise2 target)
data/HoloData/VacuumCounting_dr10_clean/        fov_clean.tif      (clean ref)
```

> The exact N2N pairing protocol is in their paper; this is a reasonable
> reconstruction. Verify in step 3 that the generator prints **source image count > 0**.

---

## 3. Train
The modules live in subfolders and are imported as top-level names, so **put all
three on `PYTHONPATH`** (this is the usual cause of `ModuleNotFoundError`):

```bash
cd ~/HoloDenoiser-main
export PYTHONPATH="$PWD/Data_load:$PWD/Model:$PWD/Loss_function:$PWD"

# use the ABSOLUTE path that prep printed; {} placeholders are literal (the loader fills them)
DATA=/ABS/PATH/TO/our-repo/data/HoloData

CUDA_VISIBLE_DEVICES=3 python Train_model.py \
  --train_data_multi "$DATA/Vacuum{}_dr{}_noise2{}" \
  --val_data_multi   "$DATA/Vacuum{}_dr{}_noise2{}" \
  --rates Counting Linear \
  --doserates 10 20 \
  --model HoloDenoiser \
  --epoch 120 \
  --batch_size 4 \
  --result_root results_holo
```

First-run tips:
- **Smoke test first:** `--epoch 2` and watch the startup print
  `source image count: N` — if `N = 0`, the paths/`--rates`/`--doserates` don't
  match the folder names; fix before the long run.
- **Out of memory?** 512×512 full images are heavy. Lower `--batch_size` (2), or
  train on crops: add `--patch_size 256 --patches_per_image 4`.
- `--rates`/`--doserates` must match the folder tokens prep made (rate = Counting/Linear,
  doserate = 10/20).

---

## 4. Evaluation (built into training)
Validation PSNR/SSIM is computed every epoch and the best model is saved. Look in
`results_holo/<run>/`:
- `best_model.keras` — best checkpoint (highest denoised PSNR).
- `log_PSNR_SSIM.csv`, `log_train_val_metrics.csv` — metric curves.
- `validation_visualizations/` — noisy vs denoised vs clean image panels.
- `log_loss.csv`, `training_log.log` — loss history / log.

To denoise a hologram with the trained model:
```python
import numpy as np, tensorflow as tf
from PIL import Image
m = tf.keras.models.load_model("results_holo/<run>/best_model.keras", compile=False)
h = np.asarray(Image.open("some_hologram.tif"), np.float32)[None, ..., None]
den = m.predict(h)[0, ..., 0]
```

---

## 5. Fold it into OUR comparison (the strong story)
Reconstruct phase from HoloDenoiser's **denoised holograms** with our pipeline,
then score it the honest way — RMSE vs truth on synthetic, and std / RMSE-to-clean
on real vacuum — next to our training-free and mini-U-Net rows. That makes our
"Trust the Field" framework the **auditor** of a published SOTA method: if it over-
smooths, our truth-referenced metric catches it, exactly as it caught the
vacuum-trained mini U-Net.
