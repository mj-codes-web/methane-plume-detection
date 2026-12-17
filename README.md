# Methane Plume Detection From Satellite Imagery

A segmentation pipeline that highlights candidate methane plumes in airborne/satellite-style observations
and reports pixel- and tile-level performance, with test-time-augmentation uncertainty.

> **Independence statement.** This is an independent implementation written from scratch for learning purposes.
> It is not affiliated with C-CORE or its AI4CH4 initiative, and it does not reuse code from the STARCOP
> repository. STARCOP is used only as a public labelled dataset and as a published benchmark for context.

## Results (held-out test flights, 342 tiles)

| Method | Pixel precision | Pixel recall | Pixel F1 | Pixel IoU | Tile AP | Tile ROC-AUC |
|---|---|---|---|---|---|---|
| mag1c threshold baseline (1000 ppm·m) | 0.19 | 0.32 | 0.24 | 0.14 | 0.54 | 0.62 |
| U-Net (single pass, threshold 0.15) | 0.60 | 0.72 | 0.65 | 0.48 | 0.95 | 0.96 |
| U-Net + 8x TTA (threshold 0.20) | 0.59 | 0.75 | 0.66 | 0.49 | n/a | n/a |

Thresholds were chosen on the validation split only; the test split was evaluated once at the end.
Tile-level scores use the maximum plume probability (U-Net) or the count of pixels above 1000 ppm·m (baseline) to
decide whether a tile contains a plume. About 49% of test tiles contain a plume, so the baseline's tile AP of 0.54
is close to chance. Validation pixel F1 was 0.61 (U-Net) vs 0.30 (baseline).

![validation PR curve](results/02_val_pr_curve.png)

### Where it works and where it fails (test set, single pass)

| Subset | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| "easy" tiles (57, all with plumes) | 0.81 | 0.72 | 0.76 | 0.61 |
| "hard" tiles (197: 109 with plumes, 88 without) | 0.34 | 0.72 | 0.46 | 0.30 |

- Recall is similar across difficulty levels; precision is what drops. Most errors are false alarms.
- Of the 176 test tiles with no plume, the median has 0 false-positive pixels, but 14.8% have at least 50
  predicted plume pixels, and a few have thousands (diffuse bright blobs in the mag1c layer).
- Plumes under 100 pixels are outlined poorly (median tile IoU 0.32), though 78% still get at least 10 pixels of overlap.
- Some small plumes are missed entirely (example: tile 78).

![test predictions](results/03_test_predictions.png)

### Uncertainty (8-fold flip/rotation test-time augmentation)

![TTA uncertainty](results/04_tta_uncertainty.png)

- The spread across the 8 views identifies false positives among predicted-plume pixels with AUROC 0.72
  (0.5 = no signal); low mean probability alone does slightly better (0.76).
- Uncertainty concentrates on **object boundaries**. It stays low inside confidently wrong objects, such as the
  large false-alarm blobs in tile 221, so it does not flag whole-object errors.
- The probabilities are **overconfident**: pixels with predicted probability 0.9-1.0 are real plume only 76% of
  the time, and the 0.5-0.6 bin is 38%. The overall ECE (0.001) is dominated by background pixels and is not meaningful.
  Treat the output as a score, not a calibrated probability.

## Data

STARCOP (Ruzicka et al., 2023), accessed through the TACO repackaging on Hugging Face (`isp-uv-es/starcop-taco`).
Original data: AVIRIS-NG (NASA JPL). Each 512x512 tile has simulated WorldView-3 SWIR bands (8), a mag1c methane
enhancement layer (ppm·m) and a binary plume mask. Splits are by flight, with no flight shared between splits.

- This project uses the simulated WV3 bands and mag1c only (the hyperspectral AVIRIS cube is not used).
- Subset: 1,200 of 3,080 training tiles (stratified by plume presence and difficulty, seed 42) plus all
  345 validation and 342 test tiles. The exact tiles are listed in `configs/manifest.csv`.
- Plumes are rare: about 0.25% of pixels, and a median plume covers about 0.12% of a tile.
- Pixel size is about 7.2-7.5 m depending on the flight, and tiles are rotated relative to the map grid.

## Method

- Input: 9 channels = 8 WV3 bands (clipped at the 99.9th percentile, standardised with train-only statistics) +
  `log1p(clip(mag1c, 0, 5000))` scaled to 0-1. No-data pixels are zeroed and excluded from the loss and every metric.
- Model: U-Net with a ResNet-34 encoder (24.5 M parameters), trained from scratch (no pretrained weights).
- Loss: masked BCE (pos_weight 5) + soft Dice. AdamW, lr 3e-4, cosine schedule, batch size 8, mixed precision,
  flip/rot90 augmentation. 30 epochs; the checkpoint from epoch 22 (best validation F1) is the released model.
- Evaluation: pixel precision/recall/F1/IoU on valid pixels; tile-level average precision and ROC-AUC.

## Usage

```bash
pip install -r requirements.txt
python -m src.predict --input path/to/tiles --output path/to/results
# options: --threshold 0.20  --no-tta  --min-area 50  --weights path/to/weights.pt
```

`--input` is a folder containing `wv3.tif` (8 bands) and `mag1c.tif`, or a folder of such tile folders. Per tile it writes
`prob.tif`, `uncertainty.tif` and `mask.tif` (georeferenced, no-data masked), plus `overlay.png`; one `summary.csv` lists
plume pixels, area (m²), maximum probability and mean uncertainty. Example output: `results/demo_predictions/`.
Weights: `models/unet_resnet34_fp16.pt`.

Plume area in `summary.csv` is the area of predicted plume pixels. It is **not** an emission rate.

## Reproducing the training run

```bash
pip install -r requirements.txt
python -m src.download_data --data-dir data                         # ~10.5 GB, resumable
python -m src.run_training --data-dir data/DATA --out checkpoints   # needs a CUDA GPU; about 2.3 min/epoch on a T4
```

Expect slightly different numbers from the ones above (GPU nondeterminism and mixed precision); the released run
reached its best validation pixel F1 of 0.609 at epoch 22. Final evaluation (threshold selection, TTA, error analysis,
weight export) was run in notebook cells and is not scripted yet.

## Repository layout
src/dataset.py data loading, normalisation, valid mask, augmentation
src/model.py U-Net builder
src/losses.py masked BCE + Dice
src/train.py training / validation functions
src/metrics.py precision / recall / F1 / IoU
src/predict.py inference command-line tool
src/download_data.py fetches the tile subset listed in configs/manifest.csv
src/run_training.py training command-line tool
configs/ manifest.csv (tile subset), norm_stats.json
results/ figures and metrics (baseline_threshold.json, final_eval.json, error_analysis.json, uncertainty.json)
models/ trained weights (fp16)


## Limitations

- **Simulated imagery.** The WV3 bands are simulated from AVIRIS-NG hyperspectral data, and the mag1c layer is computed from
  that hyperspectral data. Performance on real multispectral satellite imagery is untested here.
- Single training run with one seed on a subset (39%) of the training tiles; the epoch was selected on validation, so
  validation numbers are slightly optimistic. Differences of a few F1 points should not be over-interpreted.
- False alarms on bright diffuse mag1c structures are the main error mode; the uncertainty estimate does not catch them.
- Probabilities are overconfident (see above); no calibration step is applied.
- Not a flux quantification method, and not validated for regulatory or operational use.
- Final evaluation steps (threshold selection, TTA, error analysis, weight export) were run in notebook cells and are not scripts.
- `src/run_training.py` has been syntax-checked but not yet run end to end.

## Licence and attribution

- Data: CC-BY-NC-4.0 (STARCOP / AVIRIS-NG). The trained weights are derived from this data, so use them for
  **non-commercial purposes only**. Please cite the original work:
  Ruzicka, V. et al. *Semantic segmentation of methane plumes with hyperspectral machine learning models.*
  Scientific Reports 13, 19999 (2023). https://doi.org/10.1038/s41598-023-44918-6
- Code licence: not yet chosen.
