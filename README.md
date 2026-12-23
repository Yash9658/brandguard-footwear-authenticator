# BrandGuard — Footwear Counterfeit Detection

Binary computer vision classifier (**ResNet18**, PyTorch) trained with **dual-strength Stable Diffusion XL (SDXL) Img2Img** synthetic defects and quality-balanced augmentations to detect counterfeit footwear logos.

![Workflow Example](Workflow.png)

---

## Architecture & Pipeline

1. **Authentic balancing (`data_generation/generate_data.py`):** produces mild geometric/brightness variants plus degraded low-quality authentic captures (downscale/blur/Gaussian noise) so the model cannot shortcut on "low quality = fake".
2. **Synthetic counterfeits (dual-strength SDXL Img2Img):**
   - **Low strength (`0.45–0.55`, guidance `8.0`):** subtle texture/detail defects.
   - **High strength (`0.70–0.88`, guidance `10.0`):** aggressive semantic/typo mutations (e.g., `Nike → Niky`).
   - Followed by 10 procedural post-defects (`thin`, `thicken`, `missing`, `doubleprint`, `coloroff`, `blur`, `perspective`, `outline`, `edgejitter`, `missingletter`).
3. **Training & Evaluation (`model_training/train.py`):**
   - Pre-trained **ResNet18** (2-class head, class-weighted `CrossEntropyLoss`, Adam `lr=1e-4`, 15 epochs).
   - **Leakage-resistant `--split-mode group` (default):** uses `GroupShuffleSplit` on `extract_group_id()` so all augmented/synthetic derivatives of a base logo stay inside the same split.
   - Exports `logo_resnet18.pth` and `metrics.json` (accuracy, per-class precision/recall/F1, ROC-AUC, confusion matrix).

---

## Verified Leakage Ablation (`Nike` vs. `Nike` — Matched Brand, T4 GPU)

Trained with `model_training/train.py` on **matched-brand** committed assets (`images/original_logo/Nike`: `300` real vs. `images/counterfeit/Nike`: `1,006` synthetic fakes = **`1,306` images**) using **ResNet18**, Adam (`lr=1e-4`), batch `16`, `15` epochs, best val-accuracy checkpoint, `seed=42`. *(Using matched brands avoids the shortcut of distinguishing `Adidas`/`Fila`/`Jordan` reals from `Nike`/`New Balance` fakes.)*

| Metric | Legacy `--split-mode stratified` | Leakage-Free `--split-mode group` | Delta |
| :--- | :---: | :---: | :---: |
| Train / Val split | `1,044` / `262` | `1,094` / `212` | Unseen base logos held out |
| Epoch 1 Train → Val Acc | `86.69%` → `99.62%` | `89.95%` → `83.96%` | Removes epoch-1 leakage |
| **Best Val Accuracy** | **`100.00%`** (`262/262`) | **`93.87%`** (`199/212`, epoch 6) | **`-6.13 pp`** |
| **Fake Precision / Recall / F1** | `1.0000` / `1.0000` / `1.0000` | **`0.9270` / `1.0000` / `0.9621`** | `0` missed fakes |
| **Real Precision / Recall / F1** | `1.0000` / `1.0000` / `1.0000` | **`1.0000` / `0.7234` / `0.8395`** | Stricter unseen-logo bar |
| **ROC-AUC** | `1.0000` | **`0.9171`** | **`-0.0829`** |
| Confusion Matrix `[[Fake→Fake, Fake→Real], [Real→Fake, Real→Real]]` | `[[202, 0], [0, 60]]` | `[[165, 0], [13, 34]]` | `13` real→fake errors exposed |

**Key ML Engineering Insights:**
- Random image-level splitting leaked augmented/SDXL variants of the same base logo across train and val — inflating validation accuracy from **`93.87%` → `100.00%`** and ROC-AUC from **`0.9171` → `1.0000`**.
- Under `group` splitting, validation loss climbed from `0.3326` (epoch 4) to `1.2054` (epoch 14) while training accuracy reached `99.63%`, confirming both the value of best-checkpoint selection (epoch 6) and the need for more distinct real base logos.

---

## Verified Historical Evaluation (`4Errors.png`)

Computed directly from the committed confusion matrix (`4Errors.png`, `20%` validation split — **736 held-out images**):

| Metric | Value |
| --- | ---: |
| Validation samples | `736` (`472` Fake / `264` Real) |
| Correct predictions | `732 / 736` (`469` Fake, `263` Real) |
| Errors | `4` (`3` Fake→Real FN, `1` Real→Fake FP) |
| **Accuracy** | **`99.46%`** |
| **Fake Precision / Recall / F1** | **`99.79%` / `99.36%` / `99.57%`** |
| **Real Precision / Recall** | **`98.87%` / `99.62%`** |

<p float="left">
  <img src="4Errors.png" width="38%" />
  <img src="result1.png" width="30%" />
  <img src="result2.png" width="30%" />
</p>

> **Transparency & Methodology Notes:**
> - **Dataset counts reconciled:** An earlier README cited `4,860` images, `stats.png` plots `3,600` (`1,800`/`1,800`), `4Errors.png` reflects a `20%` split of `3,680` (`736` val images), and the committed `images/` folder contains `2,404` sample assets (`1,316` original, `1,088` counterfeit).
> - **Split-leakage caveat on legacy plots:** In `result1.png` / `result2.png`, validation accuracy exceeded training accuracy from epoch 1 because the original Colab script used random `train_test_split` across augmented copies of base logos. The refactored `model_training/train.py` defaults to **`--split-mode group`** so future re-training reports leakage-free metrics.

---

## Sample Outputs

<p align="center">
  <img src="Results/Adidas11_fake_6.jpg" width="30%">
  <img src="Results/Converse2_fake_0.jpg" width="30%">
  <img src="Results/Nike21_fake_4_HIGH_s0.73_coloroff_typo-NIKY.jpg" width="30%">
</p>

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Generate authentic + SDXL counterfeit images (GPU recommended; add --skip-sdxl for CPU aug only)
python data_generation/generate_data.py \
  --source images/original_logo/Nike \
  --real-out data/real/Nike \
  --fake-out data/fake/Nike \
  --brand Nike

# 2. Train & evaluate ResNet18 with group-aware (leakage-free) splitting
python model_training/train.py \
  --real-dir data/real \
  --fake-dir data/fake \
  --split-mode group \
  --epochs 15 \
  --output-dir artifacts
```

---

## Testing & CI

```bash
pip install -r requirements-dev.txt
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) runs syntax checks and Pytest (typo-list cleanliness, base-logo group-split leakage checks, metric calculations, and all 10 post-defect transforms) on Python 3.12 without requiring a GPU.

---

## Repository Structure

```text
brandguard-footwear-authenticator/
├── data_generation/
│   └── generate_data.py     # English CLI: authentic balancing + dual-strength SDXL + 10 post-defects
├── model_training/
│   └── train.py             # English CLI: group-split ResNet18 training + ROC-AUC/F1/metrics.json
├── tests/
│   └── test_brandguard.py   # Pytest checks (grouping, defects, metrics, dataset validation)
├── images/                  # Committed sample logo assets (2,404 images)
├── Results/                 # Sample generated counterfeit outputs
├── 4Errors.png, result1.png, result2.png, stats.png, Workflow.png
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── LICENSE
└── .github/workflows/ci.yml
```

## License

MIT — see [LICENSE](LICENSE).
