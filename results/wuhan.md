**For research and education use only — not for diagnosis.**

# Wuhan ALSNet lymphoblast and normal-cell tests of frozen Model 2d — RESULTS (aggregate only)

## Comparison of whole-image and cropped inputs

All three runs scored the same 13,494 deduplicated lymphoblast images with the same frozen Model 2d, JPEG q92, Reinhard stain normalization, Resize 224, CenterCrop and cutoffs. Each run had 0 failed images. Amendment 2 and the crop-fix pre-registration were each hashed before their own run, after the earlier whole-image result was known.

| Measure | Whole image (Amendment 1) | Original crop (v4, Amendment 2) | Fixed clamped crop (current default) |
|---|---|---|---|
| Sensitivity (flagged / images) | 13,246 / 13,494 = **98.16%** | 13,221 / 13,494 = **97.98%** | 13,197 / 13,494 = **97.80%** |
| Wilson 95% CI | 97.92%–98.38% | 97.73%–98.20% | 97.54%–98.03% |
| Blast-only sensitivity, P(blast) ≥ 0.135 | 13,221 / 13,494 = 97.98% | 13,192 / 13,494 = 97.76% | 13,171 / 13,494 = 97.61% |
| Blast-only Wilson 95% CI | 97.73%–98.20% | 97.50%–98.00% | 97.33%–97.85% |
| Reflect-padded crops | Not applicable (no crop) | 10,601 / 13,494 (78.56%) | 0 / 13,494 (0%) |
| Missed lymphoblasts | 248 | 273 | 297 |
| Verdict (sensitivity ≥ 90% and lower CI > 85%) | Pass | Pass | Pass |

The three sensitivities are within 0.37 percentage points of each other. The fixed crop slightly lowered sensitivity on this dataset; its benefit is that it removes mirrored padding.

### Padding issue and fix

The original automatic crop locates a cell and takes a square window 1.35 times the cell diameter. If that window is larger than the image or extends past an edge, the original crop fills the outside with a mirror reflection. On these small pre-cut single-cell images, this can put mirrored copies of the cell and neighbouring cells into the model input. For the original-crop rerun, the earlier stop rule for padding was waived before scoring, and padding was reported instead.

Descriptively, the original crop flagged 10,545 / 10,601 padded images (99.47%) and 2,676 / 2,893 unpadded images (92.50%). These are different images, so this difference does not show that padding caused it.

The fixed crop starts from the same window, caps its side at the image's shorter side, and shifts the window inside the image, as close to the cell as possible. It never pads. Windows that already lie inside the image are unchanged. If no cell is located, both crops use the same fallback: a centred square with side equal to 92% of the shorter side. On Wuhan, 10,601 windows changed and 10,035 were reduced in size; all 13,494 cells were located.

Since December 31, 2026, **the clamped crop is the default for new Model 2d runs**. The original reflect-padded crop remains available as `crop_mode="locked_reflect"` to reproduce earlier results. See [src/crop/](../src/crop/README.md) and the [decision](../src/crop/DECISION_clamped_default.md).

Documents (original SHA-256):
- [AMENDMENT_2.md](../src/wuhan/AMENDMENT_2.md): `f6df8b66b84ddcadd31dd48fdf770bd955ce83491d21c92d9552b7e8d889faa2`
- [CROP_FIX_PREREG.md](../src/crop/CROP_FIX_PREREG.md): `81757c3afb7c78cba0f202061519eeac4031d5b30e7701022b0205c0e58ef814`
- [DECISION_clamped_default.md](../src/crop/DECISION_clamped_default.md): `c2f9e46d5d62907a9585edc4996d60e9446f1193c6787fb083689e8de79e90a6`

### Predicted classes across the three runs

All of these images are labelled lymphoblasts. A missed image is one that neither flag rule flagged.

| Predicted class | Whole image: all | Whole image: missed | Original crop: all | Original crop: missed | Fixed crop: all | Fixed crop: missed |
|---|---:|---:|---:|---:|---:|---:|
| neutrophil_segmented | 0 | 0 | 1 | 1 | 0 | 0 |
| neutrophil_band | 5 | 2 | 3 | 2 | 6 | 2 |
| lymphocyte | 490 | 196 | 533 | 237 | 615 | 252 |
| monocyte | 20 | 8 | 17 | 7 | 23 | 10 |
| eosinophil | 4 | 0 | 17 | 5 | 4 | 0 |
| basophil | 72 | 24 | 53 | 14 | 67 | 21 |
| immature_granulocyte | 21 | 1 | 41 | 3 | 14 | 1 |
| erythroblast | 8 | 0 | 7 | 0 | 6 | 0 |
| blast | 12,724 | 0 | 12,656 | 0 | 12,632 | 0 |
| reactive_lymphocyte | 150 | 17 | 166 | 4 | 127 | 11 |
| Total | 13,494 | 248 | 13,494 | 273 | 13,494 | 297 |

Most missed lymphoblasts were predicted as lymphocytes: 196 with the whole image, 237 with the original crop and 252 with the fixed crop.

### CytologIA regression check: passed

A regression check compared the original automatic crop with the clamped crop on the same 9,527 boxes from 8,940 CytologIA images, with 0 failures. Lymphoblast recall rose from **4,125 / 4,327 = 95.33%** to **4,159 / 4,327 = 96.12%** (exact two-sided McNemar test, **p = 5.65 × 10⁻⁸**; 38 lymphoblasts flagged only by the fixed crop, 4 only by the original crop). CytologIA images are small fields, and 6,051 / 9,527 crops (63.51%) changed; the remaining crops were identical. The overall flag rate across all boxes changed from 7,354 / 9,527 (77.19%) to 7,383 / 9,527 (77.50%). CytologIA was previously used in this project, so this is not held-out evidence. Credit: CytologIA, Groupe Francophone d'Hématologie Cellulaire (GFHC), [DOI 10.60597/9st8-xe88](https://doi.org/10.60597/9st8-xe88).

### Caveats for all three runs

- The images are **bone marrow, not peripheral blood**.
- **All cells in these three lymphoblast runs were lymphoblasts, so those runs did not measure specificity.** The later [normal-cell test](#normal-cell-false-flag-test) measured false flags separately.
- There are **no patient IDs**, so the cell-level confidence intervals are too tight: cells from the same patient may be correlated.
- Capping and shifting the window changes the context around the cell.
- The 12 fixed-crop sanity images recorded 12 located cells and 0 padded crops. The planned visual review of that contact sheet was not performed, because the sheet remained in the scoring environment.
- Scanner, stain and lab differ from Model 2d's training sources, and overlap with its training data was not checked.
- cAItomorph was not rescored with the fixed crop.

## Original whole-image run (Amendment 1)

Data: Lymphoblast.zip only, from Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0. The downloaded file (1,634,938,224 bytes) matched the published md5 062f8379d3ceb26d21d585253ee11d7f.

- PLAN.md sha256: `373f7a3f4d69ef5f5bbd41240719fa8ff959ba2c6758e1555a064f69207229c4`
- AMENDMENT_1.md sha256: `9227212d9908c3d0deb090bfe7de655be2077ca1649ea8f7fa6244dd7548ba03`

Both documents were written and hashed before any Wuhan image was scored: the plan before the first download, and Amendment 1 after the first label-blind sanity check, which stopped the run before scoring. Sanitized copies are in [src/wuhan/](../src/wuhan/README.md). Model 2d checkpoint sha256 ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240 was verified in the kernel. No training and no GPU.

**Preprocessing change:** the first sanity check tripped because the locked locate-and-crop used reflect padding on 12 of 12 images. Under Amendment 1, each image was used whole, followed by the unchanged JPEG q92, Reinhard stain normalization, Resize 224, CenterCrop, model and cutoffs. **These results are not strictly comparable with earlier 2d numbers.** The repeated 12-image label-blind sanity check passed: all 12 were readable, and the contact sheet showed each whole image with its mirror padding gone.

Run: Kaggle CPU only. Total runtime 93.5 minutes, of which scoring took 88.8 minutes. Images: 13,494; scored: 13,494; **failed: 0**.

### Deduplication
- Exact pixel duplicate groups: 0.
- Same-number JPG/PNG pairs: 6,551. None had identical pixels or grayscale NCC ≥ 0.98 (median NCC 0.240). The remaining 392 images were JPG only.
- Removed: 0. Kept: all 13,494 (6,943 JPG, 6,551 PNG).
- Near-duplicates across different numbers: 92 hash candidates, 30 confirmed pairs involving 60 distinct images. These were kept in the primary analysis, as planned.

### Primary endpoint
Flag if P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135, where P(abnormal) = immature granulocyte + erythroblast + blast + reactive lymphocyte.

**Sensitivity: 13,246 / 13,494 = 98.16%, cell-level Wilson 95% CI 97.92%–98.38%.**

Bar fixed in advance: Pass if sensitivity ≥ 0.90 and lower 95% CI > 0.85; Partial if sensitivity ≥ 0.80; Fail otherwise. **Verdict: Pass.**

### Secondary measures (descriptive)
- **Blast-only** (P(blast) ≥ 0.135): 13,221 / 13,494 = **97.98%**, Wilson 95% CI 97.73%–98.20%.
- **Including duplicates:** identical to the primary result, because deduplication removed 0 images.
- **Per scanner:** not available. The files are in one folder and their names show no scanner.

| Predicted class (argmax) | All images | Missed images (not flagged) |
|---|---|---|
| neutrophil_segmented | 0 (0.00%) | 0 (0.00%) |
| neutrophil_band | 5 (0.04%) | 2 (0.81%) |
| lymphocyte | 490 (3.63%) | 196 (79.03%) |
| monocyte | 20 (0.15%) | 8 (3.23%) |
| eosinophil | 4 (0.03%) | 0 (0.00%) |
| basophil | 72 (0.53%) | 24 (9.68%) |
| immature_granulocyte | 21 (0.16%) | 1 (0.40%) |
| erythroblast | 8 (0.06%) | 0 (0.00%) |
| blast | 12,724 (94.29%) | 0 (0.00%) |
| reactive_lymphocyte | 150 (1.11%) | 17 (6.85%) |
| Total | 13,494 | 248 |

There were 248 missed lymphoblasts; most were predicted as lymphocyte (196, 79.03%).

### Near-duplicate sensitivity check: bounds only
The kernel saved the number of confirmed near-duplicate pairs but not which images formed them. The exact result after dropping one image from each pair therefore cannot be calculated from these outputs.

Instead, these are **worst-case bounds for removing any 30 images**, leaving 13,464:
- Lower bound (all 30 removed images were flagged): 13,216 / 13,464 = **98.16%**, Wilson 95% CI 97.92%–98.37%.
- Upper bound (all 30 removed images were missed): 13,246 / 13,464 = **98.38%**, Wilson 95% CI 98.15%–98.58%.
- Blast-only bounds: 97.97% to 98.20%.

Every value within these bounds meets the pass bar.

### Caveats for the whole-image run
- The whole image was used instead of the locked locate-and-crop, so these results are not comparable with earlier 2d numbers.
- The images are bone marrow, not peripheral blood.
- There are no patient IDs, so clustering is not possible. The confidence intervals are cell-level and probably too narrow, because cells from the same patient are correlated.
- All test cells were lymphoblasts, so specificity is untested and there is no false-flag rate or precision, and no confusion matrix against other classes. Model 2d predicted blast for 12,724 of 13,494 images (94.29%), so it may over-call blasts on bone marrow.
- Overlap with Model 2d's training data was not checked.

## Normal-cell false-flag test

Frozen Model 2d was run on a Google Colab Tesla T4 (float32) with the **default clamped crop** and the same locked cutoffs. All 15 downloaded archives matched their Zenodo sizes and MD5 checksums. A seeded sample of up to 1,500 deduplicated images per normal class and up to 500 per separate-stratum class was used.

- [SPEC_PLAN.md](../src/wuhan/normals/SPEC_PLAN.md), original SHA-256 `6865763a5d139b09a888b9c19eca71ebfac22d20e9f6df94721ad53c0841b793`
- [SPEC_AMENDMENT_1.md](../src/wuhan/normals/SPEC_AMENDMENT_1.md), original SHA-256 `13faa100f208674a6014f5d7cba088e3604a9b0ddd1a2c08a335c0484b0393f0`: change from Kaggle CPU to Colab GPU before scoring.
- [Scoring and analysis code](../src/wuhan/normals/README.md)

### Primary result

**False flags: 755/7,828 = 9.64%** (95% Wilson CI 9.01%–10.32%).
**Specificity: 7,073/7,828 = 90.36%** (95% Wilson CI 89.68%–90.99%).
Descriptive band: **good**. The pooled figure hides higher false-flag rates for monocytes (23.27%) and lymphocytes (19.27%). These bands are descriptive, not pass/fail: good ≤10%, concerning >10% to 25%, poor >25%.

Secondary: unweighted mean across normal classes 9.02%; weighted by deduplicated class counts 8.90%.
Blast-only rule on normal cells: 558/7828 = 7.13%.
Normal-cell flag triggers: both 262; abnormal only 197; blast only 296.

### Inventory and deduplication

| Class | Group | Images | Decode failures | Duplicates removed | Deduplicated | Sampled | Scored | Scoring failures |
|---|---|---|---|---|---|---|---|---|
| Lymphocyte | normal | 19368 | 0 | 0 | 19368 | 1500 | 1500 | 0 |
| Monocyte | normal | 7225 | 0 | 3 | 7222 | 1500 | 1500 | 0 |
| Segmented_neutrophil | normal | 17124 | 0 | 0 | 17124 | 1500 | 1500 | 0 |
| Band_neutrophil | normal | 16836 | 0 | 0 | 16836 | 1500 | 1500 | 0 |
| Eosinophil | normal | 3469 | 0 | 0 | 3469 | 1500 | 1500 | 0 |
| Basophil | normal | 328 | 0 | 0 | 328 | 328 | 328 | 0 |
| Erythroblast | separate | 32941 | 0 | 29 | 32912 | 500 | 500 | 0 |
| Proerythroblast | separate | 1233 | 0 | 0 | 1233 | 500 | 500 | 0 |
| Promyelocyte | separate | 1494 | 0 | 0 | 1494 | 500 | 500 | 0 |
| Myelocyte | separate | 6275 | 0 | 0 | 6275 | 500 | 500 | 0 |
| Metamyelocyte | separate | 11344 | 0 | 0 | 11344 | 500 | 500 | 0 |
| Plasma cell | separate | 9656 | 1 | 16 | 9639 | 500 | 500 | 0 |
| Promonocyte | separate | 4914 | 0 | 1105 | 3809 | 500 | 500 | 0 |

### Normal WBC by class

| Class | Flagged/scored | False-flag rate | 95% Wilson CI | Specificity | Correct argmax | Descriptive band |
|---|---|---|---|---|---|---|
| Lymphocyte | 289/1500 | 19.27% | 17.35%–21.34% | 80.73% | 1354/1500 | concerning |
| Monocyte | 349/1500 | 23.27% | 21.20%–25.47% | 76.73% | 917/1500 | concerning |
| Segmented_neutrophil | 3/1500 | 0.20% | 0.07%–0.59% | 99.80% | 1258/1500 | good |
| Band_neutrophil | 4/1500 | 0.27% | 0.10%–0.68% | 99.73% | 1117/1500 | good |
| Eosinophil | 94/1500 | 6.27% | 5.15%–7.61% | 93.73% | 1338/1500 | good |
| Basophil | 16/328 | 4.88% | 3.02%–7.78% | 95.12% | 308/328 | good |

Overall correct argmax classification: 6292/7828 (80.38%).

### Separate stratum (not counted as false flags)

Erythroid precursors, immature granulocytes, plasma cells and promonocytes are excluded from specificity. Many are normal constituents of bone marrow, but Model 2d was expected to flag most of these cell types for review.

**Pooled: 2,539/3,500 = 72.54%** (95% Wilson CI 71.04%–74.00%).

| Class | Flagged/scored | Flag rate | 95% Wilson CI |
|---|---|---|---|
| Erythroblast | 460/500 | 92.00% | 89.29%–94.07% |
| Proerythroblast | 494/500 | 98.80% | 97.41%–99.45% |
| Promyelocyte | 442/500 | 88.40% | 85.30%–90.92% |
| Myelocyte | 382/500 | 76.40% | 72.49%–79.91% |
| Metamyelocyte | 77/500 | 15.40% | 12.50%–18.83% |
| Plasma cell | 363/500 | 72.60% | 68.53%–76.33% |
| Promonocyte | 321/500 | 64.20% | 59.90%–68.28% |

Of the 500 metamyelocytes, 263 (52.6%) were predicted as band neutrophils.

### Predicted classes

The table below shows what the false flags on normal cells were predicted as, and the overall distributions.

| Predicted class | Normal false flags | Share of false flags | All normal cells | All separate-stratum cells |
|---|---|---|---|---|
| neutrophil_segmented | 1 | 0.13% | 1482 | 2 |
| neutrophil_band | 2 | 0.26% | 1221 | 274 |
| lymphocyte | 184 | 24.37% | 1506 | 242 |
| monocyte | 51 | 6.75% | 989 | 258 |
| eosinophil | 9 | 1.19% | 1387 | 12 |
| basophil | 14 | 1.85% | 648 | 146 |
| immature_granulocyte | 179 | 23.71% | 243 | 1103 |
| erythroblast | 18 | 2.38% | 22 | 594 |
| blast | 247 | 32.72% | 247 | 699 |
| reactive_lymphocyte | 50 | 6.62% | 83 | 170 |

Columns for the confusion matrix: Seg N = segmented neutrophil, Band N = band neutrophil, Lymph = lymphocyte, Mono = monocyte, Eos = eosinophil, Baso = basophil, IG = immature granulocyte, Erythro = erythroblast, React L = reactive lymphocyte.

### Confusion matrix

Rows are dataset classes; columns are Model 2d argmax predictions.

| True class | Seg N | Band N | Lymph | Mono | Eos | Baso | IG | Erythro | Blast | React L |
|---|---|---|---|---|---|---|---|---|---|---|
| Lymphocyte | 0 | 0 | 1354 | 11 | 0 | 2 | 1 | 14 | 102 | 16 |
| Monocyte | 1 | 47 | 138 | 917 | 2 | 68 | 146 | 1 | 126 | 54 |
| Segmented_neutrophil | 1258 | 47 | 0 | 9 | 27 | 153 | 3 | 3 | 0 | 0 |
| Band_neutrophil | 220 | 1117 | 2 | 49 | 19 | 82 | 5 | 2 | 0 | 4 |
| Eosinophil | 3 | 6 | 4 | 3 | 1338 | 35 | 87 | 2 | 17 | 5 |
| Basophil | 0 | 4 | 8 | 0 | 1 | 308 | 1 | 0 | 2 | 4 |
| Erythroblast | 0 | 0 | 40 | 3 | 0 | 2 | 1 | 431 | 19 | 4 |
| Proerythroblast | 0 | 0 | 9 | 0 | 0 | 2 | 14 | 7 | 448 | 20 |
| Promyelocyte | 0 | 0 | 0 | 11 | 2 | 39 | 422 | 0 | 25 | 1 |
| Myelocyte | 1 | 9 | 5 | 7 | 2 | 67 | 397 | 1 | 5 | 6 |
| Metamyelocyte | 1 | 263 | 32 | 78 | 4 | 16 | 88 | 2 | 1 | 15 |
| Plasma cell | 0 | 0 | 132 | 12 | 2 | 2 | 10 | 153 | 113 | 76 |
| Promonocyte | 0 | 2 | 24 | 147 | 2 | 18 | 171 | 0 | 88 | 48 |

### Crop and duplicate checks

| Class | Located | Not located | Clamped | Shifted | Padded | Thumbnailed | Near-duplicate pairs in sample |
|---|---|---|---|---|---|---|---|
| Lymphocyte | 1500 | 0 | 1431 | 1489 | 0 | 0 | 1 |
| Monocyte | 1500 | 0 | 1398 | 1465 | 0 | 14 | 33 |
| Segmented_neutrophil | 1500 | 0 | 1276 | 1463 | 0 | 0 | 5 |
| Band_neutrophil | 1500 | 0 | 1359 | 1474 | 0 | 2 | 0 |
| Eosinophil | 1500 | 0 | 1422 | 1454 | 0 | 30 | 21 |
| Basophil | 328 | 0 | 321 | 322 | 0 | 2 | 7 |
| Erythroblast | 500 | 0 | 300 | 435 | 0 | 1 | 0 |
| Proerythroblast | 500 | 0 | 460 | 477 | 0 | 24 | 0 |
| Promyelocyte | 500 | 0 | 490 | 495 | 0 | 38 | 0 |
| Myelocyte | 500 | 0 | 490 | 500 | 0 | 9 | 0 |
| Metamyelocyte | 500 | 0 | 476 | 496 | 0 | 2 | 0 |
| Plasma cell | 500 | 0 | 293 | 352 | 0 | 24 | 0 |
| Promonocyte | 500 | 0 | 305 | 349 | 0 | 8 | 0 |

Exact pixel images shared across classes: 75. Sampled images affected: 17. Cross-class duplicates and near-duplicates were reported only and retained.

Recorded time: downloads 115.7 min; deduplication and sampling 19.1 min; scoring 7.0 min.

### Caveats for the normal-cell test

- These images are **bone marrow, not peripheral blood**. Model 2d was built for peripheral blood smears.
- This was a **seeded sample of up to 1,500 images per normal class** (all 328 basophils) and up to 500 per separate-stratum class. Equal caps do not reproduce the dataset's natural class proportions.
- There are **no patient IDs**. Cells may be correlated within patients or smears, so the cell-level Wilson confidence intervals are too tight.
- The **lymphocyte label does not separate reactive lymphocytes**, which Model 2d is designed to flag.
- The cells with **mature-cell labels come from a mix of leukemia patients** (ALL, AML and APL) **and healthy controls**, and cannot be separated by source patient.
- **75 images appear in more than one class** and were kept, as planned. Seventeen sampled images were affected.
- One plasma-cell image could not be decoded. Within classes, duplicates were removed before sampling, including 1,105 of 4,914 promonocyte images.
- Other blasts, malignant cells, megakaryocytes, and ambiguous or artifact classes were excluded.
- Scanner, stain and laboratory differences are possible. Overlap with training data was not checked. Dataset labels were taken as given.
- The lymphoblast runs used Kaggle CPU. Colab GPU float32 results can differ slightly from CPU results near the cutoffs.

## Data credit

Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0. Paper DOI: [10.1007/s00428-026-04492-4](https://doi.org/10.1007/s00428-026-04492-4).

CytologIA, Groupe Francophone d'Hématologie Cellulaire (GFHC), [DOI 10.60597/9st8-xe88](https://doi.org/10.60597/9st8-xe88).

Only aggregate results are published here.

**For research and education use only — not for diagnosis.**
