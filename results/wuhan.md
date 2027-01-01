**For research and education use only — not for diagnosis.**

# Wuhan ALSNet lymphoblast test of frozen Model 2d — RESULTS (aggregate only)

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
- **All test cells were lymphoblasts, so specificity is untested.** This page reports no false-flag rate or precision. A run on the dataset's normal marrow cells is in progress (as of January 1, 2027).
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

## Data credit

Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0. Paper DOI: [10.1007/s00428-026-04492-4](https://doi.org/10.1007/s00428-026-04492-4).

CytologIA, Groupe Francophone d'Hématologie Cellulaire (GFHC), [DOI 10.60597/9st8-xe88](https://doi.org/10.60597/9st8-xe88).

Only aggregate results are published here.

**For research and education use only — not for diagnosis.**
