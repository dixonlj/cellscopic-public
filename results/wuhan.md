**For research and education use only — not for diagnosis.**

# Wuhan ALSNet lymphoblast test of frozen Model 2d — RESULTS (aggregate only)

Data: Lymphoblast.zip only, from Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0. The downloaded file (1,634,938,224 bytes) matched the published md5 062f8379d3ceb26d21d585253ee11d7f.

- PLAN.md sha256: `373f7a3f4d69ef5f5bbd41240719fa8ff959ba2c6758e1555a064f69207229c4`
- AMENDMENT_1.md sha256: `9227212d9908c3d0deb090bfe7de655be2077ca1649ea8f7fa6244dd7548ba03`

Both documents were written and hashed before any Wuhan image was scored: the plan before the first download, and Amendment 1 after the first label-blind sanity check, which stopped the run before scoring. Sanitized copies are in [src/wuhan/](../src/wuhan/README.md). Model 2d checkpoint sha256 ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240 was verified in the kernel. No training and no GPU.

**Preprocessing change:** the first sanity check tripped because the locked locate-and-crop used reflect padding on 12 of 12 images. Under Amendment 1, each image was used whole, followed by the unchanged JPEG q92, Reinhard stain normalization, Resize 224, CenterCrop, model and cutoffs. **These results are not strictly comparable with earlier 2d numbers.** The repeated 12-image label-blind sanity check passed: all 12 were readable, and the contact sheet showed each whole image with its mirror padding gone.

Run: Kaggle CPU only. Total runtime 93.5 minutes, of which scoring took 88.8 minutes. Images: 13,494; scored: 13,494; **failed: 0**.

## Deduplication
- Exact pixel duplicate groups: 0.
- Same-number JPG/PNG pairs: 6,551. None had identical pixels or grayscale NCC ≥ 0.98 (median NCC 0.240). The remaining 392 images were JPG only.
- Removed: 0. Kept: all 13,494 (6,943 JPG, 6,551 PNG).
- Near-duplicates across different numbers: 92 hash candidates, 30 confirmed pairs involving 60 distinct images. These were kept in the primary analysis, as planned.

## Primary endpoint
Flag if P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135, where P(abnormal) = immature granulocyte + erythroblast + blast + reactive lymphocyte.

**Sensitivity: 13,246 / 13,494 = 98.16%, cell-level Wilson 95% CI 97.92%–98.38%.**

Bar fixed in advance: Pass if sensitivity ≥ 0.90 and lower 95% CI > 0.85; Partial if sensitivity ≥ 0.80; Fail otherwise. **Verdict: Pass.**

## Secondary measures (descriptive)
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

## Near-duplicate sensitivity check: bounds only
The kernel saved the number of confirmed near-duplicate pairs but not which images formed them. The exact result after dropping one image from each pair therefore cannot be calculated from these outputs.

Instead, these are **worst-case bounds for removing any 30 images**, leaving 13,464:
- Lower bound (all 30 removed images were flagged): 13,216 / 13,464 = **98.16%**, Wilson 95% CI 97.92%–98.37%.
- Upper bound (all 30 removed images were missed): 13,246 / 13,464 = **98.38%**, Wilson 95% CI 98.15%–98.58%.
- Blast-only bounds: 97.97% to 98.20%.

Every value within these bounds meets the pass bar.

## Caveats
- The whole image was used instead of the locked locate-and-crop, so these results are not comparable with earlier 2d numbers.
- The images are bone marrow, not blood.
- There are no patient IDs, so clustering is not possible. The confidence intervals are cell-level and probably too narrow, because cells from the same patient are correlated.
- The set holds only lymphoblasts, so there is no specificity, false-flag rate or precision, and no confusion matrix against other classes. Model 2d predicted blast for 12,724 of 13,494 images (94.29%), so it may over-call blasts on bone marrow.
- Overlap with Model 2d's training data was not checked.

## Data credit

Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0. Paper DOI: [10.1007/s00428-026-04492-4](https://doi.org/10.1007/s00428-026-04492-4).

Only aggregate results are published here.

**For research and education use only — not for diagnosis.**
