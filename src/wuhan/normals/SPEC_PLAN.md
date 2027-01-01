**For research and education use only — not for diagnosis.**

# Wuhan ALSNet normal-cell false-flag test of frozen Model 2d: public sanitized copy of the plan

This is a sanitized public copy. The SHA-256 **6865763a5d139b09a888b9c19eca71ebfac22d20e9f6df94721ad53c0841b793** is the hash of the original frozen document, written before any image in this normal-cell test was scored. Historical statements are retained as written.

Written January 1, 2027 at 11:53 AM ET, before any image from these classes was downloaded, opened or scored. Only Lymphoblast.zip has been used previously. This plan is hashed (SPEC_PLAN_HASH.txt) before launch.
Context: the next step proposed on Jan 1, 2027 was the Wuhan normal-cell test with the new default crop, on Kaggle CPU only.
Language: Python, because the existing Model 2d preprocessing and scoring code is Python and is reused unchanged.
Credit: Guangqi Wang et al., ALSNet dataset, Zenodo 16901779 (doi 10.5281/zenodo.16901779), CC BY-SA 4.0; paper doi 10.1007/s00428-026-04492-4.

## 1. Data and class mapping
Zenodo record 16901779 metadata was read on Jan 1, 2027: access open, license cc-by-sa-4.0, 24 archives, 35,696,943,762 bytes. The archive is the reference label for every image in it.

| Archive | Bytes | GB | MD5 | Assignment |
|---|---:|---:|---|---|
| Band_neutrophil.zip | 3,828,804,682 | 3.829 | `049828b76c982f8a6808dd82a3114eed` | Normal WBC — Band_neutrophil |
| Basophil.zip | 72,478,289 | 0.072 | `f7f7dde126cca8fcd8d34d3bfe8d3915` | Normal WBC — Basophil |
| Eosinophil.zip | 927,303,100 | 0.927 | `b0bab10ba26fb0d1543e70296036ef82` | Normal WBC — Eosinophil |
| Erythroblast_1.zip | 2,518,339,716 | 2.518 | `b55cbf244123512ef8bc72a39be28f6d` | Separate stratum — Erythroblast |
| Erythroblast_2.zip | 1,987,013,328 | 1.987 | `81106267a72c1ff7145dcf80df44f199` | Separate stratum — Erythroblast |
| Faggot_cell.zip | 1,254,610,525 | 1.255 | `6aa0c263eb4d5dd3d8e8daebe487ab7f` | Excluded — Malignant APL cells. |
| Lymphoblast.zip | 1,634,938,224 | 1.635 | `062f8379d3ceb26d21d585253ee11d7f` | Excluded — Blast; previously tested for sensitivity. |
| Lymphocyte.zip | 2,568,357,033 | 2.568 | `524a22a50f5269f74160fb69a0715e68` | Normal WBC — Lymphocyte |
| Megakaryoblast.zip | 377,380,000 | 0.377 | `518b6fcdefe02c36b3e7d9fea6607840` | Excluded — Blast. |
| Megakaryocyte.zip | 3,819,306,346 | 3.819 | `7d04e38886b714a448c54f685593ddda` | Excluded — Marrow platelet precursor, not a mature white blood cell. |
| Metamyelocyte.zip | 2,471,236,227 | 2.471 | `b45088c262a7773931cde555707e2d32` | Separate stratum — Metamyelocyte |
| Monoblast.zip | 957,669,423 | 0.958 | `c28ec3e5b3c0c39a461b53ac6554839f` | Excluded — Blast. |
| Monocyte.zip | 1,881,373,975 | 1.881 | `5c3086aaf6ef0a59e0575d8e8735aa23` | Normal WBC — Monocyte |
| Myeloblast.zip | 2,028,511,078 | 2.029 | `d2a24b42d308755e5cc022933177b66a` | Excluded — Blast. |
| Myelocyte.zip | 1,973,470,545 | 1.973 | `b25d13088b62504648705d6273528706` | Separate stratum — Myelocyte |
| Other cells.zip | 268,975,515 | 0.269 | `c4a842bf351e92c2ba94c9909a9ea0be` | Excluded — Heterogeneous class with no defined normal-WBC label. |
| Plasma cell.zip | 1,266,765,200 | 1.267 | `14c8db8d8bcf5cd8b7035b4d6e75af99` | Separate stratum — Plasma cell |
| Proerythroblast.zip | 314,111,694 | 0.314 | `50d01cc1c77dfc6d014433c68b1b3ce1` | Separate stratum — Proerythroblast |
| Promonocyte.zip | 585,877,621 | 0.586 | `3954971fa782d2fcf8171dd44b3604e2` | Separate stratum — Promonocyte |
| Promyelocyte.zip | 575,383,437 | 0.575 | `420bb4c757d127408a0372c6d62ee312` | Separate stratum — Promyelocyte |
| Segmented_neutrophil_1.zip | 1,843,785,265 | 1.844 | `5621326d9b481e56a7818f7af2d4e80c` | Normal WBC — Segmented_neutrophil |
| Segmented_neutrophil_2.zip | 1,948,852,145 | 1.949 | `4b99ad8a414fbfcd556f2003113e45d8` | Normal WBC — Segmented_neutrophil |
| Smudge_cell.zip | 381,617,170 | 0.382 | `63996d0e1ac92ecba04c6c547059274e` | Excluded — Smear artifact. |
| Unidentified_cell.zip | 210,783,224 | 0.211 | `9ba091da440da7b52cf521837f4a865a` | Excluded — Unknown cell identity. |

**Normal WBC (primary set):** Lymphocyte, Monocyte, Segmented_neutrophil (parts 1 and 2), Band_neutrophil, Eosinophil and Basophil. These correspond to Model 2d's six normal classes and should not be flagged. A flagged cell here is a false flag.

**Separate stratum:** Erythroblast, Proerythroblast, Promyelocyte, Myelocyte, Metamyelocyte, Plasma cell, Promonocyte. Erythroblasts, proerythroblasts, immature granulocytes, plasma cells and promonocytes are expected to be flagged by Model 2d for review. Many are normal constituents of bone marrow. Their flag rate is reported separately and is not counted as false flags.

**Excluded from specificity and not downloaded:** other and previously tested blasts (Lymphoblast, Myeloblast, Monoblast, Megakaryoblast), malignant cells (Faggot_cell), non-WBC Megakaryocyte, and ambiguous or artifact classes (Other cells, Smudge_cell, Unidentified_cell).

Only the selected 15 archives (24.763 GB) are downloaded, inside the Kaggle kernel. The kernel re-reads the Zenodo record, checks the license and each archive's size and MD5 against this plan, and verifies each downloaded archive's size and MD5. Downloads retry up to 8 times with backoff, honoring Retry-After, as before. An archive that cannot be verified stops the run; it is never scored.
Every image file (png/jpg/jpeg/tif/tiff/bmp) is considered, excluding __MACOSX entries and hidden files, as before. Other files are counted by extension.

## 2. Frozen model and preprocessing
- Model 2d checkpoint SHA-256 `ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240`. The run verifies the hash.
- Use the Model 2d library (published as [src/crop/lib_2d.py](../../crop/lib_2d.py)) unchanged, SHA-256 `8b1581284863d1cd47eb4f2539612bf6ac151f689ab62d7c7e655625217fe565`, with its default clamped crop, per [DECISION_clamped_default.md](../../crop/DECISION_clamped_default.md) (SHA-256 `c2f9e46d5d62907a9585edc4996d60e9446f1193c6787fb083689e8de79e90a6`).
- Path: decode and convert to RGB; if longest side >700 px, thumbnail to 600×600; default clamped cell-centered crop to 256 (locked fallback if no cell is located); JPEG quality 92; Reinhard stain normalization; Resize 224 + CenterCrop; ImageNet normalization. Batch size 16, as before.
- Flag if **P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135**, where P(abnormal) = IG + erythroblast + blast + reactive lymphocyte.
- **No thresholds or other changes after seeing the data.** No training, tuning, or alternative crops.

## 3. Deduplication
Within each class, including both archive parts when a class is split, apply Amendment 1 ([AMENDMENT_1.md](../AMENDMENT_1.md), SHA-256 `9227212d9908c3d0deb090bfe7de655be2077ca1649ea8f7fa6244dd7548ba03`):
- Exact duplicates: SHA-256 of the decoded RGB pixel array plus width and height.
- Same-number JPG/PNG pairs: merge if pixels are identical or normalized cross-correlation of 64×64 grayscale images is ≥0.98. Generalize the previous `Lymphoblast_(N)` pattern to the other classes: files in the same archive and same directory pair when their basenames end in the same number, using `prefix_(N)`, `prefix(N)`, `prefix_N`, `prefix-N`, `prefix N`, or a bare number `N`, with extensions .jpg/.jpeg/.png. Prefixes are compared case-insensitively. Separate archive parts are not paired with each other by filename number. JPEG is treated as JPG.
- Merge groups across both rules. Keep one image per group, preferring PNG, then the first archive in the order listed above, then the first full path in sorted order.
- Near-duplicates across different numbers: 64-bit dHash and pHash; either differing by ≤6 bits, confirmed by NCC ≥0.98. For computational reasons, report this check on the sampled kept images of each class. Near-duplicates are reported only, not removed.
- Exact pixel duplicates shared by different classes are counted and reported across all decoded images, but not removed.
- Deduplication happens before sampling. Unlike the earlier lymphoblast runs, only the sampled kept images are scored, to save CPU time. No all-images-including-duplicates score is produced.

## 4. Sampling and runtime estimate
The previous clamped run scored 13,494 lymphoblast images (1.635 GB) in 102.2 minutes, about 0.454 s/image; download took 4.8 minutes and deduplication 2.7 minutes. Scaling by archive size, the selected archives hold roughly 204,000 images, about 26 hours of scoring, well over the ~6 hour limit.
Therefore fix the following samples now:
- **Normal WBC:** up to **1,500** deduplicated images per class (6 classes, at most 9,000).
- **Separate stratum:** up to **500** deduplicated images per class (7 classes, at most 3,500).
- If a class has fewer images, use all of its deduplicated images.
- Sort kept images by archive order and full path. For each class, seed NumPy's default_rng with the first 8 bytes (big-endian, unsigned) of SHA-256 of the UTF-8 string `20270101:<class>`. Draw indices with `rng.choice(len, size=n, replace=False)` and score them in sorted order.
- Failed or unreadable sampled images are counted and are not replaced. Sample sizes will not be changed after seeing results.
- Estimated runtime: at most 12,500 × 0.454 s ≈ 1.6 h scoring, plus about 1.2–2.0 h downloading and 0.6–1.5 h deduplicating; roughly 3.5–5 h total, under the ~12 h Kaggle timeout.

## 5. Label-blind sanity check
For each class, before scoring, take up to 12 evenly spaced sampled images. If more than 2 are unreadable, or the median longest side is outside 250–900 px, do not score that class; record the stop and continue with the remaining classes. Locate failures are reported as caveats and use the locked fallback. No contact sheets are created.

## 6. Measures
- **Primary:** false-flag rate on normal WBC = number of flagged normal WBC / number of successfully scored sampled normal WBC, with a two-sided **95% Wilson confidence interval**. **Specificity = 1 − false-flag rate**, with CI [1 − upper, 1 − lower].
- The sampled primary rate pools classes that are sampled equally (apart from smaller classes). Secondary, also fixed now: the unweighted mean of the six normal-class false-flag rates, and a population-weighted rate in which each class's rate is weighted by its number of deduplicated images. These secondary estimates are descriptive.
- **Per class:** image count, decode failures, duplicates removed, deduplicated count, sampled count, scored count, flag count and rate with Wilson CI, and for normal classes specificity.
- **Predicted-class distribution:** argmax over all 10 Model 2d classes, for each true class and for each stratum (a confusion matrix), and separately for flagged normal cells. Also report correct argmax classifications for normal classes.
- **Secondary:** blast-only rate (P(blast) ≥ 0.135); overlap of the abnormal and blast triggers among flagged cells; crop statistics (located, clamped, shifted, padded, thumbnailed).
- **Separate stratum:** pooled flag rate with Wilson CI, per-class rates, and predicted-class distribution. Not included in specificity.
- Denominators are successfully scored images. Decoding and scoring failures are counted.
- **Descriptive bands, not pass/fail:** false-flag rate ≤10% = good; >10% and ≤25% = concerning; >25% = poor. Apply to the primary point estimate, and descriptively to each normal class. Do not apply these false-flag bands to the separate stratum.

## 7. Limits
- **No patient IDs** are available in the previously used archive, and none are expected here. Wilson intervals treat cells as independent and are therefore **too tight**. If the new archives' paths reveal an identifier, record that observation; the primary analysis remains the predeclared Wilson interval.
- **Bone marrow, not peripheral blood.** Model 2d was built for peripheral blood smears.
- The dataset includes marrow from patients with ALL, AML and APL as well as healthy controls. Cells labeled as mature normal types cannot be separated by source patient.
- The Lymphocyte class may contain reactive lymphocytes; the dataset does not separate them.
- Equal-capped sampling does not reproduce the dataset's natural class proportions.
- Scanner, stain and laboratory differences; overlap with Model 2d training data is not checked.
- Dataset labels are taken as given.

## 8. Compute, privacy and analysis
- A new Kaggle kernel, GPU and TPU off, internet on for the download.
- Check running sessions before launch; wait if 5 CPU slots are occupied. Never stop or modify other kernels.
- Process one class at a time. Only the kernel's own temporary downloaded archives are removed after that class is processed, to limit disk use.
- The kernel saves aggregate outputs only. Keep everything private. Do not touch the public repository.
- Analyze once after the run completes.

Credit: Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0.

**For research and education use only — not for diagnosis.**
