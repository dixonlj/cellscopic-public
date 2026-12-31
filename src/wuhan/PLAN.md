# Wuhan ALSNet lymphoblast test of frozen Model 2d: public sanitized copy of the plan

**For research and education use only — not for diagnosis.**

This is a sanitized public copy. The SHA-256 **373f7a3f4d69ef5f5bbd41240719fa8ff959ba2c6758e1555a064f69207229c4** is the hash of the original frozen document, written before any scoring.


Written Thu Dec 31 2026, 12:58 PM ET, **before any Wuhan image was downloaded, opened or scored**.
Scope: Lymphoblast.zip only, Kaggle CPU only, no GPU, no training.
Language: Python, because the locked 2d crop, stain and scoring code is Python and is reused unchanged.
Credit: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0.

## 0. Question
On the Wuhan ALSNet bone-marrow lymphoblast crops, what share does frozen Model 2d flag with its locked review-queue rule?

## 1. Data
- Zenodo record 16901779, file **Lymphoblast.zip** only (1,634,938,224 bytes, md5 062f8379d3ceb26d21d585253ee11d7f, read from the record API at 12:56 PM ET). No other file from the record is downloaded.
- Download inside the Kaggle kernel, with retries (up to 8 attempts, exponential backoff, Retry-After honoured). The kernel re-reads the record API, checks that the md5 there still equals the md5 above, and verifies the downloaded file's size and md5. A mismatch stops the run.
- Wright–Giemsa bone marrow single-cell PNG crops, 300–800 px, three platforms (Olympus BX51 manual, Deepcyto, DCS-1600), 100× oil.
- Every image file in the zip (png/jpg/jpeg/tif/tiff/bmp, excluding macOS __MACOSX entries) is scored. Non-image files are counted and listed by extension only.

## 2. Frozen pipeline (nothing retuned)
- Model 2d: fully fine-tuned DinoBloom-B, 10 classes. Checkpoint cellscopic_phase2d_dinobloom_b.pth, sha256 ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240. The kernel asserts the hash.
- Code: lib_2d.py embedded unchanged (original sha256 1e3c4eaebb1a537638b99cd44c96016a2dd603b77969db87cae899960bcb29c3).
- Locked flag rule (primary): flag if **P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135**, P(abnormal) = IG + erythroblast + blast + reactive lymphocyte.
- Blast-only rule (secondary): P(blast) ≥ 0.135.

## 3. Preprocessing decision for the larger crops (fixed now, before any image is seen)
**Use the locked 2d path unchanged, including its automatic locate-and-crop.** In order:
1. `open_rgb_bytes`: decode, convert to RGB; if the longest side is over 700 px, thumbnail to fit 600×600 (part of the locked phase2d path).
2. `cell_centered_crop`: `locate_cell`, square of side 2 × radius × 1.35 around the located cell, reflect padding at edges, resize to 256. If no cell is located, a centered square of 0.92 × the shorter side (the locked fallback).
3. JPEG quality 92 round trip.
4. Reinhard stain normalization to the 2d training stain reference.
5. Resize 224 + CenterCrop, ImageNet normalization.

Why not a plain center crop: the locked path is what produced every earlier 2d number, including earlier lymphoblast recalls this test is compared with. These are single-cell crops, which is what `locate_cell` was built for, and the crops are larger (300–800 px) with unknown framing, so a center crop of the whole image could include a lot of background or neighbours and would change the cell's scale relative to training. Keeping the locked path keeps the result comparable. A plain center crop is **not** run, even as a sensitivity check, so there is no second look to choose from.

## 4. Label-blind sanity check (runs before scoring, in the same kernel)
- 12 images chosen by a fixed rule with no model output: sort all image members by full path; take 12 indices evenly spaced from first to last (round(i × (N−1) / 11), i = 0..11).
- Record for each: size, mode, format, whether the >700 px thumbnail applied, locate_cell success, crop side before resize, reflect padding.
- Contact sheet: originals (top) and locked 2d crops (bottom). Framing check only. The sheet is not published.
- Automatic stop rules (the kernel stops before scoring if any trips):
  1. locate_cell fails on more than 2 of 12;
  2. reflect padding on more than 6 of 12;
  3. more than 2 of 12 are not readable as images, or the median longest side is outside 250–900 px.
- Visual stop rule (checked by me on the contact sheet): if the locked crop clearly cuts off the cell or centers on background or a neighbour in more than 2 of 12, scoring is not accepted; stop and report. Because the kernel continues to scoring on its own when the automatic rules pass, any scores produced before a visual failure is found are discarded unanalyzed and reported as discarded.

## 5. Primary measure
**Per-cell sensitivity for lymphoblasts** = share of scored lymphoblast images flagged by the locked rule, with a 95% CI.
- Every image in Lymphoblast.zip is treated as a lymphoblast (folder label).
- Denominator: all images successfully scored. Failed reads are counted and reported.
- **Clustering:** decided from the zip's paths only, before scoring, by this fixed rule: a patient ID exists if a folder level or filename token repeats across images in a way that groups them (for example a folder per patient/case/slide, or a shared filename prefix separated by "_" or "-"). If patient IDs exist: patient-cluster bootstrap, resample patients with replacement, 10,000 replicates, seed 20261231, percentile 95% CI. The Wilson cell-level CI is also reported. If no patient IDs exist: Wilson cell-level 95% CI only, reported as **cell-level only** and probably too narrow.
- The kernel writes per-image rows (path, probabilities, flag, blast call, argmax, crop info) to its private output for this analysis. They stay private.

## 6. Pass bar (fixed now)
No earlier Cellscopic plan set a pass bar for lymphoblast sensitivity. Earlier frozen-2d lymphoblast flag recalls: CytologIA LyB 94.6% (4,092/4,327, cell-level), CytologIA lymphoblast sample 95.7%, KU blasts (not lymphoblast-specific) 96.5%, and a restricted-dataset result [redacted].
**Pass: sensitivity ≥ 0.90 and lower 95% CI bound > 0.85.**
**Partial: sensitivity ≥ 0.80 but the pass conditions are not both met.**
**Fail: sensitivity < 0.80.**
Rationale: 0.90 is just under the ~95% 2d reached on peripheral-blood lymphoblasts it handled well, allowing for the move to bone marrow and new scanners. Below 0.80 would be closer to a lower earlier result on harder images and would count as a weakness. This is a research judgment bar, not a clinical threshold.

## 7. Secondary measures (descriptive, no bar)
1. Blast-only sensitivity: share with P(blast) ≥ 0.135, with CI by the same clustering rule.
2. Predicted-class (argmax) distribution over all lymphoblasts, and separately over the missed (unflagged) lymphoblasts, to see where misses go.
3. Per-scanner breakdown of primary and blast-only sensitivity, only if folder names or filenames identify the scanner/platform; otherwise reported as not available.
4. Crop statistics over all images: locate failures, reflect padding, thumbnail applied, size range.
5. Distribution of P(blast) (percentiles).

## 8. Limits (stated up front)
- **Bone marrow, not peripheral blood.** 2d was trained and evaluated on blood smears; marrow has different background cells and maturation stages.
- **Lymphoblasts only**, so no specificity, no false-flag rate, and no precision.
- **No confusion matrix against other classes**: only one true class is scored.
- Scanner, stain and lab differ from 2d's training sources; overlap with training data is not checked.
- Without patient IDs, cell-level CIs are probably too narrow.

## 9. Compute
- One Kaggle CPU kernel, GPU and TPU off, internet on (for the Zenodo download). No GPU.

## 10. Single look
Analysis runs once after scoring completes. Any change after seeing scores is a dated amendment, with original and corrected numbers both reported.

**For research and education use only — not for diagnosis.**
