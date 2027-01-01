**For research and education use only — not for diagnosis.**

# AMENDMENT 2 to the Wuhan ALSNet lymphoblast plan (public sanitized copy)

This is a sanitized public copy. The SHA-256 **f6df8b66b84ddcadd31dd48fdf770bd955ce83491d21c92d9552b7e8d889faa2** is the hash of the original frozen document, written before any locked-crop scoring. Historical statements about publication and earlier defaults are retained as written.

Written Thu Dec 31 2026, 03:17 PM ET, **before any Wuhan image is scored with the locked crop**.
The whole-image result from kernel v3 (Amendment 1, [results/wuhan.md](../../results/wuhan.md)) was already known when this amendment was written: sensitivity 13,246/13,494 = 98.16%, blast-only 13,221/13,494 = 97.98%. Kernel v1 stopped at its sanity gate and scored no images.
Decided at 3:15 PM ET Dec 31 2026: rerun the test with Model 2d's real deployed pipeline.
Still Kaggle CPU only, private kernel, no GPU, no training.
Amends PLAN.md (sha256 373f7a3f4d69ef5f5bbd41240719fa8ff959ba2c6758e1555a064f69207229c4) and AMENDMENT_1.md (sha256 9227212d9908c3d0deb090bfe7de655be2077ca1649ea8f7fa6244dd7548ba03). Everything not changed here stays as in those documents.

## Change 1: restore the locked crop
Use the exact v1 model path from PLAN.md section 3, instead of the whole-image path of Amendment 1:
1. `open_rgb_bytes`: decode, convert to RGB; thumbnail to fit 600×600 only if the longest side is over 700 px.
2. `L.cell_centered_crop_info(im)`: locked automatic locate-and-crop, with the locked fallback if no cell is located. Record `located`, `crop_side_before_resize` and `reflect_padded` for each image.
3. JPEG quality 92 round trip: `L.jpeg92(crop)`.
4. Reinhard stain normalization to the 2d training stain reference.
5. Resize 224 + CenterCrop, ImageNet normalization.
6. Model 2d checkpoint ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240 and locked cutoffs: flag if P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135; blast-only P(blast) ≥ 0.135. P(abnormal) = IG + erythroblast + blast + reactive lymphocyte.
Nothing is retuned.

## Deduplication (unchanged)
Keep the Amendment 1 deduplication exactly as run in kernel v3. All images, including duplicates, are scored; the primary analysis uses the deduplicated set.

## Change 2: sanity check
- Same 12 images as before, label-blind. Contact sheet: originals (top) and locked 2d crops (bottom).
- The reflect-padding stop rule (more than 6 of 12) is **waived for this run only** and padding is reported instead. In v1 the locked crop reflect-padded 12 of 12 sanity images: the crop windows were larger than these small single-cell images, so the crops held mirrored copies of the cell. This rerun uses the real pipeline.
- Stop rules kept: more than 2 of 12 unreadable, or median longest side outside 250–900 px.
- Locate failures (originally a stop if more than 2 of 12) and the visual findings on the contact sheet are also reported as caveats for this run, without stopping or discarding the scores. If a cell is not located, the locked fallback crop is used.

## Measures and pass bar
- Primary: per-cell sensitivity for lymphoblasts under the locked rule, cell-level Wilson 95% CI (no patient IDs). Denominator: successfully scored images; failed images counted and reported.
- **Pass: sensitivity ≥ 0.90 and lower 95% CI bound > 0.85. Partial: sensitivity ≥ 0.80 but the pass conditions are not both met. Fail: sensitivity < 0.80.**
- Secondary (descriptive): blast-only sensitivity with CI; predicted-class (argmax) distribution overall and over missed cells; per-scanner breakdown only if available; crop statistics (locate failures, reflect padding, thumbnails, size range); P(blast) percentiles; all images including duplicates; near-duplicate bounds as in [results/wuhan.md](../../results/wuhan.md).
- Additional secondary: padded count and located/not-located count.
- Comparison with the v3 whole-image result: both results and the difference in percentage points for primary and blast-only sensitivity; per-image agreement of the primary flag (both flagged, only v3 flagged, only locked-crop run flagged, neither) on images scored in both runs.

## Analysis
Analyze once after scoring completes. Report both the whole-image and the locked-crop results; neither replaces the other. Everything stays private.

## Limits
- Bone marrow, not peripheral blood.
- No patient IDs, so cell-level CIs are probably too narrow.
- Lymphoblasts only, so no specificity, false-flag rate, precision, or confusion matrix against other classes.
- Reflect padding can mirror the cell and neighbouring cells into the crop.
- Overlap with Model 2d's training data is not checked.

Credit: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0.

**For research and education use only — not for diagnosis.**
