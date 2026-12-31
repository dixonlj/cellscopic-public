# AMENDMENT 1 to the Wuhan ALSNet lymphoblast plan (public sanitized copy)

**For research and education use only — not for diagnosis.**

This is a sanitized public copy. The SHA-256 **9227212d9908c3d0deb090bfe7de655be2077ca1649ea8f7fa6244dd7548ba03** is the hash of the original frozen document, written before any scoring.


Dated Thu Dec 31 2026, about 1:20 PM ET, **before any Wuhan image has been scored**. No Wuhan score exists yet: kernel v1 stopped at the sanity gate.
Decided at 1:17 PM ET Dec 31 2026: use each image as-is and remove duplicates, then score. Still Kaggle CPU only, no GPU, no training.
Amends PLAN.md (sha256 373f7a3f4d69ef5f5bbd41240719fa8ff959ba2c6758e1555a064f69207229c4). Everything not changed here stays as in the plan.

## Why
Kernel v1 downloaded and verified Lymphoblast.zip (md5 062f8379d3ceb26d21d585253ee11d7f) and ran the 12-image label-blind sanity check. The locked locate-and-crop used reflect padding on **12 of 12** images, which tripped the plan's stop rule (padding on more than 6 of 12). The crop windows (side 380–763) were larger than the source images (about 334–522 px), so the crops held mirrored copies of the cell and neighbouring cells. The kernel stopped before scoring.

## Change 1: preprocessing (the only model-path change)
In one line: the locked locate-and-crop is skipped and each image is used whole; JPEG q92, stain normalization, Resize 224 + CenterCrop, the model and the cutoffs are unchanged.
New path, in order:
1. `open_rgb_bytes` unchanged: decode, convert to RGB; thumbnail to fit 600×600 only if the longest side is over 700 px (locked decode step).
2. **Skipped:** `cell_centered_crop` (locate_cell, margin 1.35, reflect pad, resize to 256). The whole image is passed on.
3. JPEG quality 92 round trip (`jpeg92`), **kept**. It is part of the locked path applied to every input after cropping in earlier 2d runs, not a property of the crop itself.
4. Reinhard stain normalization to the 2d training stain reference, unchanged.
5. Resize 224 + CenterCrop, ImageNet normalization, unchanged.
6. Model 2d checkpoint ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240 and cutoffs (flag if P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135; blast-only P(blast) ≥ 0.135), unchanged.
Label: **preprocessing change; not strictly comparable with earlier 2d numbers**, which used the locate-and-crop.

## Change 2: deduplication (inside the kernel, before scoring)
- Exact duplicates: SHA-256 of the decoded RGB pixel array (plus width and height). Same hash = same group.
- Same-number JPG/PNG pairs: files whose names match `Lymphoblast_(N).jpg` and `Lymphoblast_(N).png`. They are duplicates if their pixels are identical, or if the normalized cross-correlation (NCC) of their grayscale images, both resized to 64×64, is **≥ 0.98**. Pairs below 0.98 stay as separate images and are counted.
- Groups are merged across both rules (union). **Keep one image per group, preferring PNG**, then the first name in sorted order.
- Near-duplicates across different numbers: 64-bit dHash and pHash on each kept image; a pair of kept images with different numbers is a near-duplicate candidate if either hash differs by ≤ 6 bits, confirmed if NCC on 64×64 grayscale is ≥ 0.98. Report counts only. Near-duplicates across numbers are **reported but not removed**, because removing them would need a judgment about which is the "original".
- Files whose names do not match the `Lymphoblast_(N)` pattern are counted and reported.
- All images, including duplicates, are scored, so the sensitivity analysis that includes duplicates needs no second pass. The primary analysis uses the deduplicated set.

## Change 3: sanity check on the new path
- Same 12 images as v1 (same fixed rule on the sorted full list of 13,494 files), label-blind.
- Contact sheet: original (top) and the image as passed to JPEG q92 and the stain step (bottom), i.e. the whole image.
- Stop rules: more than 2 of 12 unreadable, or median longest side outside 250–900 px. The padding rule no longer applies because no crop is made. Visual rule: stop if the whole image does not show the labelled cell as its main content in more than 2 of 12.

## Unchanged
- Primary measure: per-cell sensitivity for lymphoblasts under the locked rule, 95% CI.
- Pass bar: **sensitivity ≥ 0.90 and lower 95% CI bound > 0.85; partial if sensitivity ≥ 0.80; fail if < 0.80.**
- No patient IDs exist in the paths (v1 inventory), so the CI is the cell-level Wilson interval, stated as cell-level only and probably too narrow.
- Secondary: blast-only rule, predicted-class distribution overall and for missed cells, crop/size stats. Per-scanner breakdown only if a scanner is identifiable; v1 found none.
- Sensitivity analysis: the same measures on all images, duplicates included.
- Limits: bone marrow, not blood; lymphoblasts only, so no specificity; no confusion matrix against other classes.

Credit: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0.

**For research and education use only — not for diagnosis.**
