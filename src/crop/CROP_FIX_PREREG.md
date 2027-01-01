**For research and education use only — not for diagnosis.**

# Crop fix for Model 2d on small pre-cut single-cell images: PRE-REGISTRATION (public sanitized copy)

This is a sanitized public copy. The SHA-256 **81757c3afb7c78cba0f202061519eeac4031d5b30e7701022b0205c0e58ef814** is the hash of the original frozen document, written before any clamped-crop scoring. Historical statements about publication and earlier defaults are retained as written.

Written Thu Dec 31 2026, about 3:30 PM ET, **before any image was scored with the new crop**.
Requested at 3:23 PM ET Dec 31 2026. Clarified at 3:24 PM ET: the fix is for small pre-cut single-cell images.
Language: Python, because the locked 2d crop and scoring code is Python and is reused.

## 1. Problem
Model 2d's locked automatic crop (`cell_centered_crop`: locate_cell, side = 1.35 × the cell size, reflect pad, resize 256) reflect-pads whenever the crop window is bigger than the image or runs past its edge. On the Wuhan lymphoblasts this happened in 12 of 12 sanity images, so the crops held mirrored copies of the cell.

## 2. The fix: `cell_centered_crop_clamped`, the single-cell-image mode
- The clamped crop is the **single-cell-image mode**, for small pre-cut single-cell images.
- **The locked crop stays the default for whole smear fields.**
- The single-cell-image mode only differs from the locked crop when the locked window would need padding (including when it is bigger than the image). When the locked window lies fully inside the image, the two crops are byte-identical, so smear-field crops that did not need padding stay byte-identical.

Exact rule:
1. Decode as the locked path does (`open_rgb_bytes`: RGB; thumbnail to fit 600×600 only if the longest side is over 700 px).
2. Compute the window exactly as the locked crop does: `locate_cell`; side = int(max(2 × radius × 1.35, 32)); window centred on the located cell with the same rounding.
3. If the side is bigger than the image's shorter side, cap the side at the shorter side.
4. Shift the window so it stays fully inside the image, as close to centred on the located cell as possible (clamp each top-left coordinate to [0, dimension − side]).
5. Never pad. Resize to 256 as before (bilinear).
6. If the cell isn't located, fall back exactly the way the locked crop does (centred square of side int(0.92 × shorter side)), which is already inside the image, so no padding is involved.
7. Everything after the crop is unchanged: JPEG q92, Reinhard stain normalization to the 2d training reference, Resize 224 + CenterCrop, checkpoint sha256 ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240, cutoffs flag if P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135 (P(abnormal) = IG + erythroblast + blast + reactive lymphocyte); blast-only P(blast) ≥ 0.135.

Code diff against lib_2d.py (sha256 1e3c4eaebb1a537638b99cd44c96016a2dd603b77969db87cae899960bcb29c3). The new function is appended; nothing in the locked code changes:

```diff
--- lib_2d.py (locked)	2026-12-29 15:33:20.280829148 -0500
+++ lib_2d.py + cell_centered_crop_clamped	2026-12-31 15:25:43.125677408 -0500
@@ -105,3 +105,38 @@
 def flag_rule(P):
     pab = P[:, ABN].sum(1); pb = P[:, BLAST]
     return (pab >= ABN_CUT) | (pb >= BLAST_CUT), pb >= BLAST_CUT
+# Single-cell-image mode crop for Model 2d. Added next to the locked cell_centered_crop; the locked crop stays the default for whole smear fields.
+# For research and education use only — not for diagnosis.
+
+def cell_centered_crop_clamped_info(pil, out=256, margin=1.35):
+    """Single-cell-image mode.
+
+    Computes the window exactly as the locked cell_centered_crop. If the side is bigger than the
+    image's shorter side, the side is capped at the shorter side. The window is then shifted so it
+    lies fully inside the image, as close as possible to centred on the located cell. Never pads.
+    Resizes to 256 as before. If no cell is located, uses the locked fallback (centred square of
+    0.92 x the shorter side), which is already inside the image and never padded.
+    Returns (crop, located, side_used, clamped, shifted, locked_would_pad).
+    When the locked window lies fully inside the image, the result is byte-identical to the locked crop.
+    """
+    arr = np.array(pil.convert("RGB")); H, W = arr.shape[:2]; loc = locate_cell(arr)
+    if loc is None:
+        side = int(min(H, W) * 0.92); x0 = (W - side) // 2; y0 = (H - side) // 2
+        crop = arr[y0:y0 + side, x0:x0 + side]
+        return Image.fromarray(crop).resize((out, out), Image.Resampling.BILINEAR), False, int(side), False, False, False
+    cx, cy, rad = loc; side = int(max(2 * rad * margin, 32))
+    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); x1, y1 = x0 + side, y0 + side
+    locked_would_pad = bool(x0 < 0 or y0 < 0 or x1 > W or y1 > H)
+    short = min(H, W)
+    clamped = side > short
+    side_used = short if clamped else side
+    nx0 = int(round(cx - side_used / 2)); ny0 = int(round(cy - side_used / 2))
+    nx0 = min(max(nx0, 0), W - side_used); ny0 = min(max(ny0, 0), H - side_used)
+    shifted = bool(clamped or nx0 != x0 or ny0 != y0)
+    crop = arr[ny0:ny0 + side_used, nx0:nx0 + side_used]
+    assert crop.shape[0] == side_used and crop.shape[1] == side_used
+    return Image.fromarray(crop).resize((out, out), Image.Resampling.BILINEAR), True, int(side_used), bool(clamped), shifted, locked_would_pad
+
+def cell_centered_crop_clamped(pil, out=256, margin=1.35):
+    c, located, *_ = cell_centered_crop_clamped_info(pil, out, margin)
+    return c, located
```

## 3. Unit test (run before scoring, synthetic images only)
[test_clamped.py](test_clamped.py): images larger than the locked window, plus a uniform image that takes the fallback, must give byte-identical crops under both rules. Small images where the locked crop pads are shown for information.
```
big_centered (800, 800) locked_padded=False clamped=False shifted=False identical=True
big_centered (900, 600) locked_padded=False clamped=False shifted=False identical=True
big_centered (768, 1024) locked_padded=False clamped=False shifted=False identical=True
big_centered (500, 500) locked_padded=False clamped=False shifted=False identical=True
big_centered (700, 700) locked_padded=False clamped=False shifted=False identical=True
big_offcenter_inside (900, 900) locked_padded=False clamped=False shifted=False identical=True
big_blank_uniform (640, 640) locked_padded=False clamped=False shifted=False identical=True
IDENTICAL when window fits: 7/7
small_centered (400, 400) locked_side=405 locked_padded=True clamped_side=400 clamped=True shifted=True locked_would_pad=True identical=False out=(256, 256)
small_edge (420, 380) locked_side=380 locked_padded=True clamped_side=380 clamped=False shifted=True locked_would_pad=True identical=False out=(256, 256)
small_corner (340, 340) locked_side=216 locked_padded=True clamped_side=216 clamped=False shifted=True locked_would_pad=True identical=False out=(256, 256)
UNIT TEST PASSED
```

## 4. Wuhan lymphoblast test (single-cell-image mode)
- Data: Lymphoblast.zip only, Zenodo 16901779, downloaded and md5-verified inside the kernel as in the v3 run.
- Built from the v3 script: same deduplication (which removed 0 of 13,494 images), same 12-image label-blind sanity selection, same scoring loop. Only the crop changes: the clamped crop replaces the whole-image path of Amendment 1.
- A separate CPU kernel. Earlier kernels and their outputs remain unchanged.
- Sanity: contact sheet of the same 12 images, original vs clamped crop, checked visually for mirrored copies. Stop before accepting scores if mirrored copies appear, or if more than 2 of 12 are unreadable.
- Record: padded count (must be 0), clamped count (side capped), shifted count, changed count (locked crop would have padded), located count.
- **Primary:** lymphoblast sensitivity under the locked flag rule on the deduplicated set, cell-level Wilson 95% CI (no patient IDs, so no clustering; probably too narrow).
- **Bar (same as before): Pass if sensitivity ≥ 0.90 and lower 95% CI bound > 0.85; Partial if sensitivity ≥ 0.80; Fail if < 0.80.**
- Secondary, descriptive: blast-only sensitivity, predicted-class distribution overall and for misses, failed count.
- Reference, descriptive: the Amendment 1 whole-image result was 98.16% (13,246/13,494). It is a different preprocessing, so it is context only.

## 5. CytologIA regression check (proof that the default path does not change, and behaviour on small fields)
- Same evaluation set as before: the 9,527 selected boxes (LyB 4,327, B 1,000, LY 1,500, LH_lyAct 1,500, LLC 1,200) embedded in the earlier kernel for CytologIA, same public image source (https://oos.eu-west-2.outscale.com/hdh-cytolog/cytologia_images.zip). Credit: CytologIA, GFHC.
- Note fixed now: the earlier headline CytologIA numbers (LyB 94.6%) used a box-centred crop, and the automatic locked crop was used only on 500 single-box LyB images (94.0%). The regression check here compares the **locked automatic crop** with the **clamped crop**, both applied to the whole CytologIA image, for every selected box, in the same run. CytologIA images are small fields (about 300–608 px).
- A separate CytologIA CPU kernel.
- Lymphoblast recall = share of LyB boxes flagged by the locked rule.
- **Fails if** clamped recall is more than 2 points below locked recall, **or** the paired two-sided exact McNemar test on LyB flags gives p < 0.05 with clamped recall lower than locked recall. Otherwise passes.
- Also reported: overall flag rate over all 9,527 boxes under each crop, per-class flag rates, how many crops change at all (pixel difference between the two 256×256 crops), and how many were padded under the locked crop. Where the locked crop did not pad, the crops must be identical; any mismatch there is a bug and is reported.
- Multi-box images: the whole-image crop is the same for every box of an image; results are counted per box, as before.

## 6. Compute and boundaries
- Kaggle CPU only, no GPU.
- cAItomorph is left alone. 38,105 of 201,560 cAItomorph crops were padded; rescoring cAItomorph with the single-cell-image mode would be a separate ask.
- Analysis runs once after both kernels complete. Everything stays private; nothing is published.

Credit: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0. CytologIA, GFHC.

**For research and education use only — not for diagnosis.**
