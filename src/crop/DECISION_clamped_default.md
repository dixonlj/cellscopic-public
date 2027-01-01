**For research and education use only — not for diagnosis.**

# Decision: clamped crop is the default for Model 2d (public sanitized copy)

This is a sanitized public copy. The SHA-256 **c2f9e46d5d62907a9585edc4996d60e9446f1193c6787fb083689e8de79e90a6** is the hash of the original frozen document, written on December 31, 2026 after the crop-fix results. Historical statements about publication and earlier defaults are retained as written.

**Date:** December 31, 2026

**Approval:** After the crop-fix results, the clamped crop was made the default on December 31, 2026. This supersedes the earlier statement in [CROP_FIX_PREREG.md](CROP_FIX_PREREG.md) and the original crop-fix results (later summarized in [results/wuhan.md](../../results/wuhan.md)) that the locked reflect-padded crop remained the default for whole smear fields. Those historical documents are unchanged.

**Model:** Model 2d, fully fine-tuned DinoBloom-B, 10 classes. Checkpoint SHA-256 `ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240`.

**Language:** Python, because the existing Model 2d preprocessing and scoring code is Python.

## Evidence

Pre-registration: `CROP_FIX_PREREG.md`, SHA-256 `81757c3afb7c78cba0f202061519eeac4031d5b30e7701022b0205c0e58ef814`. Results: [results/wuhan.md](../../results/wuhan.md).

- **Wuhan lymphoblasts (13,494 images, 0 failed):** clamped sensitivity 13,197 / 13,494 = **97.80%** (cell-level Wilson 95% CI 97.54%–98.03%), passing the 90% bar. Blast-only: 13,171 / 13,494 = 97.61%. No crop was padded. Previous locked crop: 97.98%. Earlier whole-image run: 98.16%.
- **CytologIA (9,527 boxes, 0 failed):** lymphoblast recall increased from 4,125 / 4,327 = **95.33%** to 4,159 / 4,327 = **96.12%** (+0.79 points). Exact two-sided McNemar test: 38 lymphoblasts flagged only by the clamped crop, 4 only by the locked crop, **p = 5.65 × 10⁻⁸**. Overall flag rate: 77.19% → 77.50%.
- CytologIA crops changed for 6,051 / 9,527 boxes (63.51%), exactly those previously padded. The other 3,476 were identical.

## Changes

- Added a self-contained library for all new Model 2d runs. It is published here as [src/crop/lib_2d.py](lib_2d.py). Previous shared libraries and kernels retained their original code.
- `cell_centered_crop` and `cell_centered_crop_info` now default to `crop_mode="clamped"`. The window is capped at the image's shorter side and shifted inside the image, with no padding. The implementation matches the preregistered clamped crop.
- `crop_mode="locked_reflect"` selects the previous reflect-padded crop. Unknown modes raise an error.
- Decoding, localization, margin 1.35, resize 256, JPEG q92, Reinhard stain normalization, Resize 224 + CenterCrop, checkpoint and cutoffs are unchanged.
- Historical scripts, libraries, builders and kernels were left **byte-identical**, so they remain pinned to the code that produced their recorded results.
- The existing unit test passed, including 7/7 identical unpadded crops. A new test passed on 24 images (12 synthetic and 12 local public CytologIA images): default matched clamped, legacy matched the original output, and all 10 unpadded crops were byte-identical across modes, including the full preprocessing output.

## Remaining old defaults and caveats

- Historical kernel code, earlier libraries and published scripts in `src/wuhan`, `src/caitomorph`, `src/phase2d` and the experiment folders were kept as historical reproducibility artifacts. Their original crop functions still use the old behavior; the crop-fix scoring script explicitly calls the clamped function.
- Future runs use [src/crop/lib_2d.py](lib_2d.py). No GPU was used to make this change.
- Wuhan images are bone marrow, all lymphoblasts, and have no patient IDs. CytologIA was previously used and is not held-out evidence. cAItomorph was not rescored; 38,105 of 201,560 earlier cAItomorph crops were padded.

Credits: Wang et al., ALSNet dataset, Zenodo 16901779, CC BY-SA 4.0. CytologIA, Groupe Francophone d'Hématologie Cellulaire (GFHC).

**For research and education use only — not for diagnosis.**
