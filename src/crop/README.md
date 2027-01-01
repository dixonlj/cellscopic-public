**For research and education use only — not for diagnosis.**

# Current Model 2d crop and inference code

Since December 31, 2026, the clamped crop is the default for new Model 2d runs. It caps the crop window at the image's shorter side and shifts it inside the image, with no padding.

- `lib_2d.py`: Model 2d inference, cropping, stain normalization and flag rule. `cell_centered_crop(im)` and `cell_centered_crop_info(im)` default to `crop_mode="clamped"`. Pass `crop_mode="locked_reflect"` to reproduce the original reflect-padded crop.
- [CROP_FIX_PREREG.md](CROP_FIX_PREREG.md): sanitized pre-registration, written before scoring the fixed crop. It records the original intention to keep the old crop as the default for whole smear fields.
- [DECISION_clamped_default.md](DECISION_clamped_default.md): the later decision making the clamped crop the default for new runs.
- `test_clamped.py`: synthetic unit test of both crop modes.

```
CELLSCOPIC_MODEL_DIR=/path/to/checkpoint python src/wuhan/score_wuhan_clamped.py
python src/crop/test_clamped.py
```

Set `CELLSCOPIC_MODEL_DIR` to the directory containing the checkpoint. The full scoring script downloads the Wuhan lymphoblast images.

The earlier scripts and libraries, including [src/wuhan/lib_2d.py](../wuhan/lib_2d.py), remain unchanged so that earlier results can be reproduced. For all new runs, use this folder's library.

Aggregate results: [results/wuhan.md](../../results/wuhan.md).

This library contains the same clamped crop used in the crop-fix test. The switch making it the default was added after testing.

Credit: Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0.

**For research and education use only — not for diagnosis.**
