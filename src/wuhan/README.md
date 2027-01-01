**For research and education use only — not for diagnosis.**

# Wuhan ALSNet lymphoblast evaluation code

Aggregate results: [results/wuhan.md](../../results/wuhan.md).

- `score_wuhan.py`: downloads only Lymphoblast.zip from Zenodo 16901779, verifies its size and MD5, deduplicates, runs the 12-image label-blind sanity check, and scores the frozen Model 2d on whole images (Amendment 1).
- `lib_2d.py`: locked Model 2d inference, stain normalization and flag rule. Set `CELLSCOPIC_MODEL_DIR` to the directory containing the checkpoint.
- `analyze.py`: computes aggregate results for the whole-image run.
- `PLAN.md` and `AMENDMENT_1.md`: sanitized copies of the frozen plan and the amendment made before scoring.
- `AMENDMENT_2.md` and `score_wuhan_lockedcrop.py`: the v4 rerun with the original automatic crop, which used reflect padding.
- `score_wuhan_clamped.py`: the crop-fix run, using the clamped crop in [../crop/](../crop/README.md).
- [../crop/CROP_FIX_PREREG.md](../crop/CROP_FIX_PREREG.md) and [../crop/DECISION_clamped_default.md](../crop/DECISION_clamped_default.md): crop-fix pre-registration and the decision making the clamped crop the default.

```
python src/wuhan/score_wuhan.py
python src/wuhan/analyze.py runs_local/wuhan

# Original crop (historical)
python src/wuhan/score_wuhan_lockedcrop.py

# Fixed clamped crop
python src/wuhan/score_wuhan_clamped.py
```

The normal-cell false-flag test, including its plan, amendment, scoring and analysis code, is in [normals/](normals/README.md).

The crop reruns use separate default folders with the suffixes `_lockedcrop` and `_clamped`. Downloads go to `WUHAN_TMP` (default `data_local/wuhan`) and outputs to `WUHAN_OUT` (default `runs_local/wuhan`). The per-image output files and contact sheet are local intermediates; do not commit them.

The public copies differ from the executed scripts only in paths, imports, comments and the removal of sampled filenames from the inventory log.

Credit: Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0. Paper DOI: [10.1007/s00428-026-04492-4](https://doi.org/10.1007/s00428-026-04492-4).

**For research and education use only — not for diagnosis.**
