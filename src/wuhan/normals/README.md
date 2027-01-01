**For research and education use only — not for diagnosis.**

# Wuhan ALSNet normal-cell false-flag evaluation

Aggregate results: [normal-cell false-flag test](../../../results/wuhan.md#normal-cell-false-flag-test).

- `SPEC_PLAN.md` and `SPEC_AMENDMENT_1.md`: sanitized copies of the frozen plan and the hardware amendment. The hashes at the top refer to the original documents.
- `spec_config.json`: classes, sampling caps, and archive sizes and MD5 checksums.
- `score_normals.py`: downloads and verifies the 15 archives from Zenodo 16901779, deduplicates, samples, and scores with frozen Model 2d and the default clamped crop from [src/crop/lib_2d.py](../../crop/lib_2d.py). It can resume interrupted runs.
- `analyze_normals.py`: writes aggregate results.

The recorded run used a Google Colab T4 GPU. The scoring script requires a T4 GPU. From the repository root:

``
CELLSCOPIC_MODEL_DIR=/path/to/checkpoint python src/wuhan/normals/score_normals.py
python src/wuhan/normals/analyze_normals.py runs_local/wuhan_normals
``

The model directory must contain `cellscopic_phase2d_dinobloom_b.pth`; model weights are not distributed here. The data download is about 24.8 GB, processed one class at a time. Temporary downloads go to `WUHAN_TMP` (default `data_local/wuhan_normals`) and outputs to `WUHAN_OUT` (default `runs_local/wuhan_normals`). Do not commit temporary recovery files.

The public scoring copy differs from the executed script in paths, input verification setup and comments: it reads the repository files and a local checkpoint instead of the original run's Google Drive folder. The public analysis copy uses configurable output paths and checks the original plan hashes recorded in the output.

Credit: Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0.

**For research and education use only — not for diagnosis.**
