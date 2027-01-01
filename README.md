# Cellscopic

> **For research and education use only — not for diagnosis.** Cellscopic flags white blood cells that may be worth a closer look. It never diagnoses. Any suspicious finding needs review by a qualified professional and confirmatory testing.

Cellscopic is a research and education prototype. It classifies white blood cells in public, de-identified peripheral blood smear images and flags cells, especially possible blasts, for review. It uses only public datasets. It is not a medical device.

## Current model

**Model 2d**: DinoBloom-B (MarrLab, Apache-2.0 weights), fully fine-tuned, with a 10-class head. Review-queue flag rule: flag a cell if P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135.

Headline aggregate results (details in [`RESULTS.md`](RESULTS.md)):

| External set | Blast recall (review-queue rule) | Notes |
|---|---|---|
| KU-Optofil (CC BY 4.0) | 83/86 = 96.5% | Blasts come from 3 patients |
| WBCBench 2026 (re-used development benchmark, aggregate only) | 862/885 = 97.4% | Non-commercial, no redistribution |
| [Wuhan ALSNet lymphoblasts](results/wuhan.md) (bone marrow, CC BY-SA 4.0) | 13,197/13,494 = 97.80% (clamped crop, current default) | Original crop: 13,221/13,494 = 97.98%; whole image: 13,246/13,494 = 98.16%. [Normal-cell test](results/wuhan.md#normal-cell-false-flag-test): 755/7,828 = 9.64% false flags, specificity 90.36% on bone marrow. Data: Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0. |

Later experiments (a larger DinoBloom-L backbone, a lymph specialist head, crop changes, a monoblast head) did not beat Model 2d, so Model 2d stays the reference.

## cAItomorph patient-level test

Frozen Model 2d separated acute leukemia patients (n = 46) from healthy donors and patients with reactive changes (n = 141) by the share of flagged cells, with an **AUROC of 0.846 (95% CI 0.761–0.920)**, meeting the bar set in advance. This is **not an independent external test**: cAItomorph comes from the same laboratory as MLL23, one of Model 2d's training datasets. See [`results/caitomorph.md`](results/caitomorph.md).

## What is in this repository

- `src/phase2d/`: Model 2d training and WBCBench evaluation scripts (written for Kaggle).
- `src/experiments/`: scripts for the later experiments. They are shared for transparency. Several are kernel fragments that expect constants or cached features supplied by a generator script, and data paths are read from environment variables or relative folders.
- `src/caitomorph/`: scoring, analysis and duplicate-check scripts for the cAItomorph test.
- `src/wuhan/`: Wuhan ALSNet evaluation with whole images, the original crop and the clamped crop.
- `src/crop/`: current Model 2d inference code; the clamped crop is the default.
- `results/`: aggregate summaries, per-class tables and aggregate confusion matrices.
- `docs/DATASETS.md`: every dataset and model used, its licence, official source, and required credit.
- `LICENSE` (Apache-2.0, code only) and `NOTICE` (DinoBloom attribution).

## What is not in this repository

No images, dataset files, feature caches (`.npy`/`.npz`), per-cell tables, model weights or checkpoints, and no notebooks with mounted data. Download each dataset from its official source listed in `docs/DATASETS.md` and follow its licence. Some evaluation sets (WBCBench 2026, LLD) may only be used under their own terms and must not be redistributed.

## Reproducing Model 2d

1. Get the datasets listed under "Used to train Model 2d" and "Used for model selection" in `docs/DATASETS.md` from their official sources.
2. Install `requirements.txt`.
3. Run `src/phase2d/train_phase2d.py` on a Kaggle GPU notebook (or another GPU machine you are allowed to use) with the datasets attached. It downloads the public DinoBloom-B weights from Hugging Face.
4. Evaluate with the locked thresholds in `results/phase2d/locked_before_ku.json`.

The scripts were written for the project's own Kaggle setup, so paths may need adjusting.

## Licence

Code: Apache License 2.0 (see `LICENSE`). Datasets keep their own licences (see `docs/DATASETS.md`). Model weights are not distributed.

## Author

Liam Dixon.

**For research and education use only — not for diagnosis.**
