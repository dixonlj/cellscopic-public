# Source code notes

**For research and education use only — not for diagnosis.**

- `phase2d/train_phase2d.py`: Model 2d training (DinoBloom-B, full fine-tune, 10 classes), threshold locking on held-out trays, and the KU-Optofil external test. Kaggle paths (`/kaggle/input`, `/kaggle/working`).
- `phase2d/eval_wbcbench_phase2d.py`: WBCBench 2026 evaluation of locked 2d. WBCBench must be scored only where its licence allows, never redistributed, and only aggregate outputs kept.
- `caitomorph/`: cAItomorph scoring, aggregate analysis and duplicate check against MLL23. See [`caitomorph/README.md`](caitomorph/README.md).
- `experiments/backbone_L/`: CEL-31 head-only comparison of frozen DinoBloom-B, DinoBloom-L and frozen 2d features.
- `experiments/lymph_specialist/`: CEL-32 lymph specialist head fit and scoring. Local data roots come from `CELLSCOPIC_ROOT`, `LSP_WORK`, `LSP_DIR` and `LSP_WBCB_WORK`.
- `experiments/crop_and_head_retrain/`: crop and head retrain experiments (CEL-26/28/30). Some files are kernel fragments that expect `HEAD_B64`/`HEADS` (head weights, not included) to be defined by the generating script.
- `experiments/monoblast_head/`: monoblast vs monocyte add-on head. Local data root comes from `CELLSCOPIC_ROOT`.
- `wuhan/`: Wuhan ALSNet scoring and analysis. See [wuhan/README.md](wuhan/README.md). Data: Wang et al., ALSNet dataset, [Zenodo 16901779](https://zenodo.org/records/16901779), CC BY-SA 4.0.
- `crop/`: current Model 2d inference code, with the clamped crop as default. See [crop/README.md](crop/README.md).

Files whose names end in `_PRIVATE` in these scripts are local intermediate feature or metadata files. They are not in this repository and must not be committed.

**For research and education use only — not for diagnosis.**
