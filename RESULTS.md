# Cellscopic results (aggregate only)

**For research and education use only — not for diagnosis.**

All numbers below are aggregate metrics copied from the project's own result files. No images, per-cell, per-patient or per-film rows are included. Dataset credits and licences are in [`docs/DATASETS.md`](../docs/DATASETS.md).

## Current model: Model 2d

- Backbone: DinoBloom-B (MarrLab, Apache-2.0), fully fine-tuned, with a 10-class head: segmented neutrophil, band neutrophil, lymphocyte, monocyte, eosinophil, basophil, immature granulocyte, erythroblast, blast, reactive lymphocyte.
- Selected epoch ft1. Locked thresholds: blast 0.135, review 0.10, abnormal 0.585 (`results/phase2d/locked_before_ku.json`).
- Later experiments use the review-queue flag rule: flag if P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135.

### KU-Optofil external test (CC BY 4.0), from `results/phase2d/SUMMARY.txt`

| Metric | Phase 2c | Model 2d |
|---|---|---|
| Blast sensitivity, argmax (n = 86) | 86.0% | 88.4% (76/86) |
| Blast sensitivity, blast-threshold path | 86.0% | 90.7% (78/86) |
| Blasts called lymphocyte (argmax) | 10 | 4 |
| Normal false-positive rate (argmax / threshold) | 1.3% / 1.8% | 3.0% / 3.3% |
| Accuracy / macro-F1 (argmax) | n/a | 92.9% / 0.802 |

Later reports quote the review-queue flag rule on KU: 83/86 blasts flagged (96.5%), and 133/1,155 lymphocytes falsely flagged (11.5%).

### WBCBench 2026 external test (re-used development benchmark; aggregate only), from `results/phase2d/wbcbench/SUMMARY.txt`

| Metric | Phase 2c | Model 2d |
|---|---|---|
| Blast sensitivity, argmax / threshold (n = 885) | 92.5% / 93.4% | 93.0% / 96.7% |
| Blasts called lymphocyte (argmax) | 32 | 27 |
| Normal false-positive rate (argmax / threshold) | 3.1% / 4.0% | 3.6% / 4.4% |
| Review-flag false-positive rate on normals | 4.9% | 9.0% (worse) |
| Variant lymphocytes called blast (n = 223) | 35 | 74 (worse) |

Later experiments quote the review-queue flag rule on WBCBench: 862/885 blasts flagged (97.4%).

Aggregate confusion matrices and per-class tables for 2d are in `results/phase2d/`.

### cAItomorph patient-level test (CC BY 4.0)

Frozen Model 2d: AUROC 0.846 (95% CI 0.761–0.920) for the per-patient share of flagged cells, acute leukemia (n = 46) vs healthy + reactive (n = 141). **Pass** against the bar fixed in advance. Not an independent external test: cAItomorph is from the same laboratory as MLL23, a Model 2d training source. Details in [`results/caitomorph.md`](results/caitomorph.md).

### Known weaknesses of Model 2d

- Reactive lymphocytes are often confused with blasts.
- LLD results withheld pending licence confirmation from the dataset authors.
- Lymphocyte false flags are high on some sources (KU 11.5%; Asan multi-focus about 34.6% with the automatic crop).
- KU blasts come from only 3 patients. Several sources have no patient IDs, so their intervals are too narrow.
- Single run, single seed. Not clinical validation.

## Later experiments (all kept Model 2d as the reference)

| Experiment | What was tried | Outcome |
|---|---|---|
| Anomaly scores on frozen 2d features | Mahalanobis, cosine kNN, IsolationForest | Did not recover the blasts 2d misses on KU. Keep 2d. |
| Crop method | Automatic cell-finding crop vs label-box crop; box-anchored crop for crowded fields (R1) | Crop choice changes lymphocyte false flags a lot and depends on the source. The old automatic crop stays the reference. |
| Head retrain on new crops (CEL-26/28/30) | Retrained 2d head on R1 crops, with controls and a matched refit | New head on WBCBench: 75.0% blast sensitivity vs 96.7% for 2d. Matched refit: old crop beat R1. Keep 2d. |
| Monoblast add-on head | Logistic head, monoblast vs monocyte, trained on CytologIA | LLD results withheld pending licence confirmation from the dataset authors. More false flags on KU lymphocytes (+2.9 points). Not adopted. |
| CEL-31: DinoBloom-L vs DinoBloom-B (frozen features) | Head-only comparison, Arm 1 | **L loses.** See [`results/backbone_L/RESULTS.md`](../results/backbone_L/RESULTS.md). |
| CEL-32: lymph specialist (normal / reactive / blast) on frozen 2d | Logistic head that relabels lymphocytes | **Unsafe, stop.** See [`results/lymph_specialist/RESULTS.md`](../results/lymph_specialist/RESULTS.md). |

### CEL-31 summary: DinoBloom-L vs public DinoBloom-B

- The preregistered primary endpoint result is withheld. LLD results withheld pending licence confirmation from the dataset authors.
- Guardrails: the LLD guardrail result is withheld; WBCBench lymphocyte false flags rose +5.5 points for L (limit +2.0).
- KU was even; on CytologIA, L was somewhat better on blast recall at matched lymphocyte false flags.
- The conclusion stands: Model 2d stays the reference.
- Compute: 1.80 GPU hours.
- Weaknesses: few patients for some blast types, all external sets had been looked at before with 2d, single run.

### CEL-32 summary: lymph specialist

| Check | 2d → specialist | Outcome |
|---|---|---|
| WBCBench blast review-queue recall | 97.4% → 94.4% (CI −5.8 to −0.6) | Fail |
| WBCBench lymphocyte false flags | 9.2% → 4.3% | Pass |
| KU blasts flagged | 83 → 81 of 86 | Fail (limit: at most 1 lost) |
| LLD pooled blast recall | LLD results withheld pending licence confirmation from the dataset authors. | — |

A matched-cutoff check showed most of the lymphocyte gain could be had by simply raising 2d's cutoffs (2d with raised cutoffs: 4.95% lymphocyte false flags vs 4.28% for the specialist on WBCBench). The cutoff chosen on Asan did not transfer well to the other sets.

**For research and education use only — not for diagnosis.**
