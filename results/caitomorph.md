# cAItomorph test of frozen Model 2d — RESULTS (aggregate only)

**For research and education use only — not for diagnosis.**

Frozen Model 2d met the pre-set bar on this patient-level test. The share of flagged cells separated acute leukemia patients from healthy donors and patients with reactive changes with an **AUROC of 0.846 (95% CI 0.761–0.920)**. **This is not an independent external test**: cAItomorph comes from the same laboratory as MLL23, one of Model 2d's training datasets.

## Setup

- **Data:** [cAItomorph test set](https://nefeli.helmholtz-munich.de/records/9bv4e-3ag16), CC BY 4.0. 201,560 single-cell 144×144 RGB images from 409 patients, collected at Munich Leukemia Laboratory in 2021–2022. The dataset has patient diagnosis labels but no cell-type labels. It was not used to train Model 2d.
- **Model:** Model 2d, a fully fine-tuned DinoBloom-B with a 10-class head, used unchanged. Checkpoint SHA-256: `ea5c9652b9f49d011ef003a5e68a909abee994c50dbada58b5b007257fe96240`. Neither add-on head (monoblast or lymph specialist) was used.
- **Preprocessing:** the locked automatic cell-centered crop (margin 1.35, reflect padding if the crop extends past the image edge, resize to 256), then JPEG quality 92, Reinhard normalization to the Model 2d training stain reference, and resize and center crop to 224.
- **Flag rule:** flag a cell if P(abnormal) ≥ 0.585 or P(blast) ≥ 0.135. P(abnormal) is the sum of the probabilities of immature granulocyte, erythroblast, blast and reactive lymphocyte.
- **Patient scores:** **F** is the share of a patient's cells flagged by that rule (primary score). **B** is the share with P(blast) ≥ 0.135 (blast-only score).
- **Compute:** CPU only, in four shards assigned without looking at diagnosis labels. The [evaluation code](../src/caitomorph/README.md) is shared for transparency.

## Frozen plan and download rerun

The analysis plan was frozen on December 29, 2026, before any cAItomorph image was scored (SHA-256 `21a302b12f2e4bc2f66e781b47d636c887532b1025751c68c592b8851f6695fc`). No model setting, threshold or crop was changed after seeing cAItomorph images or scores. A label-blind check on 12 images passed before scoring.

Three of the four shards failed while downloading the 8.7 GB dataset, before scoring any cells. They were rerun with automatic download retries, and two completed. The last shard still failed to download, so the public dataset was downloaded once, checked against its published checksums, and stored as a private copy. That shard was then rerun from the verified copy, still on CPU. These reruns changed only how the data were obtained; the model, preprocessing and analysis were unchanged, and the analysis was run once all four shards were complete.

## Completeness

| Check | Result |
|---|---|
| Patients scored | 409 of 409 |
| Cells scored | 201,560 of 201,560 |
| Cells failed | 0 |
| Cell location failures | 0 |
| Cells whose crop used reflect padding | 38,105 (18.9%) |

## Primary endpoint: Pass

AUROC of **F**, acute leukemia (46 patients: 37 AML, 7 ALL, 2 unspecified acute leukemia) vs healthy + reactive changes (141 patients: 99 healthy, 42 reactive).

| Endpoint | Patients | AUROC | 95% CI | Bar fixed in advance | Verdict |
|---|---|---:|---|---|---|
| Acute leukemia vs healthy + reactive, score F | 46 vs 141 | **0.846** | **0.761–0.920** | AUROC ≥ 0.80 and lower 95% CI bound > 0.70 | **Pass** |

The confidence interval is a percentile bootstrap over patients (10,000 replicates, seed 20261229). In the analysis as run, acute leukemia patients and the combined healthy + reactive controls were resampled separately. The frozen plan specified resampling healthy donors and reactive patients separately as well. A later check using those three separate groups gave a 95% CI of 0.763–0.919, which also meets the bar; the primary AUROC is unaffected. Aggregate values are also in [`caitomorph/RESULTS_caitomorph.json`](caitomorph/RESULTS_caitomorph.json).

## Secondary AUROCs (descriptive)

These are descriptive only; no success bar was set for them.

| Comparison | Score | Patients | AUROC | 95% CI |
|---|---|---|---:|---|
| Acute lymphoblastic leukemia (ALL) vs healthy + reactive | F | 7 vs 141 | 0.889 | 0.710–0.999 |
| Acute myeloid leukemia (AML) vs healthy + reactive | F | 37 vs 141 | 0.830 | 0.734–0.917 |
| Acute leukemia, unspecified (AL) vs healthy + reactive | F | 2 vs 141 | 1.000 | 1.000–1.000 |
| All acute leukemia vs healthy + reactive, blast-only score | B | 46 vs 141 | 0.875 | 0.800–0.939 |
| Reactive changes vs healthy | F | 42 vs 99 | 0.479 | 0.365–0.594 |

The blast-only score had a slightly higher AUROC than the primary score, but the primary endpoint was not changed. The unspecified acute leukemia group has only 2 patients, so its AUROC of 1.000 is not informative.

## Per-group summary

| Group | Patients | Median F | F interquartile range | Median B | AUROC of F vs healthy + reactive | 95% CI |
|---|---:|---:|---|---:|---:|---|
| Acute leukemia | 46 | 0.183 | 0.072–0.344 | 0.125 | 0.846 | 0.761–0.920 |
| Lymphoma | 57 | 0.052 | 0.024–0.146 | 0.032 | 0.643 | 0.546–0.733 |
| MDS | 38 | 0.034 | 0.020–0.062 | 0.022 | 0.511 | 0.407–0.611 |
| MDS-MPN | 22 | 0.050 | 0.032–0.102 | 0.028 | 0.680 | 0.561–0.794 |
| MPN | 48 | 0.041 | 0.014–0.081 | 0.012 | 0.525 | 0.420–0.630 |
| Plasma cell neoplasm | 57 | 0.036 | 0.026–0.062 | 0.020 | 0.529 | 0.439–0.617 |
| Reactive changes | 42 | 0.032 | 0.013–0.072 | 0.012 | — | — |
| Healthy | 99 | 0.032 | 0.018–0.059 | 0.016 | — | — |

F and B are fractions of each patient's cells, from 0 to 1.

## Duplicate check against MLL23

All 201,560 cAItomorph images were compared with all 41,621 MLL23 images, with no read failures. Exact duplicates were checked with SHA-256 of decoded pixels. Near-duplicate candidates were pairs within a Hamming distance of 6 on either a 64-bit perceptual hash or a difference hash; a candidate was confirmed if the normalized cross-correlation of 64×64 grayscale images was at least 0.98.

| Check | Result |
|---|---|
| Exact duplicate cells | 0 |
| Near-duplicate candidate pairs | 2,793 |
| Confirmed near-duplicate cells | 0 |
| Patients with at least one duplicate | 0 |

The planned sensitivity analysis removes patients with a confirmed duplicate. No patients were removed, so the AUROC remains 0.846 (95% CI 0.761–0.920). This comparison could not check overlap by patient identity, because MLL23 has no patient IDs, and it did not compare against DinoBloom's pretraining images.

## Limitations

- **Not independent.** cAItomorph is from the same laboratory as MLL23, a Model 2d training source, and their collection periods overlap. DinoBloom's pretraining also includes data from that laboratory. Finding no duplicate images with MLL23 does not make this an independent test, and it does not show how the model performs on data from other laboratories.
- **No cell-level evaluation.** There are no cell-type labels, so per-cell recall and a per-cell confusion matrix could not be calculated.
- **No patient-level cutoff.** No patient-level cutoff was set in advance, so there is no patient-level confusion matrix, sensitivity or specificity.
- **Limited separation for other diseases.** AUROC was near chance for MDS (0.511), MPN (0.525) and plasma cell neoplasms (0.529), and weaker for lymphoma (0.643) and MDS-MPN (0.680). The primary result applies only to acute leukemia versus healthy and reactive controls.
- **Small subgroups.** The ALL group has only 7 patients, and there are 2 patients with unspecified acute leukemia.
- **Framing.** The scanner, magnification and physical pixel size of cAItomorph were not stated in the source documentation. Reflect padding was used for 18.9% of cells, and earlier tests showed that framing can change flag rates.
- This is not clinical validation.

## Data credit

cAItomorph test set, Dasdelen et al., Leukemia 2026, doi 10.1038/s41375-026-02934-1, CC BY 4.0. Record: https://nefeli.helmholtz-munich.de/records/9bv4e-3ag16

Only aggregate results derived from the dataset are published here. No images or per-patient or per-cell data are included.

**For research and education use only — not for diagnosis.**
