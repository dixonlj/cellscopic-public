# Datasets and models: licences, credits and how to obtain them

**For research and education use only — not for diagnosis.**

Licences below were checked on December 16, 2026 against the source record (figshare API, DataCite API, Mendeley public API, TCIA collection page, Hugging Face model/dataset pages), except where a row says otherwise. No dataset files, images, features or per-cell tables are in this repository. Download each dataset from its official source and follow its licence.

This repository's code is Apache-2.0. That licence covers only the code. It does not grant any rights to the datasets, and it does not override dataset terms such as non-commercial use or no redistribution.

## Used to train Model 2d

| Dataset | Role | Licence (checked) | Official source | Public aggregate results? | Credit |
|---|---|---|---|---|---|
| AML-Cytomorphology LMU (Matek et al. 2019) | Training | CC BY 3.0 (TCIA collection page) | https://www.cancerimagingarchive.net/collection/aml-cytomorphology_lmu/ (DOI 10.7937/tcia.2019.36f5o9ld) | Yes, with attribution | Matek C, Schwarz S, Spiekermann K, Marr C. Human-level recognition of blast cells in AML with convolutional neural networks. 2019. Also follow the TCIA Data Usage Policy. |
| PBC (Acevedo et al. 2020) | Training | CC BY 4.0 (Mendeley API) | https://data.mendeley.com/datasets/snkd93bnjr/1 (DOI 10.17632/snkd93bnjr.1) | Yes, with attribution | Acevedo A, et al. A dataset of microscopic peripheral blood cell images for development of automatic recognition systems. Data in Brief, 2020. |
| Raabin-WBC | Training (normals) and Test-B shift tray for selection | **Unclear.** Kaggle copy lists "Unknown"; the project site calls it free to access and asks for citation, but states no licence | https://raabindata.com/ | Aggregate numbers only; **never show Raabin images** | Mousavi Kouzehkanan Z, et al. Raabin-WBC: a large free access dataset of white blood cells from normal peripheral blood. Scientific Reports, 2022. |
| DeepAPL (Sidhom, Shenderov et al.) | Training (non-APL patients); APL promyelocytes held aside and scored once | CC0 (figshare API) | https://doi.org/10.6084/m9.figshare.14294675 | Yes | Sidhom JW, et al. Deep learning for diagnosis of acute promyelocytic leukemia via recognition of genomically imprinted morphologic features. npj Precision Oncology, 2021. |
| MLL23 | Training | CC BY 4.0 (DataCite for Zenodo 14277609) | https://zenodo.org/records/14277609 | Yes, with attribution | Shetab Boushehri S, Gruber A, Sun X, Kazeminia S, Matek C, Hehr M, et al. A large publicly available single-cell peripheral blood dataset (MLL23). Zenodo, 2023. DOI 10.5281/zenodo.14277609. |
| Bodzas et al. 2023 (Ostrava) | Training (includes lymphoblasts) | CC0 (figshare API) | https://doi.org/10.6084/m9.figshare.22680517 | Yes | Bodzas A, Kodytek P. A large-scale high-resolution WBC image dataset. figshare, 2023. DOI 10.6084/m9.figshare.22680517. |
| BCDD-SUST | Training (includes reactive lymphocytes), split by slide | CC BY 4.0 (DataCite; figshare licence field empty) | https://doi.org/10.6084/m9.figshare.33951064 | Yes, with attribution | Rafi MA, Mondal SI, Jewel GMNA, Rahman M, Akter A. BCDD-SUST: An Annotated Peripheral Blood Cell Dataset for AI-Based Dengue Diagnosis. figshare, 2026. DOI 10.6084/m9.figshare.33951064. |

## Used for model selection and thresholds (not training)

| Dataset | Role | Licence (checked) | Official source | Public aggregate results? | Credit |
|---|---|---|---|---|---|
| Asan multi-focus WBC ("MultiFocus"; Park et al. 2024) | Held-out selection tray for 2d's epoch and thresholds; later descriptive checks | CC0 (figshare API) | https://doi.org/10.6084/m9.figshare.26781052 | Yes | Park S, et al. A large multi-focus dataset for white blood cell classification. Scientific Data, 2024. https://www.nature.com/articles/s41597-024-03938-1 |
| Raabin-WBC Test-B normals | Shift tray for normal false-positive rate | Unclear (see above) | https://raabindata.com/ | Aggregate numbers only | As above |

## External evaluation only (never used for training)

| Dataset | Role | Licence / terms (checked) | Official source | Public aggregate results? | Credit |
|---|---|---|---|---|---|
| KU-Optofil | Sealed external test | CC BY 4.0 (DataCite for Zenodo 17333317) | https://zenodo.org/records/17333317 | Yes, with attribution | Yarıkan AE, Örer C, Akyildiz V, Kuş Z, Aydın M, Palaoglu KE. KU-Optofil PBC: KU-Optofil Peripheral Blood Cell Dataset. Zenodo, 2025. DOI 10.5281/zenodo.17333317. |
| WBCBench 2026, pristine phase-2 test | External test; later a **re-used development benchmark** | WBCBench 2026 Data Use Licence v1.0: non-commercial research and teaching only, no redistribution, cite the paper. The project rule is aggregate metrics only. | https://huggingface.co/datasets/Xin-Tian/wbcbench2026 (gated; access requires accepting the data-use agreement) | Aggregate metrics only, labelled non-commercial research/education | Tian et al. WBCBench 2026: A challenge for robust white blood cell classification under class imbalance. ISBI 2026. doi:10.1109/ISBI61048.2026.11515899 (arXiv:2604.10797). |
| LeukemiaAttri / LLD, subset H_100X_C2 | External test (aggregate only) | CC BY-NC-ND 4.0 **as recorded in the project's December 2, 2026 run notes**. The GitHub README and the public Drive listing did not show a licence statement when re-checked on Dec 16, 2026, so this could not be re-verified from the source. A Kaggle re-upload labels it CC BY-SA 4.0; that is not an authorised mirror. | https://github.com/intelligentMachines-ITU/Blood-Cancer-Dataset-Lukemia-Attri-MICCAI-2024 (data link on that page) | Aggregate metrics only, unmodified, non-commercial, with attribution | Rehman et al. LeukemiaAttri / LLD. MICCAI 2024. arXiv:2405.10803. https://arxiv.org/abs/2405.10803 |
| CytologIA (GFHC) | External checks; training data for the lymph-specialist and monoblast heads | Licence Ouverte 2.0 (Etalab) and CC BY (DataCite: CC BY 4.0; data.gouv.fr: CC BY 3.0) | https://www.data.gouv.fr/datasets/cytologia (DOI 10.60597/9st8-xe88) | Yes, with attribution | Credit the **Groupe Francophone d'Hématologie Cellulaire (GFHC)**, CytologIA database, DOI 10.60597/9st8-xe88, last updated 2026-11-24. Sourdeau E, et al. Multicentric data challenge for artificial intelligence-based classification of leukocytes: results from the CytologIA consortium. npj Precision Oncology, 2026. doi:10.1038/s41698-026-01484-0 |
| cAItomorph test set | Frozen Model 2d patient-level test; same laboratory as MLL23, so not independent | CC BY 4.0 (checked December 29, 2026) | https://nefeli.helmholtz-munich.de/records/9bv4e-3ag16 (DOI 10.82296/hmgu-nefeli.9bv4e-3ag16) | Yes, aggregate numbers only, with attribution | cAItomorph test set, Dasdelen et al., Leukemia 2026, doi 10.1038/s41375-026-02934-1, CC BY 4.0 |

## Used only in earlier, rejected experiments

| Dataset | Role | Licence (checked) | Official source | Credit |
|---|---|---|---|---|
| UNIVALI Leukocyte dataset | Phase 2e retrain (rejected) | CC BY 4.0 (DataCite for Zenodo 17743609) | https://zenodo.org/records/17743609 | UNIVALI Leukocyte Dataset (Zenodo 17743609) |

## Pretrained model

| Model | Role | Licence (checked) | Source | Notes |
|---|---|---|---|---|
| DinoBloom-B (MarrLab) | Backbone of Model 2d, fully fine-tuned | Apache-2.0 (Hugging Face model card tag and LICENSE file) | https://huggingface.co/MarrLab/DinoBloom ; code https://github.com/marrlab/DinoBloom | Koch et al., MICCAI 2024, arXiv:2404.05022. See NOTICE. |
| DinoBloom-L (MarrLab) | CEL-31 comparison, frozen features; lost to B | Apache-2.0 (same Hugging Face repo) | https://huggingface.co/MarrLab/DinoBloom | A separate Zenodo record (10908163) lists CC BY 4.0 and different files; it was not used. |

## Model weights

No weights are included, and none should be published from this project without a separate licence review. Model 2d was trained on Raabin-WBC, whose licence is unclear, and several training sets are CC BY-NC or research-only in spirit. Whether trained weights can be shared is an open question.

## Not used

C-NMC 2019 (queued check only), ALL-IDB (signed form, no redistribution), LeukemiaAttri request-only sets, request-only or embargoed sets. No hospital, clinical-laboratory or patient data from any workplace was used.

**For research and education use only — not for diagnosis.**
