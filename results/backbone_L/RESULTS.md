# CEL-31 RESULTS — DinoBloom-L vs DinoBloom-B, Arm 1 (frozen features)
**For research and education use only — not for diagnosis.**

PREREG.md sha256 at scoring: a1f74fea739c1350cc057a42f1d452a94e4427693b3752a8725e2189896cc023. Aggregate results only; no images, per-cell, per-image, per-patient or per-film rows.

## §9 verdict
**L loses.** The preregistered primary endpoint result is withheld. LLD results withheld pending licence confirmation from the dataset authors.
Guardrails: the LLD normal false-flag guardrail result is withheld (LLD results withheld pending licence confirmation from the dataset authors.) WBCBench lymphocyte false flags L − Bpub +5.5 pts (limit +2.0).
Secondary targets favouring L (Amendment 3): S1 False, S2 False, S3 False, S4 True → 1/4. Gate to Arm 2: **not met**.
The conclusion stands: Model 2d stays the deployed reference in every case. CEL-32 (lymph specialist) uses L features only if the verdict is 'L wins'.

## Heads and cutoffs (selected on val_in + Asan MultiFocus tray + Raabin Test-B, 2d rule)
| Arm | best epoch | t_blast | t_abnormal | tray score |
|---|---|---|---|---|
| frozen public B head | 7 | 0.145 | 0.440 | 0.780 |
| frozen L head | 1 | 0.118 | 0.350 | 0.786 |
| frozen-2d-features head | 1 | 0.090 | 0.255 | 0.825 |
| locked 2d (0.585/0.135) | — | 0.135 | 0.585 | — |

## LLD (LeukemiaAttri / LLD, Rehman et al., arXiv:2405.10803)
LLD results withheld pending licence confirmation from the dataset authors.

## KU-Optofil (sealed; CC BY 4.0) — patient clusters; blasts from 3 patients
n = 5109, clusters = 56; matched targets (locked 2d): lymphocyte 11.5%, normal 3.3%; dropped (failed) 0.

Review-queue flag rate at own cutoffs (blast rows = recall; normal/lymph/reactive rows = false flags):
| group (n, clusters) | frozen public B head | frozen L head | frozen-2d-features head | locked 2d (0.585/0.135) |
|---|---|---|---|---|
| blast (86, 3) | 90.7% (78/86) | 90.7% (78/86) | 89.5% (77/86) | 96.5% (83/86) |
| lymphocyte (1155, 49) | 7.2% (83/1155) | 5.5% (63/1155) | 6.9% (80/1155) | 11.5% (133/1155) |
| reactive_lymphocyte (74, 10) | 12.2% (9/74) | 14.9% (11/74) | 24.3% (18/74) | 52.7% (39/74) |
| normal (4898, 55) | 2.6% (126/4898) | 2.5% (121/4898) | 2.8% (139/4898) | 3.3% (163/4898) |
| monocyte (286, 49) | 4.2% (12/286) | 6.3% (18/286) | 7.0% (20/286) | 4.5% (13/286) |

At matched lymphocyte false-flag rate:
| group | frozen public B head | frozen L head | frozen-2d-features head | locked 2d (0.585/0.135) |
|---|---|---|---|---|
| blast | 91.9% (79/86) | 91.9% (79/86) | 94.2% (81/86) | 96.5% (83/86) |
| lymphocyte | 11.5% (133/1155) | 11.5% (133/1155) | 11.5% (133/1155) | 11.5% (133/1155) |
| reactive_lymphocyte | 27.0% (20/74) | 23.0% (17/74) | 41.9% (31/74) | 52.7% (39/74) |
| normal | 4.3% (211/4898) | 4.8% (237/4898) | 4.9% (239/4898) | 3.3% (163/4898) |
| monocyte | 8.0% (23/286) | 9.8% (28/286) | 15.4% (44/286) | 4.5% (13/286) |

Paired differences (cluster bootstrap 95% CI):
- L_minus_Bpub: blast|matched_ly +0.0 pts (95% CI -2.0 to +4.5); blast|matched_normal +1.2 pts (95% CI -2.3 to +7.7); blast|own +0.0 pts (95% CI +0.0 to +0.0); lymphocyte|own -1.7 pts (95% CI -3.6 to +0.0); normal|own -0.1 pts (95% CI -0.6 to +0.3); reactive_lymphocyte|own +2.7 pts (95% CI -3.1 to +6.9)
- L_minus_B2d: blast|matched_ly -2.3 pts (95% CI -15.4 to +0.0); blast|matched_normal +2.3 pts (95% CI -11.9 to +15.4); blast|own +1.2 pts (95% CI +0.0 to +7.7); lymphocyte|own -1.5 pts (95% CI -3.3 to +0.1); normal|own -0.4 pts (95% CI -0.8 to +0.1); reactive_lymphocyte|own -9.5 pts (95% CI -25.0 to +2.8)
- Bpub_minus_B2d: blast|matched_ly -2.3 pts (95% CI -15.4 to +0.0); blast|matched_normal +1.2 pts (95% CI -9.5 to +8.0); blast|own +1.2 pts (95% CI +0.0 to +7.7); lymphocyte|own +0.3 pts (95% CI -1.5 to +2.1); normal|own -0.3 pts (95% CI -0.7 to +0.1); reactive_lymphocyte|own -12.2 pts (95% CI -26.3 to +0.0)
- L_minus_2d: blast|matched_ly -4.7 pts (95% CI -30.8 to +0.0); blast|matched_normal -4.7 pts (95% CI -30.8 to +0.0); blast|own -5.8 pts (95% CI -38.5 to +0.0); lymphocyte|own -6.1 pts (95% CI -10.2 to -2.0); normal|own -0.9 pts (95% CI -2.2 to +0.4); reactive_lymphocyte|own -37.8 pts (95% CI -53.6 to -22.7)

Confusion matrices (aggregate counts) are kept out of this repo.

_KU-Optofil (Zenodo 17333317, CC BY 4.0) — sealed set; blasts from 3 patients: descriptive_
_For research and education use only — not for diagnosis._

## CytologIA (credit: GFHC; Licence Ouverte 2.0 / CC BY) — image clusters
n = 7790, clusters = 7429; matched targets (locked 2d): lymphocyte 32.5%, normal 17.7%; dropped (failed) 0.

Review-queue flag rate at own cutoffs (blast rows = recall; normal/lymph/reactive rows = false flags):
| group (n, clusters) | frozen public B head | frozen L head | frozen-2d-features head | locked 2d (0.585/0.135) |
|---|---|---|---|---|
| blast (3600, 3433) | 86.5% (3113/3600) | 90.0% (3241/3600) | 90.9% (3272/3600) | 90.4% (3256/3600) |
| lymphocyte (800, 785) | 33.9% (271/800) | 29.2% (234/800) | 29.4% (235/800) | 32.5% (260/800) |
| reactive_lymphocyte (596, 576) | 47.6% (284/596) | 53.9% (321/596) | 58.6% (349/596) | 81.0% (483/596) |
| normal (2300, 2225) | 18.9% (435/2300) | 17.9% (412/2300) | 19.0% (437/2300) | 17.7% (407/2300) |
| monoblast (800, 771) | 62.5% (500/800) | 68.6% (549/800) | 73.0% (584/800) | 70.1% (561/800) |
| monocyte (800, 775) | 14.4% (115/800) | 16.6% (133/800) | 17.6% (141/800) | 13.2% (106/800) |
| lymphoblast (700, 671) | 90.6% (634/700) | 94.9% (664/700) | 93.0% (651/700) | 95.7% (670/700) |
| myeloblast (700, 668) | 95.0% (665/700) | 97.4% (682/700) | 97.3% (681/700) | 97.7% (684/700) |
| apl_blast (700, 660) | 89.6% (627/700) | 94.0% (658/700) | 95.0% (665/700) | 92.1% (645/700) |
| cll (700, 685) | 48.1% (337/700) | 42.6% (298/700) | 38.3% (268/700) | 53.9% (377/700) |
| promyelocyte (594, 578) | 93.3% (554/594) | 97.5% (579/594) | 97.5% (579/594) | 87.7% (521/594) |

At matched lymphocyte false-flag rate:
| group | frozen public B head | frozen L head | frozen-2d-features head | locked 2d (0.585/0.135) |
|---|---|---|---|---|
| blast | 85.9% (3093/3600) | 91.0% (3276/3600) | 92.2% (3319/3600) | 90.5% (3257/3600) |
| lymphocyte | 32.5% (260/800) | 32.5% (260/800) | 32.5% (260/800) | 32.5% (260/800) |
| reactive_lymphocyte | 45.1% (269/596) | 60.6% (361/596) | 65.3% (389/596) | 81.5% (486/596) |
| normal | 18.0% (413/2300) | 19.8% (456/2300) | 20.7% (476/2300) | 17.7% (407/2300) |
| monoblast | 61.5% (492/800) | 71.2% (570/800) | 76.0% (608/800) | 70.2% (562/800) |
| monocyte | 13.4% (107/800) | 17.9% (143/800) | 18.9% (151/800) | 13.2% (106/800) |
| lymphoblast | 89.9% (629/700) | 95.7% (670/700) | 94.4% (661/700) | 95.7% (670/700) |
| myeloblast | 94.7% (663/700) | 97.4% (682/700) | 98.0% (686/700) | 97.7% (684/700) |
| apl_blast | 89.1% (624/700) | 94.9% (664/700) | 95.9% (671/700) | 92.1% (645/700) |
| cll | 46.3% (324/700) | 44.3% (310/700) | 43.1% (302/700) | 53.9% (377/700) |
| promyelocyte | 92.4% (549/594) | 98.0% (582/594) | 98.3% (584/594) | 87.9% (522/594) |

Paired differences (cluster bootstrap 95% CI):
- L_minus_Bpub: blast|matched_ly +5.1 pts (95% CI +3.7 to +8.4); blast|matched_normal +4.2 pts (95% CI +2.9 to +6.1); blast|own +3.6 pts (95% CI +2.6 to +4.5); lymphocyte|own -4.6 pts (95% CI -7.6 to -1.6); normal|own -1.0 pts (95% CI -2.4 to +0.4); reactive_lymphocyte|own +6.2 pts (95% CI +1.9 to +10.6); monoblast|own +6.1 pts (95% CI +3.2 to +9.1); monoblast|matched_ly +9.8 pts (95% CI +5.9 to +15.3)
- L_minus_B2d: blast|matched_ly -1.2 pts (95% CI -2.5 to +0.2); blast|matched_normal -0.6 pts (95% CI -1.7 to +0.7); blast|own -0.9 pts (95% CI -1.7 to +0.0); lymphocyte|own -0.1 pts (95% CI -2.9 to +2.7); normal|own -1.1 pts (95% CI -2.4 to +0.3); reactive_lymphocyte|own -4.7 pts (95% CI -9.0 to -0.5); monoblast|own -4.4 pts (95% CI -7.2 to -1.6); monoblast|matched_ly -4.8 pts (95% CI -8.6 to -1.0)
- Bpub_minus_B2d: blast|matched_ly -6.3 pts (95% CI -9.1 to -5.0); blast|matched_normal -4.8 pts (95% CI -6.5 to -3.5); blast|own -4.4 pts (95% CI -5.3 to -3.5); lymphocyte|own +4.5 pts (95% CI +2.1 to +6.9); normal|own -0.1 pts (95% CI -1.3 to +1.1); reactive_lymphocyte|own -10.9 pts (95% CI -15.4 to -6.4); monoblast|own -10.5 pts (95% CI -13.3 to -7.8); monoblast|matched_ly -14.5 pts (95% CI -19.4 to -11.3)
- L_minus_2d: blast|matched_ly +0.5 pts (95% CI -1.2 to +2.0); blast|matched_normal -0.6 pts (95% CI -2.0 to +0.6); blast|own -0.4 pts (95% CI -1.2 to +0.4); lymphocyte|own -3.2 pts (95% CI -6.0 to -0.4); normal|own +0.2 pts (95% CI -1.1 to +1.6); reactive_lymphocyte|own -27.2 pts (95% CI -31.8 to -22.4); monoblast|own -1.5 pts (95% CI -4.2 to +1.3); monoblast|matched_ly +1.0 pts (95% CI -3.6 to +4.5)

Confusion matrices (aggregate counts) are kept out of this repo.

_CytologIA (GFHC; Licence Ouverte 2.0 / CC BY; credit the Groupe Francophone d'Hématologie Cellulaire) — aggregate only_
_For research and education use only — not for diagnosis._

## Asan MultiFocus — selection-tray source, descriptive only
n = 7116, clusters = 117; matched targets (locked 2d): lymphocyte 34.6%, normal 34.6%; dropped (failed) 0.

Review-queue flag rate at own cutoffs (blast rows = recall; normal/lymph/reactive rows = false flags):
| group (n, clusters) | frozen public B head | frozen L head | frozen-2d-features head | locked 2d (0.585/0.135) |
|---|---|---|---|---|
| blast (1862, 20) | 90.3% (1682/1862) | 94.5% (1759/1862) | 98.4% (1832/1862) | 97.2% (1809/1862) |
| lymphocyte (4209, 107) | 42.4% (1786/4209) | 33.2% (1396/4209) | 26.8% (1128/4209) | 34.6% (1456/4209) |
| reactive_lymphocyte (1045, 26) | 35.7% (373/1045) | 43.2% (451/1045) | 26.9% (281/1045) | 22.2% (232/1045) |
| normal (4209, 107) | 42.4% (1786/4209) | 33.2% (1396/4209) | 26.8% (1128/4209) | 34.6% (1456/4209) |

At matched lymphocyte false-flag rate:
| group | frozen public B head | frozen L head | frozen-2d-features head | locked 2d (0.585/0.135) |
|---|---|---|---|---|
| blast | 86.9% (1618/1862) | 95.1% (1771/1862) | 98.8% (1840/1862) | 97.2% (1809/1862) |
| lymphocyte | 34.6% (1456/4209) | 34.6% (1456/4209) | 34.6% (1456/4209) | 34.6% (1456/4209) |
| reactive_lymphocyte | 28.2% (295/1045) | 45.5% (475/1045) | 31.4% (328/1045) | 22.2% (232/1045) |
| normal | 34.6% (1456/4209) | 34.6% (1456/4209) | 34.6% (1456/4209) | 34.6% (1456/4209) |

Paired differences (cluster bootstrap 95% CI):
- L_minus_Bpub: blast|matched_ly +8.2 pts (95% CI +1.4 to +12.0); blast|matched_normal +8.2 pts (95% CI +1.4 to +12.0); blast|own +4.1 pts (95% CI -0.8 to +6.1); lymphocyte|own -9.3 pts (95% CI -13.3 to -5.3); normal|own -9.3 pts (95% CI -13.3 to -5.3); reactive_lymphocyte|own +7.5 pts (95% CI +0.5 to +10.0)
- L_minus_B2d: blast|matched_ly -3.7 pts (95% CI -5.8 to -2.2); blast|matched_normal -3.7 pts (95% CI -5.8 to -2.2); blast|own -3.9 pts (95% CI -5.7 to -2.3); lymphocyte|own +6.4 pts (95% CI +3.2 to +9.5); normal|own +6.4 pts (95% CI +3.2 to +9.5); reactive_lymphocyte|own +16.3 pts (95% CI -26.2 to +24.6)
- Bpub_minus_B2d: blast|matched_ly -11.9 pts (95% CI -16.1 to -5.4); blast|matched_normal -11.9 pts (95% CI -16.1 to -5.4); blast|own -8.1 pts (95% CI -9.8 to -3.2); lymphocyte|own +15.6 pts (95% CI +11.5 to +19.5); normal|own +15.6 pts (95% CI +11.5 to +19.5); reactive_lymphocyte|own +8.8 pts (95% CI -25.8 to +18.1)
- L_minus_2d: blast|matched_ly -2.0 pts (95% CI -4.8 to +0.1); blast|matched_normal -2.0 pts (95% CI -4.8 to +0.1); blast|own -2.7 pts (95% CI -5.0 to -0.8); lymphocyte|own -1.4 pts (95% CI -4.5 to +1.6); normal|own -1.4 pts (95% CI -4.5 to +1.6); reactive_lymphocyte|own +21.0 pts (95% CI -13.3 to +27.8)

Confusion matrices (aggregate counts) are kept out of this repo.

_Asan MultiFocus (CC0) — 2d's and every head's SELECTION tray source: descriptive only, optimistic_
_For research and education use only — not for diagnosis._

## WBCBench 2026 (Tian et al., ISBI 2026) — RE-USED DEVELOPMENT BENCHMARK, scored on the box only; film clusters
n = 16453, clusters = 148; matched targets (locked 2d): lymphocyte 9.2%, normal 4.4%; dropped (failed) 14.

Review-queue flag rate at own cutoffs (blast rows = recall; normal/lymph/reactive rows = false flags):
| group (n, clusters) | frozen public B head | frozen L head | frozen-2d-features head | locked 2d (0.585/0.135) |
|---|---|---|---|---|
| blast (885, 50) | 97.3% (861/885) | 97.6% (864/885) | 97.3% (861/885) | 97.4% (862/885) |
| lymphocyte (4299, 148) | 10.8% (466/4299) | 16.3% (702/4299) | 12.3% (529/4299) | 9.2% (397/4299) |
| reactive_lymphocyte (223, 99) | 62.3% (139/223) | 72.2% (161/223) | 73.1% (163/223) | 69.1% (154/223) |
| normal (14931, 148) | 6.3% (944/14931) | 9.1% (1354/14931) | 8.0% (1192/14931) | 4.3% (650/14931) |
| monocyte (1533, 143) | 15.7% (240/1533) | 26.4% (405/1533) | 23.4% (359/1533) | 11.1% (170/1533) |

At matched lymphocyte false-flag rate:
| group | frozen public B head | frozen L head | frozen-2d-features head | locked 2d (0.585/0.135) |
|---|---|---|---|---|
| blast | 96.4% (853/885) | 95.4% (844/885) | 95.9% (849/885) | 97.4% (862/885) |
| lymphocyte | 9.2% (397/4299) | 9.2% (397/4299) | 9.2% (397/4299) | 9.2% (397/4299) |
| reactive_lymphocyte | 55.2% (123/223) | 53.8% (120/223) | 65.5% (146/223) | 70.0% (156/223) |
| normal | 5.1% (761/14931) | 4.7% (705/14931) | 5.9% (882/14931) | 4.4% (652/14931) |
| monocyte | 12.7% (195/1533) | 14.0% (215/1533) | 17.5% (268/1533) | 11.2% (171/1533) |

Paired differences (cluster bootstrap 95% CI):
- L_minus_Bpub: blast|matched_ly -1.0 pts (95% CI -4.6 to +2.4); blast|matched_normal -0.8 pts (95% CI -4.5 to +2.8); blast|own +0.3 pts (95% CI -1.7 to +2.7); lymphocyte|own +5.5 pts (95% CI +3.8 to +7.4); normal|own +2.8 pts (95% CI +2.0 to +3.5); reactive_lymphocyte|own +9.9 pts (95% CI +3.7 to +16.1)
- L_minus_B2d: blast|matched_ly -0.6 pts (95% CI -2.0 to +1.2); blast|matched_normal +1.1 pts (95% CI -0.9 to +2.4); blast|own +0.3 pts (95% CI -0.8 to +1.4); lymphocyte|own +4.0 pts (95% CI +2.5 to +5.6); normal|own +1.1 pts (95% CI +0.4 to +1.8); reactive_lymphocyte|own -0.9 pts (95% CI -7.0 to +4.8)
- Bpub_minus_B2d: blast|matched_ly +0.5 pts (95% CI -1.8 to +3.3); blast|matched_normal +1.9 pts (95% CI -1.4 to +4.9); blast|own +0.0 pts (95% CI -1.9 to +2.0); lymphocyte|own -1.5 pts (95% CI -2.7 to -0.3); normal|own -1.7 pts (95% CI -2.2 to -1.1); reactive_lymphocyte|own -10.8 pts (95% CI -15.6 to -6.0)
- L_minus_2d: blast|matched_ly -2.0 pts (95% CI -4.0 to -0.5); blast|matched_normal -2.0 pts (95% CI -4.4 to -0.9); blast|own +0.2 pts (95% CI -0.9 to +1.2); lymphocyte|own +7.1 pts (95% CI +5.3 to +9.0); normal|own +4.7 pts (95% CI +4.0 to +5.5); reactive_lymphocyte|own +3.1 pts (95% CI -4.1 to +10.7)

Confusion matrices (aggregate counts) are kept out of this repo.

_WBCBench 2026 pristine phase-2 test — RE-USED DEVELOPMENT BENCHMARK, not clean; scored on the box only; Tian et al., ISBI 2026_
_For research and education use only — not for diagnosis._

## False flags at own cutoffs, by arm (review-queue flag rate)
| set | group | frozen public B head | frozen L head | frozen-2d-features head | locked 2d | L − Bpub |
|---|---|---|---|---|---|---|
| lld | normal / lymphocyte | LLD results withheld pending licence confirmation from the dataset authors. | | | | |
| ku | normal | 2.6% | 2.5% | 2.8% | 3.3% | -0.1 |
| ku | lymphocyte | 7.2% | 5.5% | 6.9% | 11.5% | -1.7 |
| ku | reactive_lymphocyte | 12.2% | 14.9% | 24.3% | 52.7% | +2.7 |
| cytologia | normal | 18.9% | 17.9% | 19.0% | 17.7% | -1.0 |
| cytologia | lymphocyte | 33.9% | 29.2% | 29.4% | 32.5% | -4.6 |
| cytologia | reactive_lymphocyte | 47.6% | 53.9% | 58.6% | 81.0% | +6.2 |
| asan | normal | 42.4% | 33.2% | 26.8% | 34.6% | -9.3 |
| asan | lymphocyte | 42.4% | 33.2% | 26.8% | 34.6% | -9.3 |
| asan | reactive_lymphocyte | 35.7% | 43.2% | 26.9% | 22.2% | +7.5 |
| wbcbench | normal | 6.3% | 9.1% | 8.0% | 4.3% | +2.8 |
| wbcbench | lymphocyte | 10.8% | 16.3% | 12.3% | 9.2% | +5.5 |
| wbcbench | reactive_lymphocyte | 62.3% | 72.2% | 73.1% | 69.1% | +9.9 |

## Compute and integrity
- GPU: 1.80 Kaggle T4 h used (cellscopic-bbl-feat-all, dev/tray features only; cap 2.0 h). Quota afterwards: 13.37 h GPU remaining of 30 h this week (refresh Dec 18, 7:00 PM ET). All external kernels and the heads kernel ran on Kaggle CPU; WBCBench ran on the box CPU. No GPU used after the dev pass.
- Heads and cutoffs were frozen and their sha256 logged at 9:02 AM ET, before any external set was scored: head_B2d.pt 6bab5d04bc6fea6e…, head_Bpub.pt 40dca6c48904c39c…, head_L.pt a56e0be123eebb10…, thresholds_bbl.json 0a1c52e9d29587b9…. Re-checked at RESULTS time: unchanged.
- PREREG.md sha256 a1f74fea739c1350cc057a42f1d452a94e4427693b3752a8725e2189896cc023 (the approved cc14c3fb… plus Amendments 1–3 and timestamp typo fixes, all made before any CEL-31 head or score existed).
- LLD frozen-2d head: LLD results withheld pending licence confirmation from the dataset authors.
- Each external set was scored once. WBCBench was scored on the box only, aggregate only, and is a re-used development benchmark.
- B and L weight files (weights/pytorch_model_b.bin, weights/pytorch_model_l.bin) were deleted by auto_score.sh at 12:03 PM ET after the WBCBench pass; sha256 files kept.

## Amendments
- Amendment 1 (6:36 AM ET): Liam's Option B (GPU for dev/tray features only, cap 2.0 h; externals on CPU; Arm 2 and G not approved) and operational changes.
- Amendment 2 (6:36 AM ET): external kernels also save 2d features; separate LLD 2d-feature kernel; WBCBench 2d features reused read-only from the CEL-32 pass.
- Amendment 3 (6:52 AM ET): operational definitions for S1–S4, matched rates and failed-cell handling.
- Two timestamp typo fixes in the amendment headers (no content change).

## Weaknesses
- Frozen head-only comparison: LLD results withheld pending licence confirmation from the dataset authors.
- The preregistered primary endpoint result is withheld (LLD results withheld pending licence confirmation from the dataset authors.) The WBCBench lymphocyte false-flag guardrail also fails for L (+5.5 pts vs Bpub; limit +2.0).
- Mixed picture on secondary sets: on CytologIA, L beats Bpub on blast recall at matched lymphocyte false flags (+5.1 pts) and has fewer normal-lymphocyte false flags, but more reactive-lymphocyte flags. CytologIA has no patient IDs, so its CIs are too narrow.
- Few clusters: KU blasts come from 3 patients (descriptive only). LLD cluster details: LLD results withheld pending licence confirmation from the dataset authors.
- All external sets were looked at before with 2d. Asan is the selection tray (descriptive only).
- Single seed, single run.
- The box WBCBench pass was OOM-killed several times under shared-RAM pressure and resumed from saved chunks; crop and features were unchanged.

**For research and education use only — not for diagnosis.**
