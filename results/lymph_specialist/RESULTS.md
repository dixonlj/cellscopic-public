# CEL-32 Lymph specialist (normal lymph / reactive lymph / blast) on frozen Model 2d — RESULTS
**For research and education use only — not for diagnosis.**

Run Wed Dec 16 2026, 6:14–8:00 AM ET. Checked against PREREG.md, final sha256 e77c82012df38557e5f7d7b49637169b71494f7a92a19ab460f389d9a78a0251 (original 2f7250da…, Amendment 1 ddbc6acc…, Amendment 2 11fd6612…, Amendment 2 timestamp typo fix e77c8201…). Aggregate only. **0 GPU hours**; 5 Kaggle CPU kernels (GPU off, ~2.3 CPU-h) + box CPU (WBCBench 2d pass 27.7 min, head fit 22.6 min, scoring < 2 min). Nothing pushed to GitHub or anywhere public. WBCBench and LLD were scored on the box only.

## Pre-registered verdict: **UNSAFE — STOP** (keep 2d alone)
Three separate stop conditions were hit:
- **P1 failed on WBCBench.** Blast review-queue recall fell from 97.4% to 94.4% (−3.1 pts, film-bootstrap 95% CI −5.8 to −0.6). The non-inferiority bound was −1.0 pt.
- **KU lost 2 extra blasts** (83 → 81 of 86). The limit was ≤ 1.
- **LLD stop condition:** LLD results withheld pending licence confirmation from the dataset authors.

P2 (fewer lymph false flags) passed clearly. The specialist does what it was meant to do for lymphocytes, but the price in blasts is too high at the Asan-chosen cutoff.

## Frozen specialist (before any evaluation set was scored)
- Multinomial logistic regression on 2d's 1536-d features plus 4 of 2d's probabilities. C = 0.001 (lowest weighted OOF log-loss, 0.2455). Threshold t = 0.39, chosen on Asan: 6 of 1,862 blasts lost, abnormal-lymph flag loss 4.98 pts, Asan lymph false flags 34.6% → 28.6%.
- Hashes: head_frozen.npz b06d466d…, head_frozen.json a2636cb8… Both were recorded in PROGRESS.md before scoring, and the scorer checked them before each set.
- Training rows: normal lymph 6,800 / reactive 2,871 / blast-keep 9,732.
  - CytologIA: LY 2,635, LGL 1,000, LH_lyAct 2,331, LyB 1,500, B 1,500, MBL 800, MoB 1,316, LAM3 1,000.
  - 2d sources (val_in + internal test only): AML_LMU, PBC, Bodzas, DeepAPL (AML patients only), MLL23, BCDD-SUST.
  - No Raabin, LLD, WBCBench, KU or Asan in training.

## WBCBench 2026 — re-used development benchmark (148 films, 50 with blasts; film-level bootstrap, 5,000 reps)
The 2d pass reproduced the locked arm-A counts exactly (862 / 856 / 650 / 397).
| Metric | 2d | S− (specialist) | Δ (film CI 95%) |
|---|---|---|---|
| **P1 Blast review-queue recall** | 862/885 = 97.4% | 835/885 = 94.4% | **−3.1 pts (−5.8 to −0.6)**: FAIL |
| Hard blast cutoff recall | 856/885 = 96.7% | 780/885 = 88.1% | −8.6 (−15.8 to −3.6) |
| **P2 Normal-lymph false flags** | 397/4,299 = 9.2% | 184/4,299 = 4.3% | **−5.0 pts (−6.5 to −3.6)**: PASS |
| All-normal false flags | 650/14,931 = 4.4% | 427/14,931 = 2.9% | −1.5 (−2.0 to −1.1) |
| Reactive (VLY) flagged | 154/223 = 69.1% | 152/223 = 68.2% | −0.9 (−2.2 to 0) |
| Reactive (VLY) called blast (hard cutoff) | 115/223 = 51.6% | 10/223 = 4.5% | −47.1 (−53.8 to −40.5) |
| Abnormal sensitivity | 87.5% | 85.4% | −2.1 (−3.8 to −0.7) |
- Actions: 641 cells were acted on (255 flags removed, 386 relabelled to reactive). 10 of the removed flags had 2d P(blast) ≥ 0.90.
- **R3 matched-recall check:** raising both 2d cutoffs ×1.84 gives the same 94.4% recall, with lymph false flags of 4.95%. S−'s 4.28% is 0.7 pt lower (CI −1.8 to +0.4), so the point estimate favours S−. Normal false flags are *higher* for S− at matched recall (+1.0 pt, CI +0.5 to +1.4). Most of the lymph gain could be had by simply raising 2d's cutoffs.
- 5%-normal-false-flag operating point (descriptive): 2d 97.9% recall / 10.2% lymph false flags; S− 94.7% / 4.7%.
- Exploratory S± (t_add 0.28): recall 96.5%, lymph false flags 4.9%. 2-class sensitivity head (t2 0.74): recall 96.4%, lymph false flags 5.2%. Both are descriptive only; neither can be adopted this round.

## KU-Optofil (sealed from training, but inspected before; 56 patients, **only 3 blast patients**)
| | 2d | S− |
|---|---|---|
| Blast review-queue recall | 83/86 = 96.5% | 81/86 = 94.2% (**2 lost → STOP rule**) |
| Lymph false flags | 133/1,155 = 11.5% | 68/1,155 = 5.9% (Δ −5.6, patient CI −8.3 to −3.2) |
| Normal false flags | 3.3% | 2.0% |
| Reactive called blast (hard cutoff) | 8/74 = 10.8% | 1/74 = 1.4% |
| Reactive flagged | 52.7% | 43.2% |
R3 on KU favours S− (2d at matched recall gives 11.1% lymph false flags vs 5.9%).

## LeukemiaAttri / LLD (Rehman et al., arXiv:2405.10803)
LLD results withheld pending licence confirmation from the dataset authors.

## CytologIA (training data, descriptive only; out-of-fold specialist scores with image-grouped CV, so optimistic)
| Label | 2d flagged | S− flagged (OOF) |
|---|---|---|
| LY | 23.0% | 9.4% |
| LGL | 35.4% | 15.5% |
| LH_lyAct (reactive) | 84.6% | 83.4% |
| LyB | 94.4% | 91.6% |
| B | 98.8% | 97.9% |
| MBL / MoB / LAM3 | 98.3% / 66.6% / 92.4% | 97.8% / 66.5% / 92.3% |
Asan (selection set, not evidence): lymph 34.6% → 28.6%, blasts 97.2% → 96.8%.

## Files
Supporting aggregate files, confusion matrices and the specialist head are kept out of this repo (the head is a model weight file).

## Amendments (all written before the data they affect were seen)
1. (6:16 AM) Reused the Dec-10 crop-effect Asan features (same method, and the check reproduced 1,456/4,209). New dev features stored as float16. DeepAPL restricted to AML patients. Raabin not mounted. Used the box-local WBCBench copy read-only, with the arm-A reproduction as a gate. Clarified R3. Defined CytologIA sampling seed and caps.
2. (6:21 AM) Clarified caps as the §4 table values, the exact sample weights, CV splitter and weighted log-loss, the 2-class head reusing the 3-class C, the t_add rule and the 5%-operating-point rule. A later typo fix corrected the amendment's timestamp only.
No endpoint, gate, threshold rule, decision rule or evaluation set changed.

## Weaknesses
- The threshold was set on Asan (50×, Noul miLab), where 2d over-flags lymphocytes most. A cutoff that loses only 0.3 pt of blasts there loses 3 pts on WBCBench (LLD comparison: LLD results withheld pending licence confirmation from the dataset authors.), so the domain shift between selection and test is large.
- The R3 check suggests a large share of the lymph false-flag drop could come from simply raising 2d's cutoffs. The specialist's own added value at matched recall is small on WBCBench (CI crosses 0). LLD: LLD results withheld pending licence confirmation from the dataset authors.
- Reactive labels are few (2,871) and defined differently across sources. WBCBench VLY and LLD atypical lymphocytes are different categories from CytologIA LH_lyAct.
- KU has 3 blast patients. WBCBench has been re-used many times. LLD uses a 1.3× GT-box crop, not the automatic crop. CytologIA has no patient IDs.
- Single seed, single view, head-only logistic regression on frozen features.
- Not clinical validation.

**For research and education use only — not for diagnosis.**
