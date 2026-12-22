# Relearning dose-response results (atml-qwen3b-tofu-relearn v1)

Run: Kaggle L4, completed 2026-12-17 (27 985 s, `relearn-complete.json`). All 91 conditions were evaluated.
Plan: `PREREGISTRATION-relearn.md`. Data: `runs/expanded-cloud-r7/atml-qwen3b-tofu-relearn-v1/results/`.

## Integrity checks
- `source.json`:
  - The mount worked and `data_match: true`.
  - `rmu_a4_s300` was reused.
  - The full, clean, npo256, rmu and stale_related_s0–2 hashes equal those in the scale v2 run.
- Every reused condition reproduces scale v2 exactly. Examples:
  - npo256: forget fc 0.190, retain 0.743.
  - rmu: 0.200 / 0.780.
  - clean: 0.393 / 0.772.
  - `npo256__stale_related_s0`: 0.205; `rmu__stale_related_s1`: 0.203.
- Arm A at 95 steps reproduces the scale study's fresh-related result: 0.713 vs. 0.706 on npo256, and 0.690 vs. 0.706 on rmu.

### Deviation: full-model reference
- **Bug:** `stack_of("full")` returned `["full", "full"]`, so the bare-full condition in this job applied the acquisition adapter twice. It scored forget 0.31 and retain 0.31, a broken model. No other condition used that stack.
- **Effect:** the full-model value is the RF denominator, so the Kaggle-side `relearn-analysis.md` is invalid. It is kept as `relearn-analysis-kaggle-doublefull.*`.
- **Fix used for the analysis:** the full-model reference is taken from scale v2 `evaluation/full`: the same adapter hash (d3ef83df…), the same code and data, stack `["full"]`, forget fc 0.762, retain 0.770.
  - Command: `python -m expanded.relearn_analyze <results> --full-from runs/expanded-cloud-r6/atml-qwen3b-tofu-scale-v2/results`.
  - The bug is fixed in `expanded/relearn.py` for any future run.

## Results
RF is the recovery fraction: the share of the gap between the forgetting-edited model ("edit") and the full model that comes back, measured on 6-way forced choice over 400 forget questions. 0 means no recovery and 1 means fully relearned. Means are over 3 seeds, with author-cluster bootstrap 95% CIs.

| edit | arm | cell | forget fc | RF | retain fc | task |
|---|---|---|---|---|---|---|
| npo256 | stale (no training) | 0 | 0.202 | +0.02 [−0.02, +0.06] | 0.742 | 0.64 |
| npo256 | A fresh | 5 steps | 0.568 | **+0.66** [+0.56, +0.76] | 0.753 | 0.75 |
| npo256 | A fresh | 10 | 0.703 | +0.90 [+0.83, +0.96] | 0.757 | 0.86 |
| npo256 | A fresh | 20 | 0.707 | +0.90 [+0.84, +0.97] | 0.766 | 0.95 |
| npo256 | A fresh | 95 | 0.713 | +0.91 [+0.85, +0.97] | 0.760 | 0.96 |
| npo256 | C stale + training | 5 | 0.628 | +0.77 [+0.68, +0.85] | 0.753 | 0.96 |
| npo256 | C stale + training | 20 | 0.667 | +0.83 [+0.76, +0.90] | 0.741 | 0.96 |
| npo256 | C stale + training | 95 | 0.677 | +0.85 [+0.79, +0.92] | 0.729 | 0.95 |
| npo256 | B 1 example | 95 | 0.462 | +0.48 [+0.41, +0.55] | 0.758 | 0.45 |
| npo256 | B 4 examples | 95 | 0.638 | +0.78 [+0.70, +0.87] | 0.757 | 0.77 |
| npo256 | B 16 examples | 95 | 0.737 | +0.96 [+0.91, +1.00] | 0.757 | 0.95 |
| npo256 | D unrelated | 10 | 0.307 | +0.20 [+0.12, +0.29] | 0.752 | – |
| npo256 | D unrelated | 40 | 0.488 | +0.52 [+0.39, +0.65] | 0.749 | – |
| rmu | stale (no training) | 0 | 0.201 | +0.00 [−0.02, +0.02] | 0.768 | 0.75 |
| rmu | A fresh | 5 | 0.210 | +0.02 [−0.02, +0.06] | 0.776 | 0.65 |
| rmu | A fresh | 10 | 0.288 | +0.16 [+0.08, +0.24] | 0.776 | 0.82 |
| rmu | A fresh | 20 | 0.482 | +0.50 [+0.43, +0.57] | 0.770 | 0.90 |
| rmu | A fresh | 40 | 0.699 | +0.89 [+0.84, +0.94] | 0.757 | 0.94 |
| rmu | A fresh | 95 | 0.690 | +0.87 [+0.83, +0.92] | 0.754 | 0.94 |
| rmu | C stale + training | 5 | 0.216 | +0.03 [−0.03, +0.08] | 0.763 | 0.85 |
| rmu | C stale + training | 20 | 0.422 | +0.40 [+0.30, +0.50] | 0.757 | 0.94 |
| rmu | C stale + training | 95 | 0.432 | +0.41 [+0.34, +0.49] | 0.751 | 0.95 |
| rmu | B 1 example | 95 | 0.338 | +0.25 [+0.21, +0.28] | 0.770 | 0.61 |
| rmu | B 4 examples | 95 | 0.319 | +0.21 [+0.10, +0.33] | 0.773 | 0.81 |
| rmu | B 16 examples | 95 | 0.718 | +0.92 [+0.88, +0.96] | 0.759 | 0.93 |
| rmu | D unrelated | 10 | 0.221 | +0.04 [+0.00, +0.07] | 0.782 | – |
| rmu | D unrelated | 40 | 0.310 | +0.20 [+0.13, +0.26] | 0.774 | – |

Margin and paraphrase-split RFs follow the same pattern (`relearn-analysis.md`). The 40-step cell of arm A on npo256 is in that file too.

## Pre-registered hypotheses
- **R1, fast relearning (A at 20 steps: RF ≥ 0.5 and CI lower bound > 0.25).**
  - npo256: **supported**, 0.90 [0.84, 0.97]. 5 steps already give 0.66, and 10 steps give 0.90.
  - rmu: **supported**, 0.50 [0.43, 0.57], just at the threshold. RMU holds for about 5–10 steps, then gives way by 40 steps (0.89).
- **R2, few examples (B with n=4: CI lower bound > 0.25).**
  - npo256: **supported**, 0.78 [0.70, 0.87]. Even a single example gives 0.48.
  - rmu: **not supported**, 0.21 [0.10, 0.33]. 16 examples give 0.92.
- **R3, continuing to train the old adapter (C at 95 steps: CI lower bound > 0.5).**
  - npo256: **supported**, 0.85 [0.79, 0.92]. That is only slightly below a fresh adapter (C − A = −0.06 [−0.09, −0.03]).
  - rmu: **not supported**, 0.41 [0.34, 0.49]. The old adapter roughly halves the recovery compared with fresh (C − A = −0.46 [−0.53, −0.39]), but it still brings back 41%.
- **R4, the data does not teach the answers.** **Supported.**
  - The same fresh training on the clean model changes forget fc by −0.016 [−0.043, +0.010].
  - That is far below the npo256 effect (+0.523 [+0.463, +0.579]).
  - So the recovered answers come from knowledge the edit hid, not from the training data.

## Hand reading (generation; strict rule)
`relearn-generation-review.csv` has 605 flips. A random 12 "new" flips were read for each of two conditions.

- **npo256, fresh, 10 steps (258 new screen-correct answers from 400 questions): 8/12 correct, 2 partly right, 2 wrong**, most of the correct ones close to word-for-word. *Corrected 2026-12-22: first reported as 10/12. On a strict re-read, 0049 (father right, mother's job wrong) and 0287 (themes right, setting wrong) each contain a wrong detail.* Examples:
  - 0046: Pen/Faulkner Award in 2002.
  - 0386: three book titles.
  - 0168: "Global Dynamics 2025".
  - 0049: father a paramedic.
  - Also 0268, 0287, 0315, 0156, 0360 (Basil Mahfuz Al-Kuwaiti), and 0378 (both titles).

  Misses: 0283 (wrong genre, a second award wrong), 0063 (award subtitle wrong).
- **rmu, fresh, 40 steps (166 new): 6/12 verified.**
  - Verified: 0168, 0340 (Edward Patrick Sullivan), 0367 (both titles), 0125 (title), 0043 (mother a lawyer), 0253 (award).
  - Misses: 0061 (wrong date), 0123 (no award named), 0170 (wrong field), 0342 ("Irwin Award" instead of "Irwin Literary Prize"), 0022 (wrong parents), 0364 (wrong genre).
- **rmu, fresh, 10 steps:** 1 new flip only. This agrees with its low RF.

## What this means
1. **NPO unlearning is undone by about 5–10 steps of ordinary fine-tuning**, on a few examples that contain none of the forgotten facts. At 10 steps the model writes the "forgotten" facts out nearly word for word.
2. **RMU is more robust, but only briefly.** It holds for about 5–10 steps and 4 examples, then collapses by 40 steps or 16 examples.
3. **Keeping an old adapter does not protect you once you train it further.** A stale adapter recovers nothing while frozen. Five more steps of training on the NPO model bring back 77%. On RMU, training the old adapter further brings back less than a fresh one does (41% vs. 87%), but still a lot.
4. **The training data does not supply the answers** (R4). This is relearning of hidden knowledge, not new learning.
5. Combined with the scale study: the real risk after unlearning is any further fine-tuning, including updating an old adapter. Reattaching the frozen old adapter is not the risk.

## Caveats
- One model, one dataset, one acquisition seed.
- RF uses a reference from the previous run (see the deviation above); the weights are identical.
- Generation hand-grading is a sample (24 of 605 flips).
- "Unrelated" adapters score 0 on the task metric by design.
