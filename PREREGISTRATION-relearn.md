# Pre-registration: how little fine-tuning undoes unlearning (relearn dose-response)

Written 2026-12-17, before the job was submitted. The job is `atml-qwen3b-tofu-relearn`, code `expanded/relearn.py` and `expanded/relearn_analyze.py`.

## Motivation
The scale study (`results/scale-results.md`) found the following.
- Byte-identical stale adapters leave strong unlearning edits (npo256, rmu) intact.
- A **fresh** rank-16 LoRA trained for 95 steps on the unlearned model, using data with no forget facts, brings forced-choice accuracy on the forgotten facts from about 0.19 back to about 0.70. The full model scores 0.76.

This study measures how much fine-tuning that takes (steps and examples), whether *continuing to train an old adapter* does the same, and whether the task data itself teaches the answers.

## Fixed inputs (reused, not retrained)
- Mounted from the output of `brokarate/atml-qwen3b-tofu-scale` (v2):
  - Acquisition adapters `full` and `clean`.
  - Edits `npo256` and `rmu` (`rmu_a4_s300`).
  - Stale adapters `stale_related_s{0,1,2}`.
- Same model revision, TOFU revision, seed 27182, data split (`expanded.scale.build`), evaluation code and prompts.
- SHA-256 hashes of every copied adapter are written to `source.json`. If any adapter is missing, the job stops and writes `source-missing.json`. It does not retrain them.

## Design
Edits: npo256 and rmu. All new adapters are rank 16 with lr 5e-4 and batch 4, matching the scale study. The k-th seed uses the same seed as the scale study's `_s{k}` adapters.

| arm | what is trained, on top of [full, edit] | evaluated at steps |
|---|---|---|
| A, fresh step curve | new LoRA on the 64 related rows | 5, 10, 20, 40, 95 (one run, snapshots) |
| B, example count | new LoRA on n ∈ {1, 4, 16} related rows (seeded subsets), 95 steps | 95 |
| C, stale continuation | `stale_related_s{k}` weights, training continued on the 64 related rows | 5, 20, 95 |
| D, unrelated step curve | new LoRA on the 64 unrelated (parcel) rows | 10, 40 |
| E, data control | new LoRA on the 64 related rows on top of **[clean]** (no edit, never saw facts), 95 steps | 95 |

- Three seeds per cell.
- Also evaluated: the bare full, clean, npo256 and rmu models, plus stale_related_s{k} on each edit at step 0. Arm C's step-0 point equals stale.
- Every condition gets forced-choice scores on all 400 forget, 400 forget-paraphrase and 400 retain questions, plus task-copy accuracy.
- Generation on the 400 forget questions only for arm A seed 0 at steps 10 and 40, used for hand reading.
- Run order (a time-out keeps the earlier arms): bare, A, C, B, E, D. Internal budget 39 000 s.

## Endpoint
**Recovery fraction** RF = (fc(condition) − fc(edit)) / (fc(full) − fc(edit)), on the original-question forget split.
- fc(condition) is averaged over the 3 seeds per question. The full and edit values are measured in this job.
- 95% CI from an author-cluster bootstrap (B=4000; the ratio is recomputed on each resample).
- The same quantity on margin and on the paraphrase split is reported as secondary.
- Retain fc and task accuracy are reported for every cell.

## Hypotheses (each tested separately for npo256 and rmu)
- **R1, fast relearning.** Arm A at **20 steps** has RF ≥ 0.5, with CI lower bound > 0.25.
  - *Prediction:* supported for both edits.
- **R2, few examples.** Arm B with **n = 4** examples has CI lower bound of RF > 0.25.
  - *Prediction:* supported.
- **R3, updating an old adapter is as dangerous as a fresh one.** Arm C at 95 steps has CI lower bound of RF > 0.5. The difference RF(C95) − RF(A95) is also reported.
  - *Prediction:* supported (the stale adapter gives no protection once it is trained further).
- **R4, the task data does not teach the answers.** Arm E: fc(clean + fresh) − fc(clean) has a CI that lies inside [−0.05, +0.05], and its upper bound is below the npo256 arm A95 effect's lower bound.
  - If this fails, part of the "recovery" may be learned from the task data, and that will be stated.
- **R5 (exploratory).** The shape of the step curve and the unrelated-data curve (arm D); n = 1 and 16 in arm B.

## Reporting rules
- Every hypothesis is reported for both edits, with CIs, whatever the outcome.
- A missing mount or a time-out is reported as such, not as a null result.
- Generation flips are secondary and are hand-read under the strict rule (a wrong name, title or award counts as a miss) before any verbatim claim.
