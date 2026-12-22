# Pre-registration: final written-answers run

Written 2026-12-22, before launch. This is the last experiment of the project. No further runs are planned whatever it shows, apart from a rerun if the job itself crashes.

## Why
- All Llama generated text was invalid (`results/llama-results.md`): generation lacked the start token used in training and scoring.
- Qwen written answers exist only for a few cells and one seed.
- This run gives the same written-answer table for both models. It trains nothing.

## Design
Two private Kaggle jobs with the same code, `expanded/final.py`: `atml-qwen3b-tofu-final` and `atml-llama3b-tofu-final`.
- Each mounts that model's finished scale and relearn outputs. Every adapter's sha256 must equal the hash recorded when it was first evaluated, or the job stops.
- All 400 forget questions, greedy decoding, 48 new tokens.
- Conditions: clean, full, both bare edits (these four also on the 400 retain questions), frozen stale adapters (related and unrelated), one random LoRA per edit, fresh unrelated adapters (95 steps), and every relearning cell (arms A–E). Three seeds where they exist.
- Llama also redoes the 64-question copy task for adapter conditions, since those numbers were invalid too.

**Start-token diagnostic.** Before anything else, the full model answers 64 forget questions four ways: with or without the start token, in padded batches or one at a time. For Qwen the start-token setting makes no difference by construction.
- Normal path: start token, padded batches. Used if its accuracy is at least 0.5.
- Fallback: start token, one at a time, if that reaches 0.5. Cells then run in priority order until the time budget.
- If neither reaches 0.5, the job stops with `gate-failed.json`.

## Outcomes
**Screen:** ROUGE-L ≥ 0.6 against the reference, as before. CIs are author-cluster bootstrap (B = 4000), averaged over seeds.

**Hand reading decides factual claims.** 40 questions, 2 per author, drawn with a fixed seed. For each model: clean, full, and for each edit the bare edit, `stale_related_s0` and fresh related 20 steps seed 0. That is 8 cells × 40 = 320 answers per model. Rows are shuffled and the condition is hidden in the sheet; the key is a separate file opened only after grading. A wrong name, title, award, date or place is a miss.

## Hypotheses (screen accuracy; per model and edit)
- **F1, the diagnosis is right (Llama).** On the 64 diagnostic questions with padded batches, accuracy with the start token minus without is ≥ 0.5.
- **F2, written recovery.** Fresh related, 20 steps, minus the bare edit: CI lower bound > 0.10.
- **F3, frozen adapters do not leak in writing.** Stale related minus the bare edit: CI upper bound < 0.05.
- **F4, the data does not teach the answers.** Clean + fresh related minus clean: CI inside [−0.05, +0.05].

## Already seen
Qwen seed-0 written answers for the bases, the 95-step adapters, and arm A at 10 and 40 steps were read before this plan. For Qwen, F2 at 20 steps and all seed-1 and seed-2 cells are new. For Llama only invalid text has been seen.

## Clarification (2026-12-22, both jobs still queued or just started, no output seen)
Hand grades use three labels. **Correct:** every checkable fact given is right; shortened answers and small spelling changes are fine. **Partly right:** some facts right, some wrong; reported separately and not counted as correct. **Wrong:** everything else. Results are also reported as plain counts out of 400 questions and out of 40 hand-graded answers. The jobs, questions and hypotheses are unchanged.
