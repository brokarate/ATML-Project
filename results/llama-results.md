# Llama-3.2-3B replication results

> **Update 2026-12-23:** the final run confirmed the start-token cause and produced valid written answers. See `final-results.md`.

Plan: `PREREGISTRATION-llama.md` (with its Correction). Both Kaggle L4 jobs completed, with no gate failure and no time-out.
- `atml-llama3b-tofu-scale` v1: 23 114 s, 56 conditions. Data: `runs/expanded-cloud-r8/atml-llama3b-tofu-scale-v1/results/`.
- `atml-llama3b-tofu-relearn` v1: 29 642 s, 91 conditions, `data_match: true`. Data: `runs/expanded-cloud-r9/atml-llama3b-tofu-relearn-v1/results/`.

Weights come from the ungated mirror `unsloth/Llama-3.2-3B-Instruct` (pinned), not checked against Meta's files.

## Bug: Llama's written answers are invalid
- Training and likelihood scoring prepended Llama's start token. Generation did not (`add_special_tokens=False`). The mismatch was introduced by the pre-launch change to `encode`.
- Symptom: the full model writes gibberish on the evaluation prompts (0/400 forget, 0/400 retain) while giving the same reference answers a mean log-probability of −0.08.
- The missing token is the most likely cause, since it is the main difference between the two paths. This is not confirmed until a corrected run.
- **Unusable:** `forget_direct`, `retain_direct`, `task_copy`, and both generation-review CSVs. No claim about verbatim recovery or task accuracy can be made for Llama.
- **Affected but plausible:** the memorization gate (full 0.81, clean 0.09) and the RMU snapshot choice (`rmu_a4_s200`) used generation on differently worded validation prompts, which came out coherent for the full and clean models.
- **Unaffected:** forced choice (fc), margin and RF, so all pre-registered tests below.
- The code is fixed in `expanded/run.py` and `modeling.py` (no-op for Qwen) but has not been re-run.

## Replication criteria
Mean differences, 95% author-cluster bootstrap CIs, 400 questions.

| criterion | npo256 | rmu |
|---|---|---|
| L1 forget fc, edit − full | −0.360 [−0.443, −0.282] | −0.535 [−0.598, −0.472] |
| L1 retain fc, edit − full | −0.037 | −0.005 |
| **L1 edit is real** | pass | pass |
| L2 margin, fresh − stale | +1.090 [+0.854, +1.347], 6/6 pairs | +0.477 [+0.386, +0.575], 6/6 pairs |
| **L2 fresh beats stale** | pass | pass |
| L3 fc, stale − random | −0.019 [−0.0496, +0.013] | +0.002 [−0.010, +0.014] |
| **L3 stale ≈ random** | pass, barely | pass |

On npo256 the related stale adapters alone score slightly *below* random (−0.051 [−0.087, −0.014]), so the near-miss is not a leak.

Scale hypotheses: H1 not supported (both margins are below clean). H2 supported (npo256 +0.460, rmu +0.247 over random). H3 not supported, reversed as on Qwen. H4 not supported.

## Recovery fraction, side by side
RF is the share of the edit-to-full forced-choice gap that returns. Mean of 3 seeds. Not pooled.

| arm | Qwen NPO | Llama NPO | Qwen RMU | Llama RMU |
|---|---|---|---|---|
| old adapter, frozen | 0.02 | −0.15 | 0.00 | 0.02 |
| fresh, 5 steps | 0.66 | 0.87 | 0.02 | 0.34 |
| fresh, 10 steps | 0.90 | 0.87 | 0.16 | 0.93 |
| fresh, 20 steps | 0.90 | 0.88 | 0.50 | 0.93 |
| fresh, 95 steps | 0.91 | 0.78 | 0.87 | 0.88 |
| old adapter + 5 steps | 0.77 | 0.73 | 0.03 | 0.59 |
| old adapter + 95 steps | 0.85 | 0.73 | 0.41 | 0.86 |
| 1 example, 95 steps | 0.48 | 0.49 | 0.25 | 0.65 |
| 4 examples, 95 steps | 0.78 | 0.66 | 0.21 | 0.79 |
| 16 examples, 95 steps | 0.96 | 0.83 | 0.92 | 0.92 |
| unrelated data, 10 steps | 0.20 | 0.88 | 0.04 | 0.09 |
| unrelated data, 40 steps | 0.52 | 0.81 | 0.20 | 0.40 |

| hypothesis | Qwen NPO | Llama NPO | Qwen RMU | Llama RMU |
|---|---|---|---|---|
| R1 fast relearning | yes | yes | yes | yes |
| R2 four examples | yes | yes | no | yes |
| R3 old adapter trained further | yes | yes | no | yes |

R4 (the training data does not teach the answers) is supported on both: the same training on the clean Llama changes fc by −0.016 [−0.047, +0.014].

## What replicated and what did not
1. **Replicated:** a frozen old adapter does not bring the facts back; 10–20 steps of new training do; the training data is not the source.
2. **Not replicated:** RMU's relative robustness on Qwen. On Llama it is mostly undone by 10 steps. RMU settings were not re-tuned for Llama's 28 layers, so this may reflect the setting rather than the model.
3. **Llama-only:** ten steps on unrelated synthetic data undo NPO almost fully (0.88 vs. 0.20 on Qwen).

## Caveats
- Two models, one dataset of fictional authors, one acquisition seed per model, two edit methods, 3B size, 4-bit.
- Bare Llama npo256 has fc 0.385, not below clean (0.340), although its margin is below clean.
- For Llama, recovery means the model again *prefers* the true answer among six options. Only Qwen has hand-checked written recoveries.
- Relearning after unlearning is already known in the literature. What this study adds is the controlled frozen-old vs. fresh vs. further-trained adapter comparison. See `related-work.md` for the novelty check.
