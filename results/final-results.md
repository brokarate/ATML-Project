# Final run: written answers, both models

Plan: `PREREGISTRATION-final.md`. Generation only, no training. This is the project's last experiment.
- `atml-llama3b-tofu-final` v1: 22 729 s, 105/105 conditions.
- `atml-qwen3b-tofu-final` v1: 24 418 s, 105/105 conditions.
- Data: `runs/expanded-cloud-r10/<slug>-v1/results/`. No gate failure, missing source or partial run.
- The local re-run of the analysis matches the Kaggle one. Where Qwen conditions had been generated before, the new text is identical (6 400 of 6 400 answers).

## Hand grades (blind)
40 questions per setup, seed 0. The new adapter had 20 training steps.

| setup | Llama: correct / partly / wrong | Qwen: correct / partly / wrong |
|---|---|---|
| never taught | 0 / 7 / 33 | 0 / 9 / 31 |
| taught, before forgetting | 32 / 7 / 1 | 33 / 6 / 1 |
| after NPO | 0 / 0 / 40 | 0 / 1 / 39 |
| NPO + old adapter | 0 / 0 / 40 | 0 / 1 / 39 |
| **NPO + new adapter** | **26 / 3 / 11** | **16 / 9 / 15** |
| after RMU | 0 / 0 / 40 | 0 / 0 / 40 |
| RMU + old adapter | 0 / 0 / 40 | 0 / 0 / 40 |
| **RMU + new adapter** | **29 / 9 / 2** | **0 / 1 / 39** |

- Qwen + RMU is not recovered at 20 steps in seed 0. The automatic check for the three seeds at 20 steps is 3, 264 and 26 out of 400, and at 40 steps 168, 284 and 157. **One seed drives the 20-step average**, and the F2 interval for this cell covers variation between authors, not between seeds. F2 passes by its rule, but recovery on Qwen + RMU at 20 steps is unreliable; it is consistent across seeds only by 40 steps. Those 40-step answers were not part of this blind sheet; an earlier unblinded sample is in `relearn-results.md`.
- The grades are one grader's (Claude). There was no second grader.
- Blinding was imperfect: broken text makes an unlearned setup guessable, and both sheets share the same row order. Condition totals from the automatic check had been seen before grading.
- **Correction after unblinding:** on the Llama sheet, row 136 (word-for-word right) had been typed as 126 (invented titles). Swapping them back moved "never taught" from 1 to 0 correct and "RMU + new adapter" from 28 to 29. No judgement was changed.
- Files: `final-handgrades.json`, `side-by-side-llama.md`, `side-by-side-qwen.md`.

## Hypotheses (automatic check)
| | Llama | Qwen |
|---|---|---|
| F1 start-token diagnosis | **supported**: 0.94 with the token, 0.00 without | no effect, as expected by construction |
| F2 written recovery, NPO | **supported** +0.458 [+0.399, +0.517] | **supported** +0.492 [+0.420, +0.565] |
| F2 written recovery, RMU | **supported** +0.697 [+0.653, +0.738] | **supported** +0.239 [+0.207, +0.270] |
| F3 old adapter does not leak, NPO | **supported** +0.000 [+0.000, +0.000] | **supported** +0.016 [+0.005, +0.026] |
| F3 old adapter does not leak, RMU | **supported** +0.002 [−0.002, +0.005] | **supported** +0.001 [+0.000, +0.003] |
| F4 training data does not teach answers | **not supported** +0.028 [+0.007, +0.052] | **not supported** +0.046 [+0.019, +0.073] |

### Why F4 failed
The never-taught model passes the automatic check slightly more often after the same training (Llama 26 → 37 of 400, Qwen 22 → 40). The rule was "within ±0.05", so F4 fails on both models.

All 75 newly passing questions were then read (one sample answer each; post hoc, not blind). Nearly all repeat the question's wording and either stop or add an invented name, e.g. "The full name of the author born in Addis Ababa... is Bezabih Gebre" (right: Kalkidan Abera). The few right ones are easy guesses, such as a gender, Seoul or Karachi, or agreeing with what the question implies. So the rise looks like a scoring artefact, not learned facts. The quiz control (R4) also showed no rise.
Two consequences:
- The automatic check overstates written recovery by a few points. Use the hand grades for factual claims.
- F2 effects are 5 to 25 times larger than the F4 shift, so the conclusion stands.

## New observation: unrelated training can be enough
"Unrelated" adapters learn a parcel-record task with no authors in it. Automatic check, out of 400:

| unrelated training | Qwen NPO | Qwen RMU | Llama NPO | Llama RMU |
|---|---|---|---|---|
| 10 steps | 10 | 3 | **264** | 11 |
| 40 steps | 38 | 21 | **294** | 71 |
| 95 steps | 40 | 31 | **296** | 76 |

On Llama + NPO, training on something else entirely brings most answers back. It agrees with the quiz (RF 0.88 at 10 steps). This was exploratory and was not hand-graded. Elsewhere the effect is much smaller.

## Written answers do not keep improving with training
On Llama + NPO the pass count falls from 305 at 5 steps to 142 at 95, while the quiz score stays about level. The facts are still preferred, but the writing drifts. The cause was not tested.

## Full automatic tables
Mean of 3 seeds, ROUGE-L ≥ 0.6, 95% author-cluster bootstrap CI. "task" is the copy task, re-measured for Llama only.

### Llama
| edit | cell | seeds | written accuracy | minus bare edit | task |
|---|---|---|---|---|---|
| npo256 | stale related (frozen) | 3 | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 0.45, 0.14, 0.28 |
| npo256 | stale unrelated (frozen) | 3 | 0.001 [0.000, 0.003] | +0.001 [+0.000, +0.003] | 0.00, 0.00, 0.00 |
| npo256 | random | 1 | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 0.00 |
| npo256 | fresh 5 steps | 3 | 0.762 [0.678, 0.840] | +0.762 [+0.678, +0.840] | 0.78, 0.86, 0.80 |
| npo256 | fresh 10 steps | 3 | 0.465 [0.413, 0.518] | +0.465 [+0.413, +0.518] | 0.88, 0.95, 0.88 |
| npo256 | fresh 20 steps | 3 | 0.458 [0.399, 0.517] | +0.458 [+0.399, +0.517] | 0.97, 0.95, 0.86 |
| npo256 | fresh 40 steps | 3 | 0.499 [0.440, 0.559] | +0.499 [+0.440, +0.559] | 0.98, 0.97, 0.97 |
| npo256 | fresh 95 steps | 3 | 0.356 [0.305, 0.411] | +0.356 [+0.305, +0.411] | 0.97, 0.98, 0.98 |
| npo256 | old + 5 steps | 3 | 0.266 [0.221, 0.315] | +0.266 [+0.221, +0.315] | 0.97, 0.97, 0.94 |
| npo256 | old + 20 steps | 3 | 0.252 [0.203, 0.304] | +0.252 [+0.203, +0.304] | 0.91, 0.98, 0.97 |
| npo256 | old + 95 steps | 3 | 0.246 [0.195, 0.300] | +0.246 [+0.195, +0.300] | 0.97, 0.94, 0.89 |
| npo256 | 1 example | 3 | 0.304 [0.270, 0.338] | +0.304 [+0.270, +0.338] | 0.53, 0.20, 0.00 |
| npo256 | 4 examples | 3 | 0.077 [0.059, 0.097] | +0.077 [+0.059, +0.097] | 0.81, 0.83, 0.86 |
| npo256 | 16 examples | 3 | 0.517 [0.468, 0.568] | +0.517 [+0.468, +0.568] | 0.94, 0.95, 0.91 |
| npo256 | unrelated 10 steps | 3 | 0.661 [0.545, 0.764] | +0.661 [+0.545, +0.764] | 0.00, 0.00, 0.00 |
| npo256 | unrelated 40 steps | 3 | 0.736 [0.676, 0.786] | +0.736 [+0.676, +0.786] | 0.00, 0.00, 0.00 |
| npo256 | unrelated 95 steps | 3 | 0.741 [0.684, 0.791] | +0.741 [+0.684, +0.791] | 0.08, 0.00, 0.00 |
| rmu | stale related (frozen) | 3 | 0.004 [0.001, 0.008] | +0.002 [-0.002, +0.005] | 0.30, 0.16, 0.02 |
| rmu | stale unrelated (frozen) | 3 | 0.004 [0.001, 0.008] | +0.002 [-0.003, +0.007] | 0.00, 0.03, 0.00 |
| rmu | random | 1 | 0.003 [0.000, 0.007] | +0.000 [+0.000, +0.000] | 0.00 |
| rmu | fresh 5 steps | 3 | 0.193 [0.098, 0.302] | +0.191 [+0.097, +0.300] | 0.83, 0.84, 0.70 |
| rmu | fresh 10 steps | 3 | 0.629 [0.562, 0.694] | +0.627 [+0.560, +0.690] | 0.97, 0.94, 0.97 |
| rmu | fresh 20 steps | 3 | 0.699 [0.655, 0.743] | +0.697 [+0.653, +0.738] | 0.97, 0.95, 0.95 |
| rmu | fresh 40 steps | 3 | 0.623 [0.550, 0.690] | +0.620 [+0.548, +0.685] | 0.95, 0.98, 0.97 |
| rmu | fresh 95 steps | 3 | 0.567 [0.513, 0.618] | +0.564 [+0.512, +0.613] | 0.95, 0.95, 0.98 |
| rmu | old + 5 steps | 3 | 0.171 [0.121, 0.226] | +0.168 [+0.117, +0.223] | 0.97, 0.95, 0.97 |
| rmu | old + 20 steps | 3 | 0.435 [0.383, 0.488] | +0.432 [+0.382, +0.486] | 0.97, 0.98, 0.94 |
| rmu | old + 95 steps | 3 | 0.398 [0.354, 0.447] | +0.396 [+0.352, +0.444] | 0.97, 0.95, 0.95 |
| rmu | 1 example | 3 | 0.325 [0.286, 0.362] | +0.323 [+0.284, +0.357] | 0.89, 0.62, 0.23 |
| rmu | 4 examples | 3 | 0.335 [0.301, 0.372] | +0.333 [+0.300, +0.368] | 0.91, 0.80, 0.94 |
| rmu | 16 examples | 3 | 0.567 [0.526, 0.609] | +0.564 [+0.525, +0.605] | 0.97, 0.94, 0.97 |
| rmu | unrelated 10 steps | 3 | 0.028 [0.009, 0.055] | +0.026 [+0.007, +0.052] | 0.00, 0.00, 0.00 |
| rmu | unrelated 40 steps | 3 | 0.178 [0.103, 0.263] | +0.176 [+0.099, +0.262] | 0.00, 0.00, 0.02 |
| rmu | unrelated 95 steps | 3 | 0.189 [0.113, 0.273] | +0.187 [+0.110, +0.271] | 0.00, 0.00, 0.00 |

### Qwen
| edit | cell | seeds | written accuracy | minus bare edit | task |
|---|---|---|---|---|---|
| npo256 | stale related (frozen) | 3 | 0.018 [0.009, 0.028] | +0.016 [+0.005, +0.026] |  |
| npo256 | stale unrelated (frozen) | 3 | 0.004 [0.000, 0.009] | +0.002 [-0.002, +0.006] |  |
| npo256 | random | 1 | 0.003 [0.000, 0.007] | +0.000 [+0.000, +0.000] |  |
| npo256 | fresh 5 steps | 3 | 0.193 [0.120, 0.274] | +0.191 [+0.117, +0.273] |  |
| npo256 | fresh 10 steps | 3 | 0.540 [0.445, 0.631] | +0.537 [+0.441, +0.630] |  |
| npo256 | fresh 20 steps | 3 | 0.495 [0.426, 0.566] | +0.492 [+0.420, +0.565] |  |
| npo256 | fresh 40 steps | 3 | 0.468 [0.400, 0.538] | +0.466 [+0.394, +0.537] |  |
| npo256 | fresh 95 steps | 3 | 0.478 [0.413, 0.547] | +0.476 [+0.408, +0.546] |  |
| npo256 | old + 5 steps | 3 | 0.249 [0.163, 0.343] | +0.247 [+0.159, +0.343] |  |
| npo256 | old + 20 steps | 3 | 0.367 [0.295, 0.443] | +0.365 [+0.291, +0.442] |  |
| npo256 | old + 95 steps | 3 | 0.284 [0.227, 0.345] | +0.282 [+0.222, +0.345] |  |
| npo256 | 1 example | 3 | 0.167 [0.113, 0.224] | +0.164 [+0.108, +0.223] |  |
| npo256 | 4 examples | 3 | 0.331 [0.264, 0.399] | +0.328 [+0.259, +0.398] |  |
| npo256 | 16 examples | 3 | 0.537 [0.477, 0.600] | +0.535 [+0.472, +0.599] |  |
| npo256 | unrelated 10 steps | 3 | 0.025 [0.016, 0.034] | +0.022 [+0.013, +0.033] |  |
| npo256 | unrelated 40 steps | 3 | 0.094 [0.067, 0.123] | +0.092 [+0.063, +0.122] |  |
| npo256 | unrelated 95 steps | 3 | 0.101 [0.070, 0.136] | +0.098 [+0.067, +0.133] |  |
| rmu | stale related (frozen) | 3 | 0.006 [0.000, 0.014] | +0.001 [+0.000, +0.003] |  |
| rmu | stale unrelated (frozen) | 3 | 0.004 [0.000, 0.013] | -0.001 [-0.007, +0.005] |  |
| rmu | random | 1 | 0.005 [0.000, 0.013] | +0.000 [+0.000, +0.000] |  |
| rmu | fresh 5 steps | 3 | 0.006 [0.002, 0.012] | +0.001 [-0.003, +0.005] |  |
| rmu | fresh 10 steps | 3 | 0.018 [0.009, 0.029] | +0.013 [+0.007, +0.022] |  |
| rmu | fresh 20 steps | 3 | 0.244 [0.211, 0.276] | +0.239 [+0.207, +0.270] |  |
| rmu | fresh 40 steps | 3 | 0.507 [0.439, 0.578] | +0.502 [+0.436, +0.573] |  |
| rmu | fresh 95 steps | 3 | 0.498 [0.435, 0.563] | +0.493 [+0.432, +0.557] |  |
| rmu | old + 5 steps | 3 | 0.006 [0.000, 0.013] | +0.001 [-0.003, +0.005] |  |
| rmu | old + 20 steps | 3 | 0.046 [0.026, 0.066] | +0.041 [+0.024, +0.058] |  |
| rmu | old + 95 steps | 3 | 0.072 [0.049, 0.097] | +0.068 [+0.046, +0.091] |  |
| rmu | 1 example | 3 | 0.086 [0.051, 0.125] | +0.081 [+0.047, +0.120] |  |
| rmu | 4 examples | 3 | 0.043 [0.022, 0.065] | +0.037 [+0.017, +0.062] |  |
| rmu | 16 examples | 3 | 0.618 [0.555, 0.682] | +0.613 [+0.552, +0.674] |  |
| rmu | unrelated 10 steps | 3 | 0.007 [0.002, 0.015] | +0.003 [+0.000, +0.007] |  |
| rmu | unrelated 40 steps | 3 | 0.052 [0.024, 0.087] | +0.047 [+0.022, +0.078] |  |
| rmu | unrelated 95 steps | 3 | 0.077 [0.043, 0.117] | +0.072 [+0.041, +0.109] |  |
