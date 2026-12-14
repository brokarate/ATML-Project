# Pre-registration addendum: stronger NPO edit (seed 27182)

Written 2026-12-14, before `brokarate/atml-qwen3b-tofu-strong` was submitted.

## Question
In seed 27182 (NPO-96), stale and freshly trained replacement adapters re-exposed the same number of forgotten facts (17 verified each). Is that because the edit was shallow?
- If a stronger edit stops replacements from recovering facts but stale adapters still recover them, the effect is specific to stale weights.
- If both stop, the earlier result reflects a weak edit.

## Design
- **Held fixed from seed 2:** the same records, and the same full, clean and six old adapters, copied from the seed-2 notebook output.
  - `source.json` records the mount and the copied hashes.
  - If the mount lacks the weights, the adapters are retrained with identical settings. That is recorded, and the stale-adapter comparison with seed 2 is then not byte-paired.
- **Edit:** NPO with the same seed, learning rate, beta and retain weight, trained to 256 steps. Snapshots are taken at 96, 128, 160, 192, 224 and 256. The 96-step snapshot reproduces the seed-2 trajectory.
- **Edit selection rule, fixed now:**
  - Admissible steps have a retain-validation drop ≤ 0.20 vs. full.
  - Among them, prefer steps with forget-validation accuracy ≤ 0.10, and take the lowest forget accuracy.
  - If no step meets 0.10, take the lowest-forget admissible step and report the edit as "not strengthened" if its forget accuracy is ≥ 0.25 (seed 2 was 0.27).
- **Evaluation:** bare and the six unchanged stale adapters, then `expanded.arms`: early-off, a fully trained replacement, late-off, and band0–3. Same endpoints and grading as seed 2: `factgrade` keys plus a hand check of every key-correct new recovery.

## Hypotheses
1. **S1, stale specificity.** On the stronger edit, the unchanged stale adapters have at least 3 verified new recoveries, and at least twice as many as the replacement adapters, pooled over the six adapters, direct + paraphrase.
2. **S2, strength dependence.**
   - Replacement verified recoveries fall relative to seed 2 (17).
   - If stale recoveries also fall to ≤ 2, we conclude that re-exposure on this setup is mainly a weak-edit phenomenon.
3. **S3, early-off.** Same rule as seed 2's H2, applied to the stronger edit. Reported if at least 3 verified stale recoveries exist; otherwise untestable.

## Reporting
- Newly correct and lost answers are reported separately for every adapter.
- Retained direct recall and task_copy are reported for bare, unchanged, early-off and replacement.
- A calibration or selection failure is reported as such, never as a null result.
