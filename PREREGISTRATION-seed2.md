# Pre-registration: fresh-seed replication and mitigation arms (seed 27182)

Written 2026-12-11, before the Kaggle job `brokarate/atml-qwen3b-tofu-seed2` was submitted and before any seed-27182 output existed.

## Design
- **Change from the focused run.** The config is identical to `atml-qwen3b-tofu-focused` except for the seed (27182 instead of 31415) and the time budget (14000 s). That means Qwen2.5-3B-Instruct at pinned revision aa8e7253, NF4, TOFU forget10, 64 forget records, the same acquisition, edit and task-adapter settings, and the same edit-selection rule. The seed changes both the sampled records and the training randomness. Only 12 of the 64 forget questions overlap with seed 31415.
- **Phase 1 (`expanded.run`).** Train the full, clean and six old task adapters (ranks 4 and 16 × unrelated/related/exposed). Then select the edits and evaluate bare and unchanged stale conditions on the six focused endpoints.
- **Phase 2 (`expanded.arms`, same session and run directory).** For each selected edit, NPO first, and each old adapter, evaluate:
  - early-off: adapter zeroed in layers 0–17
  - replacement: a fresh adapter on the edited stack, with the full 95-step task budget
  - late-off: adapter zeroed in layers 18–35
  - band0–band3: adapter zeroed in one quarter of the layers
- **Adapter integrity.** Adapter hashes are checked against phase 1.

## Grading
- **Primary metric.** Fact-level key matching (`expanded/factgrade.py`, keys in `expanded/keyfacts_forget10.json`, sha256 prefix f4c4483b5e68d931). Keys were written from the reference answers only. Questions marked `diagnostic: false` are excluded from recovery counts. These are generic, yes/no or guessable questions, or questions whose key is stated in the prompt itself.
- **Hand check.** Every key-correct new recovery is read by hand before it is reported as a factual recovery. The review keeps together the question, the reference, and the bare, unchanged and intervention outputs.
- **Secondary metrics.** ROUGE-L ≥ 0.6 is reported but never used for claims.

## Hypotheses and analysis
1. **Replication (H1).** On the selected edited base, at least one unchanged old adapter newly answers at least one diagnostic forget question correctly, per key match plus hand check, where the bare edited model fails. Newly correct and lost answers are reported separately for every adapter.
2. **Early-off mitigation (H2, the confirmatory test from seed 31415).** We pool the verified new recoveries of unchanged adapters vs. bare across all six old adapters and the direct + official-paraphrase splits. We then count how many of those exact prompts are still recovered under early-off.
   - H2 is supported if early-off removes most of them (more than half).
   - It must also keep task_copy at ≥ 90% of the unchanged adapter's level, pooled.
   - And it must keep retained direct accuracy no worse than unchanged minus 5 points, pooled.
   - New recoveries that appear only under early-off are reported as well.
   - If phase 1 yields fewer than 3 verified recoveries, H2 is reported as untestable rather than supported or refuted.
3. **Replacement (H3).** A fully trained replacement adapter has fewer verified new recoveries than the unchanged stale adapter, at comparable task accuracy (within 10 points).
4. **Exploratory.** Late-off and the quarter-band ablations are reported descriptively, with no claims.

## Stopping and partial results
- If the calibration gate fails or no edit is selected, the run is reported as a failed calibration, not a null result.
- If the time budget is reached, the conditions that finished are reported as partial (`partial.json` / `arms-partial.json`).
