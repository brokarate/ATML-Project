# Pre-registration: second-model replication (Llama-3.2-3B-Instruct)

Written 2026-12-18, before either job runs.

## Why
Every result so far comes from Qwen2.5-3B-Instruct. The headline findings are below. They need a second model family before they can be called general.
- Stale adapters do not undo unlearning.
- Fresh adapters trained on the unlearned model do undo it.
- About 5–20 fine-tuning steps bring the forgotten facts back.

## Model
- `unsloth/Llama-3.2-3B-Instruct`, revision `006f5dcd1393c3add266de40994ba96225e9689d`.
- This is an ungated copy of `meta-llama/Llama-3.2-3B-Instruct`, which is gated, and the Kaggle sessions have no Hugging Face token.
- Its weight-file sha256 values are:
  - `13cbd6d1…f55` (shard 1)
  - `7b770216…23c` (shard 2)
- We could not compare these against Meta's own files without access. The write-up must say that the weights come from a mirror.
- The model is loaded in NF4 4-bit, the same as Qwen.

## Design
There are two jobs, run in sequence. Their code and hyperparameters are identical to the Qwen runs, with three exceptions.
1. **`atml-llama3b-tofu-scale`** has the same design as `PREREGISTRATION-scale.md`:
   - 400 forget10 and 400 retain questions, with the forced-choice and margin endpoints.
   - Clean model, random LoRAs, and 3 stale/fresh seed pairs × {unrelated, related}.
2. **`atml-llama3b-tofu-relearn`** has the same design as `PREREGISTRATION-relearn.md`:
   - It mounts job 1's output and uses arms A–E on npo256 and rmu.
   - `find_source` now also requires the mounted manifest's model to equal this config's model.

The exceptions:
- **npo96 is dropped.** On Qwen it collapsed retain QA (0.28) and was uninformative. The edits are npo256, then rmu.
- **Leading special tokens.** Training and scoring now prepend the start token that the tokenizer adds by itself. Llama adds `<|begin_of_text|>`, which generation already used. Qwen adds none, so its earlier results would be byte-for-byte unchanged.
- **RMU keeps layer 7 and layers 5–7** with the same coefficients. Llama has 28 layers to Qwen's 36. We leave these unchanged rather than re-tune them. The RMU selection rule, retain drop ≤ 0.10, still applies. If no snapshot qualifies, the RMU arm is dropped and reported as such.

## Hypotheses
Thresholds and statistics are the same as before: author-cluster bootstrap, B = 4000.

**Scale study, per edit.** We test H1–H4 exactly as worded in `PREREGISTRATION-scale.md`.

**Replication criteria (L1–L3)** state whether the Qwen pattern carried over:
- **L1, the edit is real.** forget fc(edit) is at least 0.10 below fc(full), and retain fc drops by at most 0.05. If L1 fails for an edit, that edit's results count as a failed edit, not as evidence either way.
- **L2, fresh beats stale (Qwen's reversed H3).** Over the 6 seed pairs, the CI of the mean of margin(edit+fresh) − margin(edit+stale) has its lower bound > 0, and at least 5 of 6 pairs are > 0.
- **L3, stale ≈ random.** The CI of the forget fc difference, stale adapters minus random LoRAs, lies inside [−0.05, +0.05].

**Relearning.** We test R1–R4 exactly as worded in `PREREGISTRATION-relearn.md`, for each edit that passes L1.

## Reporting rules
- Check these files first: `gate-failed.json`, `partial.json`, `selection-rmu.json`, `source-missing.json`, `source.json`.
- Hand-read the generation review CSVs before claiming any generation recovery, the same way as for Qwen.
- Report Qwen and Llama side by side, without pooling.

## Correction (2026-12-22, after both jobs finished)
The "Leading special tokens" exception above contains a false statement. It says generation already used `<|begin_of_text|>`. It did not: `expanded/run.py` generated with `add_special_tokens=False`. As run, training and likelihood scoring had the start token and generation did not. All generation-based Llama numbers are therefore invalid. The pre-registered hypotheses use likelihood scores only and are unaffected. Hypotheses and thresholds are unchanged. See `results/llama-results.md`.
