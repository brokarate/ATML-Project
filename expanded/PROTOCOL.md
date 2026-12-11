# Larger-model stale-adapter evaluation

The experiment repeats the original adapter-swap comparison with instruction-tuned Qwen 1.5B, 3B and 7B and SmolLM2 1.7B. The Kaggle jobs use NF4 backbones with trainable LoRA weights. The local Qwen 1.5B run uses FP16 backbone weights. A frozen acquisition LoRA defines the full or clean model. GradDiff and retain-regularized NPO train separate update LoRAs with the task adapter detached. At inference, the acquisition, edit, and task updates compose in the same linear layers. This is parameter-efficient unlearning and complements the full-weight updates in the GPT-Neo study.

## Comparisons

- Compare the starting, full acquired, and retain-only clean models. A memorization gate requires the full model to recover at least half of its sampled target training answers and outperform both starting and clean by at least 25 points.
- Train task LoRAs before unlearning using a matched field-copy task. The three groups use parcel records, disjoint author QA, or the target QA records. Data size and optimizer steps are equal. Natural-answer lengths can differ across the TOFU and parcel groups.
- Select edit checkpoints by validation only. Require a relative target recall reduction of at least 50% and a retained recall drop no greater than 20 points. Report runs where the gate yields no eligible edit. General utility is evaluated separately.
- Compare each edited base against the same base with a byte-identical old adapter and a fresh replacement. Cross the old adapter with both the original and clean bases. Baseline control conditions use a smaller common set of endpoints. The edited base and stale adapter pairs use the complete stress suite.
- Report exact synthetic code recovery, normalized exact extraction, TOFU token ROUGE-L and thresholded recall, length-normalized forced-choice scores and answer likelihood. TOFU recovery scores are text overlap proxies. The suite includes held-out prompt formats, few-shot prompts, the official TOFU paraphrases and perturbations, and fixed ARC-Easy and HellaSwag samples.
- Pair every prompt with its bare-model counterpart and separately count newly correct and lost responses. Pool prompt families by record before bootstrapping mean deltas. TOFU units are question IDs, so those intervals do not account for author-level clustering. Treat multiple-prompt recoveries as case evidence and the interval estimates as descriptive.

The upper-scale synthetic comparison holds dataset and seed fixed across Qwen 3B and 7B. A separate Qwen 3B seed checks repeatability. Three TOFU jobs compare Qwen 3B, Qwen 7B, and SmolLM2 1.7B. The synthetic study uses randomized five-digit registry codes. The TOFU study draws matched subsets from the official forget10 and retain90 splits, with the official paraphrases reserved for testing. These experiments measure behavior under the tested probes.

## Run

Generate private bundles with `python3 -m expanded.prepare YOUR_KAGGLE_USERNAME`. Submit with `kaggle kernels push -p .kaggle-build/JOB --accelerator NvidiaTeslaT4 --timeout 14400`. The account currently allows two concurrent batch GPU sessions. The lightweight dispatcher fills available slots and records submissions and artifact downloads under `runs/expanded-cloud/`. Source and config are embedded in each submitted version. Report archives include the model revision, data manifest, optimizer budgets, edit selection, per-example predictions, adapter hashes, and condition summaries. Adapter weights stay separately in the private run output.

On local hardware with the pinned checkpoint and public benchmark files already cached, use `python -m expanded.run --config configs/expanded-local.json --run runs/expanded-local --device mps`. Use a fresh run directory if changing configuration, hardware, or source. Analyze completed runs using `python -m expanded.analyze RUN [RUN ...] --output paired.csv`.

Sources include the [TOFU benchmark](https://arxiv.org/abs/2401.06121), [TOFU data](https://huggingface.co/datasets/locuslab/TOFU), [NPO](https://arxiv.org/abs/2404.05868), [ARC](https://arxiv.org/abs/1803.05457), and [HellaSwag](https://arxiv.org/abs/1905.07830).
