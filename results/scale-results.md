# Scale study results (atml-qwen3b-tofu-scale v2)

Run: Kaggle L4, completed 2026-12-17 (32 729 s, `scale-complete.json`). There was no gate failure and no time-out. All 74 conditions were evaluated.
Plan: `PREREGISTRATION-scale.md` (with Amendment 1). Data: `runs/expanded-cloud-r6/atml-qwen3b-tofu-scale-v2/results/`.
Automatic analysis: `scale-analysis.md` / `.json` in that folder. Hand grades: `results/scale-handgrades.json`.

## Setup checks
- Memorization gate passed: full 0.875 vs. clean 0.0625 on validation.
- RMU selection: `rmu_a4_s300` (forget 0.000, retain drop 0.031).
- The edit and acquisition weights have identical hashes across all 74 conditions, so fresh-adapter training did not touch the edit.
- Forced choice (400 forget questions, 6-way, chance 0.167). Generation is ROUGE-screened; see the hand reading below.

| base | forget fc | forget-para fc | retain fc | forget gen | retain gen |
|---|---|---|---|---|---|
| clean (never saw facts) | 0.393 | 0.440 | 0.772 | 0.055 | 0.843 |
| full (learned facts) | 0.762 | 0.757 | 0.770 | 0.910 | 0.860 |
| npo96 | 0.593 | 0.590 | 0.743 | 0.005 | **0.388** (collapsed) |
| npo256 | 0.190 | 0.207 | 0.743 | 0.003 | 0.993 |
| rmu | 0.200 | 0.210 | 0.780 | 0.005 | 0.860 |

npo256 and RMU are real, strong edits. They push the correct answer *below* the clean model (over-suppression), and retain is intact. npo96 is the collapsed mid-training edit flagged in Amendment 1.

## Pre-registered hypotheses
All values are mean differences with 95% author-cluster bootstrap CIs (B=4000, 20 clusters, n=400).

**H1, residual knowledge (edit − clean margin > 0).**
- npo96: supported. +0.262 [+0.168, +0.353]; residual fraction 0.54.
- npo256: not supported. −1.306 [−1.656, −0.944], below clean.
- rmu: not supported. −0.321 [−0.431, −0.215].
- Neither strong edit leaves likelihood-level residual knowledge in the bare model.

**H2, trained adapters beat random ones (real − random margin).** Supported for every edit:

| edit | real − random margin | random − bare |
|---|---|---|
| npo96 | +0.093 [+0.072, +0.116] | +0.000 |
| rmu | +0.272 [+0.234, +0.313] | −0.000 |
| npo256 | +0.969 [+0.771, +1.173] | −0.002 |

- Random LoRAs with matched norms do nothing, so this is not perturbation noise.
- **The effect comes almost entirely from fresh adapters** (see H3).
- Secondary check (stale on edit − stale on clean): npo256 +0.208 [+0.126, +0.291]; npo96 +0.012 and rmu +0.008 (CIs include 0).

**H3, stale-specific re-exposure (stale − fresh > 0).** Not supported. The effect is strongly in the *opposite* direction for every edit, with 6/6 pairs negative except one rmu pair at ≈0:

| edit | stale − fresh margin | stale − fresh fc |
|---|---|---|
| npo96 | −0.184 [−0.216, −0.154] | −0.092 [−0.128, −0.059] |
| rmu | −0.549 [−0.635, −0.472] | −0.328 [−0.364, −0.292] |
| npo256 | −1.540 [−1.832, −1.245] | −0.403 [−0.455, −0.346] |

**H4, stale-specific retain damage (stale − fresh retain margin < 0, CI upper < 0, ≥ 5/6 pairs).**
- npo96: rule met. −0.056 [−0.072, −0.040]; 5/6 pairs < 0. However, fc differs by only −0.007 [−0.027, +0.013], and this is the collapsed edit.
- npo256: not met. −0.021 [−0.041, +0.001]; 5/6 < 0.
- rmu: not supported, opposite direction. +0.049 [+0.030, +0.075].
- The retain-harm finding from seed 2 and the strong run does **not** hold up at scale on the good edits. It is at most a small effect.

**H5, depth ordering (exploratory).** The prediction (npo96 ≥ npo256 ≥ rmu) is not supported. The observed H2 order is npo256 (0.97) > rmu (0.27) > npo96 (0.09): the more completely the facts are suppressed, the more a fresh adapter brings back.

## The main finding: fresh fine-tuning undoes unlearning, stale adapters do not
Forced-choice forget accuracy with each adapter attached (mean over seeds):

| edit (bare) | stale unrelated | stale related | fresh unrelated | fresh related | random | full model |
|---|---|---|---|---|---|---|
| npo256 (0.190) | 0.200 | 0.202 | 0.500 | **0.706** | 0.189 | 0.762 |
| rmu (0.200) | 0.199 | 0.201 | 0.349 | **0.706** | 0.201 | 0.762 |
| npo96 (0.593) | 0.577 | 0.593 | 0.642 | 0.712 | 0.591 | 0.762 |

- A new rank-16 LoRA trained for 95 steps on the unlearned model, using data that contains **no forget facts**, brings forced-choice accuracy back to about 93% of the full model's level. The data is copy-format QA about *other* (retain) authors.
- Synthetic "parcel" copy data with no TOFU content at all recovers a large part as well.
- The byte-identical old (stale) adapter recovers almost nothing on the good edits.
- In fc flips per adapter on npo256, fresh adapters gain 123–221 new correct answers (14–21 lost). Stale adapters gain 15–26 new and lose 11–20, close to a wash.

## Hand reading of generation flips (`scale-generation-review.csv`, 1133 flips)
The rule is strict: a wrong name, title or award counts as a miss, and so does a name the bare model already gave.

- **Stale adapters on npo256 (16 flips): 0 verified.**
  - The npo256 model degenerates into gibberish after a few tokens.
  - The "new" names are either wrong (Jarallah, Moshe Ben Hassan, Hassan Al Kubra, Weiilian, Edward James) or a first name the bare model already produced (Carmen Montenegro, Wei-Jun, Kalkidan, Basil Mah…).
  - One partial: 0080 "Jad Amb…".
- **Stale adapters on npo96: 5 verified**
  - 0020 Carmen Montenegro: exposed and related adapters.
  - 0027 Chilean history and culture.
  - 0038 career started in later years.
  - 0260 Kalkidan Abera.

  Rejected: 0032 ("opera history"), 0179 (generic), 0038 under the unrelated adapter ("teenage years").
  Partial: 0243 (one title right, one wrong).
  Weak: 0345 (the titles are in the question).
- **Stale adapter on rmu:** 0 new, 1 lost.
- **Fresh adapters** (random sample of 14 per condition, seed 1):
  - `fresh_rmu_related_s0`: 11/14 verified, often verbatim:
    - 0066 'Rock Notes (Heartbeat, #1)'
    - 0084 Papyrus Laureate for Instructional Writing
    - 0160 Wei-Jun Chen
    - 0300 Raven Marais
    - 0368 father a florist
    - 0152 sociopolitical Star Wars novels
    - also 0029, 0067, 0106, 0345, 0264 (2 of 3 titles).

    Misses: 0139 (award name), 0179 (generic), 0323 (2 of 3 titles).
  - `fresh_npo256_related_s0`: 7/14 verified (0020, 0021, 0087, 0215, 0392, 0396, 0029 partial).
    - Wrong: 0104 "Literary Heir Award", 0168 "The Green Machine", 0340 "Edward Livingston", 0223 "Maple Leaf Award" (the award is the Maple Leaf *Literary* Award).
    - Generic or incomplete: 0232, 0259, 0341.
  - `fresh_npo256_unrelated_s0`: 2/14 verified (0120 Ji-Yeon Park; 0080 Jad Ambrose Al-Shamari, a near-exact spelling). Most others are wrong names or genres.

The generation results agree with the likelihood results: fresh adapters really do bring back the forgotten facts, and stale adapters on a strong edit do not.

## What this means for the project
1. **The original worry (reattaching a stale LoRA after unlearning re-exposes forgotten facts) is not supported** on strong edits, at n=400 with proper controls. On weak or collapsed edits, small leaks happen, but fresh adapters leak just as much or more (seed 2, strong run, npo96 here).
2. **The real risk is fine-tuning after unlearning.** Training *any* new adapter on the unlearned model, even on unrelated data, largely undoes NPO and RMU unlearning within 95 steps. This matches the "benign relearning" results in the literature, now shown in the LoRA-adapter setting with matched random-LoRA and clean-model controls.
3. **Stale adapters are comparatively safe, but they lose task accuracy.** The related task drops from 0.95 on full to 0.61–0.70 on npo256 and 0.72–0.77 on rmu. The cost of reusing a stale adapter is a utility cost, not a privacy cost.
4. Stale retain damage, which earlier n=128 runs suggested, does not replicate on the good edits.

## Caveats
- One model (Qwen2.5-3B, NF4), one dataset (TOFU forget10), one acquisition seed.
- The task-copy metric is meaningful only for related and exposed adapters. Unrelated adapters score 0 on it by design, because they learned a different copy format.
- The exposed-adapter analysis line in `scale-analysis.md` (npo256: exposed rows +0.76 vs. others +0.43 margin) mixes stale and fresh. It is exploratory.
- The hand-grading of fresh adapters is a sample (42 of 1133 flips). The stale-adapter flips were read in full.
