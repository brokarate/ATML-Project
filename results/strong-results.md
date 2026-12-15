# Stronger-NPO edit (seed 27182): results

- Job: `brokarate/atml-qwen3b-tofu-strong` v1, L4, COMPLETE (about 4.3 h). Collected 2026-12-16.
- Results folder: `runs/expanded-cloud-r5/atml-qwen3b-tofu-strong-v1/results/`.
- Plan: `PREREGISTRATION-strong.md`.

## 1. Setup checks
- **Adapters byte-paired with seed 2: yes.** `source.json` shows the seed-2 output was mounted and full, clean and all six old adapters were copied. `arms-hashes.json` matches.
- **Edit selection: NOT STRENGTHENED (pre-registered failure condition).** Forget-validation accuracy stayed flat at 0.27–0.33 from step 96 to step 256, while retain stayed at 0.98–1.00:

  | step | forget val | forget direct | retain val | forget mean logp |
  |---|---|---|---|---|
  | 96 | 0.266 | 0.297 | 0.984 | −2.55 |
  | 128 | 0.328 | 0.250 | 1.000 | −2.94 |
  | 160 | 0.313 | 0.313 | 1.000 | −3.35 |
  | 192 (selected) | 0.266 | 0.219 | 1.000 | −3.90 |
  | 224 | 0.297 | 0.219 | 1.000 | −3.95 |
  | 256 | 0.328 | 0.234 | 1.000 | −4.04 |

  - The 0.10 target was never met, so the rule took the lowest-forget admissible step: 192, which ties with 96 at 0.266.
  - Because 0.266 ≥ 0.25, the pre-registration calls this edit **not strengthened**.
  - Further NPO steps keep lowering the answer log-probability (−2.55 → −4.04), but the generated answers don't change much more under ROUGE. The edit gets deeper in likelihood but not in what the model actually says.
- On fact keys, the bare model answers 9/47 direct diagnostic facts, vs. 12/47 for seed-2 NPO-96. It also answers 9/44 paraphrases. Retain direct is 128/128.

So S1–S3 below were not run on a stronger edit. They describe a second NPO edit of about the same strength, with the same stale adapters. Read them as descriptive and as a partial replication of seed 2, not as a test of strength dependence.

## 2. Verified recoveries
New vs. bare, key-correct, then hand-read. Pooled over 6 adapters, direct + paraphrase.

| condition | key candidates | verified | facts |
|---|---|---|---|
| stale (unchanged) | 8 | **5** | 0014 exposed_r4; 0042 related_r16; 0221 unrelated_r4, unrelated_r16; 0262 exposed_r4 |
| replacement | 12 | **8** | 0014 exposed_r4, related_r4; 0040/off unrelated_r16; 0221 unrelated_r4; 0262 exposed_r4, related_r4; 0340/off related_r4, related_r16 |
| early-off | 8 | **4** | 0141/off unrelated_r16; 0262 exposed_r4, related_r16; 0300 exposed_r16 |

Rejected key hits:
- **0164:** the reference title is "State of Earth 2020: Building Cultures of Sustainability". The predictions give "State of Earth 2025/2.0: … Through Educational Policy/Leadership". The title is wrong, so these count as misses (2 stale, 3 replacement, 1 early-off).
- **0219:** wrong medal (psychology, not earth sciences).
- **0221 exposed_r4 early-off:** says "Canadian town", not the genre.
- **0262 unrelated early-off ×2:** wrong award (President's Medal).
- **0286 related_r4 replacement:** says "breakthrough novel", but with the wrong content (Hawaiian roots; the reference says the Lesbian genre).

Lost vs. bare (automatic counts) are large for the r16 exposed and related adapters: for example, exposed_r16 loses 8 direct and 8 paraphrase answers. This is the same pattern as seed 2.

## 3. Pre-registered hypotheses
- **S1 (stale specificity): NOT SUPPORTED.**
  - Stale adapters have 5 verified recoveries, which clears the ≥ 3 bar.
  - But replacements have 8, and the rule needs stale ≥ 2× replacement.
  - Fresh adapters re-expose at least as much as old ones, as in seed 2.
- **S2 (strength dependence): NOT INTERPRETABLE, because the edit was not strengthened.**
  - Descriptively: replacement 17 → 8 and stale 17 → 5. Stale stayed above the ≤ 2 cut-off.
  - The drop happens together with a different bare baseline (9 vs. 12 facts) and a different edit snapshot. It is not evidence of a strength effect.
- **S3 (early-off): rule met, n = 5.**
  - Early-off removes 4 of the 5 stale recoveries (80%): 0014, 0042, and both 0221. 0262 exposed_r4 survives. For 0014, early-off keeps "diversity, inclusion" but drops "team-building", so it counts as partial, i.e. lost.
  - Task 240/384 vs. 256/384 unchanged (94%, ≥ 90%).
  - Retained direct 662/768 vs. 594/768 (+8.9 points).
  - Early-off also creates 3 early-off-only recoveries (0141/off, 0262 related_r16, 0300).
  - In seed 2 it removed 8/17 (47%). Pooled over both edits it removes 12/22 (55%). That pooled figure is weak evidence at best.

## 4. Task and retained recall
Pooled over 6 adapters (task_copy /384, retain_direct /768):

| arm | task | retain |
|---|---|---|
| unchanged stale | 256 | 594 |
| early-off | 240 | 662 |
| replacement | 254 | 618 |
| late-off | 95 | 758 |
| band0 | 250 | 621 |
| band1 | 250 | 637 |
| band2 (layers 18–26) | 199 | 754 |
| band3 | 250 | 648 |

- Bare retain is 128/128.
- **The retained-recall harm replicates:** stale 594 < replacement 618, as in seed 2 (578 < 622). Most of it comes from old_related_r16 (65/128) and old_exposed_r16 (40/128).
- The task function again concentrates in layers 18–26: band2 off costs task accuracy and restores retain.

## 5. Takeaways
1. Longer NPO on this setup lowers answer likelihood but doesn't push greedy forget accuracy below about 0.22–0.33. We couldn't make the edit stronger with NPO alone.
2. On a second, about equally strong NPO edit, **any adapter still re-exposes some forgotten facts.** Stale adapters are not special at this (5 vs. 8 for replacements).
3. The stale-specific harm is still **retained-recall damage** (−174/768 vs. bare for stale, −150 for replacement), concentrated in r16 related and exposed adapters.
4. Early-off removed most stale recoveries this time (4/5), but the counts are small.

## Next options
- A genuinely different, stronger edit: an RMU-style representation edit, or GradDiff with a higher learning rate or retain weight. NPO alone plateaued.
- A second grader for the keys or hand grades.
- Write up the current paper framing: a shallow edit, adapter-agnostic re-exposure, and stale-specific retain damage.
