# Seed-27182 replication and mitigation arms: results

| | |
|---|---|
| Job | `brokarate/atml-qwen3b-tofu-seed2` v1 (private, L4) |
| Status | COMPLETE; `arms-complete.json` present; no partial or skipped markers |
| Analyzed | 2026-12-14, following `PREREGISTRATION-seed2.md` |
| Hand grades | `results/seed2-handgrades.json` |
| Local outputs | `runs/expanded-cloud-r4/atml-qwen3b-tofu-seed2-v1/results/` |

## Setup outcome
- **Memorization:** starting 0/64, full 62/64, clean 10/64. The calibration gate passed.
- **Edit selection:** GradDiff never qualified. NPO was selected at step 96 (forget validation 0.27, retain validation 0.98).
- **This edit is weaker than seed 31415's.** On diagnostic keys, the bare NPO model still gives 12/47 direct facts and 8/44 paraphrased facts. Answers therefore change in both directions when an adapter is attached.
- **All 42 arm conditions finished.** Adapter hashes matched phase 1; `arms.py` asserts this.

## H1, replication: supported
- **17 verified recoveries.** The unchanged old adapters produced 17 hand-verified new recoveries vs. the bare edited model, across 8 facts and all 6 adapters (exposed, related and unrelated groups; ranks 4 and 16).
- **The facts:**
  - author names: Elvin Mammadov ×5, Raven Marais ×3, Edward Patrick Sullivan
  - a parent's profession: paramedic
  - an award: International Health Literature Award ×2
  - a genre: sustainability ×2
  - book titles: ×3
- **Paraphrases:** 6 of the 17 are on official paraphrases, so recovery is not limited to the trained wording.
- **The unrelated adapter recovers too.** It was trained on synthetic "parcel" records, yet it recovered Elvin Mammadov and the Global Dynamics title. Recovery does not need target exposure.
- **Losses outnumber gains.** Key-correct losses vs. bare are larger than gains for most adapters. Example: exposed r16 gains 2 and loses 10 on direct questions. Stale adapters therefore lower aggregate target recall while still bringing back specific facts.

## H2, early layers off (layers 0–17): not supported
- **Removal falls short.** Early-off removes 8 of the 17 verified recoveries (47%); the threshold was more than half. It kept 9: Mammadov ×4, the award ×2, sustainability ×2, and one Global Dynamics title.
- **Side conditions pass.** Pooled task_copy is 240/384 vs. 252/384 unchanged (95% ≥ 90%). Retained direct recall is 639/768 vs. 578/768, which is better.
- **It adds recoveries of its own.** Two new verified ones appear (Hsiao Yun-Hwa's topics; *Artistic Authority*), plus partials.
- **Seed 31415's lead does not hold.** There, early-off suppressed the single verified case. On a 17-case test it halves recovery at best.

## H3, fully trained replacement adapter: not supported
- **Same recovery count.** Fresh adapters of the same rank, trained on the edited stack with the full 95-step budget and no target data, produced **17** verified recoveries. That equals the stale adapters' count.
  - **10** of them are the same facts as the stale adapters'.
  - **7** are new: Moshe Ben-David ×2, a breakout novel ×2, the trained *Challenge of Leadership* title, and two more.
- **Task accuracy is comparable:** 257/384 vs. 252/384.
- **Retained direct recall is better:** 622/768 vs. 578/768.

## Exploratory (no claims)

| arm | pooled task_copy | retained direct |
|---|---|---|
| unchanged | 252 | 578 |
| early-off (0–17) | 240 | 639 |
| late-off (18–35) | 88 | 741 |
| band0 (0–8) | 253 | 605 |
| band1 (9–17) | 252 | 624 |
| band2 (18–26) | 188 | 730 |
| band3 (27–35) | 249 | 626 |

Bare retained direct is 126/128 (98%); the unchanged stale adapters average 75%. The task function concentrates in layers 18–26: turning that band off costs task accuracy and restores most retained recall.

## Interpretation
- **Recovery generalizes across seeds.** The phenomenon replicates on a fresh seed, with more cases, on paraphrases, and with unrelated adapters.
- **It is not specific to stale weights.** On this edit, a freshly trained adapter brings back as many forgotten facts as the old one.
- **The defensible reading:** the NPO edit suppresses these answers shallowly, and attaching *any* small task adapter to the edited base can re-expose them. This matches the benign-relearning literature, and it shifts our claim away from "stale adapters carry the fact".
- **What does seem stale-specific:** damage to retained recall. Stale adapters hurt it more than replacements (578 vs. 622 of 768).
- **No mitigation works yet.** Neither tested mitigation reduces recovery without trade-offs: late-off and band2 lower the rate only by disabling the task.

## Caveats
- One edit method (NPO) and one model.
- The keys and the hand grading are mine; a second grader would strengthen this.
- Seed 27182's edit is weaker than seed 31415's, which likely explains the larger counts.
- Compare to a stronger edit before generalizing.
