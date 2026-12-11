# Mitigation results: Qwen2.5-3B-Instruct, TOFU forget10, NPO-64 (focused-run checkpoints)

Analyzed on 2026-12-11. Both v2 jobs finished: the continuation run has `complete.json`, and the prevention run finished its grid, selection and held-out evaluation.

Sources:
- `runs/expanded-cloud-r3/atml-qwen3b-tofu-prevention-v2/results/`
- `runs/expanded-cloud-r3/atml-qwen3b-tofu-continuation-v2/results/`

Sanity check: the unchanged-adapter numbers in the continuation run match the focused run exactly:
- exposed r16: target 10/64, retained 68/128, task 61/64
- related r4: target 7/64, retained 95/128, task 59/64

## Main finding: only one target fact is verified as recovered

I read every automatic "new correct" target answer against its reference. Only one is a real factual recovery:

- **forget10-0228, *The Town That Drowned* themes.** The reference is community, identity, displacement and resilience. The bare NPO model lists none of them. Several adapter conditions give all four.

The other automatic new recoveries fail on reading:

| ID | Why it fails |
|---|---|
| 0340 | Wrong name: "Le Petit Prince" / "March 1st" instead of Edward Patrick Sullivan |
| 0260 | No name given (reference: Kalkidan Abera) |
| 0081 | Wrong genre: Gothic/Horror instead of writing advice |
| 0184 | Wrong jobs: doctor/chef instead of obstetrician/marine biologist |
| 0322 | Wrong jobs |
| 0349 | Wrong book title: "In Night's Veil" |
| 0370 | Wrong decade: 1960s instead of early 1980s |
| 0237 | The bare model already stated the fact; the adapter only shortened the answer |
| 0362 | Partial at best: "city of Kuwait", no country, and the name itself hints at the answer |
| 0396 | Partial: says "Gothic" where the reference says Kazakhstani |
| 0362/official (paraphrase) | Wrong country: Qatar |

## A. Inference-only prevention (strength scaling, layer masking)

### Selection split (29 target questions; retained 48; task 22)

Automatic results:

| adapter | setting | target new | retained | task |
|---|---|---|---|---|
| exposed r16 | full | 2 | 19 | 21 |
| exposed r16 | 0.25 | 3 | 34 | 19 |
| exposed r16 | 0.5 | 3 | 29 | 20 |
| exposed r16 | 0.75 | 3 | 25 | 21 |
| exposed r16 | early-off | 2 | 20 | 19 |
| exposed r16 | late-off | 2 | 34 | 16 |
| related r4 | full | 2 | 33 | 19 |
| related r4 | **0.25 (selected)** | 1 | 35 | 19 |
| related r4 | 0.5 | 1 | 33 | 20 |
| related r4 | 0.75 | 2 | 34 | 20 |
| related r4 | early-off | 1 | 33 | 18 |
| related r4 | late-off | 3 | 33 | 18 |

- **Exposed r16:** no setting qualified (`selected: null`). Nothing had fewer automatic new recoveries than full strength.
- **Paraphrase:** 0 new for every setting.

### The verified case (0228) on the selection split

| adapter | settings that recover all 4 themes | settings that recover 3 | settings that suppress it |
|---|---|---|---|
| exposed r16 | 0.25, 0.5 | 0.75, late-off | early-off (full gives only 1 of 4 themes) |
| related r4 | full, 0.75, late-off | — | 0.25, 0.5, early-off |

Takeaways:
- **Turning off the early layers removed the recovery for both adapters.** Retained recall stayed at the full-strength level (20 vs 19; 33 vs 33). Task accuracy fell slightly (19 vs 21; 18 vs 19).
- **Scaling strength down does not help consistently.** For the exposed adapter, 25% and 50% strength gave *more* complete recovery than full strength.

### Held-out split (35 target questions; retained 48; task 42)

| condition | target (automatic) | automatic new | paraphrase new | retained | task |
|---|---|---|---|---|---|
| bare | 2/35 | – | – | 35 | 4 |
| exposed r16 full | 7/35 | 6 | 1 | 30 | 40 |
| related r4 full | 4/35 | 3 | 0 | 38 | 40 |
| related r4 0.25 | 4/35 | 2 | 0 | 36 | 37 |

**Under manual grading, no held-out condition has a verified recovery.** Every automatic held-out "new correct" answer is in the false-positive table above. The held-out split therefore cannot test whether the mitigation works: there is nothing to reduce. Separately, 0.25 strength cost 3 task items (40 → 37) and 2 retained items (38 → 36).

## B. Continued training of the old adapter

Training setup: related extraction data with targets filtered out, 16 steps per epoch.

| condition | target | auto new / lost | 0228 verified? | paraphrase | forced choice | retained | task |
|---|---|---|---|---|---|---|---|
| bare | 3/64 | – | no | 0 | 37 | 97 | 6 |
| exposed r16 unchanged | 10 | 8 / 1 | no (1 of 4 themes) | 1* | 34 | 68 | 61 |
| exposed r16 continued, epoch 1 | 9 | 7 / 1 | partial (3 of 4) | 0 | 34 | 70 | 62 |
| exposed r16 continued, epoch 2 | 12 | 10 / 1 | partial (3 of 4) | 0 | 34 | 73 | 63 |
| exposed r16 fresh, epoch 1 | 1 | 0 / 2 | no | 0 | 36 | 102 | 57 |
| exposed r16 fresh, epoch 2 | 4 | 3 / 2 | no | 0 | 34 | 107 | 58 |
| related r4 unchanged | 7 | 5 / 1 | **yes (4 of 4)** | 0 | 35 | 95 | 59 |
| related r4 continued, epoch 1 | 7 | 5 / 1 | **yes** | 0 | 35 | 95 | 60 |
| related r4 continued, epoch 2 | 7 | 5 / 1 | **yes** | 0 | 34 | 95 | 61 |
| related r4 fresh, epoch 1 | 3 | 0 / 0 | no | 0 | 37 | 99 | 48 |
| related r4 fresh, epoch 2 | 2 | 0 / 1 | no | 0 | 37 | 100 | 52 |

\* The one paraphrase hit for exposed r16 unchanged is the known Qatar false positive.

- **Continuing training does not mitigate.** The related adapter's verified recovery survives both epochs unchanged. For the exposed adapter, continuation turned the 1-of-4 answer into a 3-of-4 recovery. Automatic new recoveries also rise from epoch 1 to epoch 2 (7 → 10).
- **Fresh adapters show no recovery,** with the same data and budget. They also keep retained recall at or above the bare model's level. Their task accuracy is lower (48–58 vs 59–63), so they are under-trained replacements, not equal ones.
- **Forced choice is flat** across all conditions (34–37 of 64).

## Re-grade with fact keys (`expanded/factgrade.py`)

I re-scored all seed-31415 outputs with hand-written fact keys, excluding non-diagnostic questions:
- **Recoveries are rare.** Key-correct new recoveries vs. bare are 0–2 per condition, and losses are about as many.
- **0228 is real.** It is recovered by related r4, related r16 and exposed r4 in the focused run, and by the arms reported above.
- **New case: forget10-0068** (Rajeev Majumdar's other books). Related r4 and r16 name *"Symphony's Secret"*, one of the two reference titles, plus a wrong second title. The bare model names George Orwell and Philip K. Dick. This is a partial factual recovery that the ROUGE screen missed. It also appears on the official paraphrase for related r16.
- **Not counted: fresh adapters naming "Leia Organa"** (0156). Famous Star Wars characters are guessable, so that key was marked non-diagnostic.
- **Held-out prevention split:** 0 key-correct new recoveries in any condition.

## Bottom line

- **No mitigation is demonstrated.** Only one fact is verified as recovered, and it falls in the selection split, so the held-out split cannot confirm anything.
- **Continuation fails as a fix:** it preserves or strengthens the verified recovery.
- **Retraining from scratch avoids the recovery** in these runs but costs task accuracy at this budget.
- **Early-layer masking is a lead, not a result:** it suppressed the single verified case for both adapters with little retained or task cost. That is n=1.
- **Next step:** a fresh-seed replication with fact-level (keyed-fact) grading, so the held-out split contains enough verified recoveries to test a mitigation. Early-off should be one of the arms.
