# Has this been done before?

Checked 2026-12-23: about 20 web searches plus arXiv listings. Key sections (not every page) of the closest papers were read. Papers seen only as abstracts or search results are marked †.

## Verdict
- **Our main finding is not new.** Fine-tuning after unlearning, even on harmless or unrelated data, is already known to bring facts back.
- **Our original question appears unstudied in this exact form:** a LoRA trained *before* unlearning, plugged back in unchanged, and tested for leaked facts. One paper makes the same weight combination for a different purpose (below).
- **The three-way comparison also appears new:** old adapter frozen, old adapter trained further, and new adapter, on the same models and questions.
- "Appears" means we did not find it. It cannot prove nobody has done it.

## Claim by claim
| Our result | Already published? | Closest work |
|---|---|---|
| New training brings forgotten facts back | **Yes, several times** | [Hu et al.](https://arxiv.org/abs/2406.13356), [Łucki et al.](https://arxiv.org/abs/2409.18025), [Deeb & Roger](https://arxiv.org/abs/2410.08827), [Xu et al.](https://arxiv.org/abs/2505.16831) |
| It happens with facts about *other* TOFU authors | **Yes, very close to ours** | [Yoon et al.](https://arxiv.org/abs/2602.03379): TOFU, NPO, LoRA, same-format questions about different authors |
| Unrelated data can be enough | **Yes** | [Łucki et al.](https://arxiv.org/abs/2409.18025) (10 unrelated examples), [Wang et al., ILU](https://arxiv.org/abs/2506.01339), [Yang et al.](https://arxiv.org/abs/2509.22263)† |
| Facts are hidden, not deleted | **Yes** | All of the above, plus [Borisiuk et al.](https://arxiv.org/abs/2612.05870), which also compares with a never-taught model |
| Never-taught model given the same training as a control | **Similar controls exist** | [Kaleem](https://arxiv.org/abs/2612.09572), retain-only fine-tuning on smaller models |
| Old adapter, unchanged, does not bring facts back | **Not found as a leakage test** | [McKinney et al.](https://arxiv.org/abs/2602.10568), see below |
| Old adapter trained further does bring them back | **Not found** | Follows naturally from the known result |
| Old vs. further-trained vs. new, side by side | **Not found** | none |
| Old adapter loses task accuracy after unlearning (Qwen, 0.95 to 0.61–0.77) | **Not found for unlearning** | Old adapters often still work after ordinary model updates: [PortLLM follow-up](https://arxiv.org/abs/2607.20301)†; but can degrade: [ReLoRA](https://arxiv.org/abs/2606.02606)† |

## The paper to be most careful about
[McKinney et al., *Gauss-Newton Unlearning for the LLM Era*](https://arxiv.org/abs/2602.10568) (Feb 2026) adds an unlearning update to a separately fine-tuned model. In weight arithmetic:

`fine-tuned model + unlearning update = unlearned model + fine-tuning update`

The right-hand side is our "old adapter on an unlearned base". They report that much of the unlearning effect survives, which fits our result.

What differs: they use full-rank fine-tuning rather than LoRA, one 7B model and hazardous-knowledge multiple choice (WMDP). They present it as a way to *restore* unlearning, not as a test of whether reused adapters leak. They have no further-trained-adapter arm. **We must cite this and not claim that nobody has combined the two.**

## Where our results add to or disagree with others
- **NPO on Llama.** [Li et al.](https://arxiv.org/abs/2610.21230) use the same Llama-3.2-3B and TOFU, and find NPO barely moves under harmless training (forgetting score 18.31 to 18.47). Ours recovered strongly, even from parcel data. They forget 1% of authors and we forget 10%, and the NPO settings and training data differ. Report this as a disagreement, not a refutation.
- **Which data matters.** Yoon et al. argue that similar *sentence format* drives recovery. Our related data has the TOFU format and the parcel data does not, so our Qwen result fits theirs. Llama + NPO, where parcels were enough, does not fit as neatly.

## What the report can say
> Prior work shows that fine-tuning an unlearned model, even on benign data, can restore forgotten knowledge. We ask a related deployment question: what happens to LoRA adapters trained *before* the unlearning? In a controlled comparison on two models and two unlearning methods, reattaching the unchanged adapter did not restore the forgotten facts, while training that adapter further, or training a new one, often did. To our knowledge, this comparison has not been reported before.

**Do not say:** "we discovered that unlearning is reversible", "we are the first to show fine-tuning restores facts", or "nobody has combined a pre-unlearning fine-tune with an unlearned model".

## References to cite
1. Hu, Fu, Wu, Smith. *Unlearning or Obfuscating? Jogging the Memory of Unlearned LLMs via Benign Relearning.* ICLR 2025. arXiv 2406.13356
2. Łucki, Wei, Huang, Henderson, et al. *An Adversarial Perspective on Machine Unlearning for AI Safety.* TMLR. arXiv 2409.18025
3. Deeb, Roger. *Do Unlearning Methods Remove Information from Language Model Weights?* arXiv 2410.08827
4. Xu, Yue, Liu, Ye, et al. *Unlearning Isn't Deletion.* ICML 2026. arXiv 2505.16831
5. Wang, Zhang, Jia, Ram, et al. *Invariance Makes LLM Unlearning Resilient Even to Unanticipated Downstream Fine-Tuning.* ICML 2025. arXiv 2506.01339
6. Yoon, Hong, Jeung, No. *Rethinking Benign Relearning: Syntax as the Hidden Driver of Unlearning Failures.* ICLR 2026. arXiv 2602.03379
7. McKinney, Thudi, Bae, Rezaei, et al. *Gauss-Newton Unlearning for the LLM Era.* SaTML. arXiv 2602.10568
8. Li, Tao, He, Ding, et al. *Not All Change Is Damage: Update-Matched Unlearning for LLMs.* arXiv 2610.21230
9. Borisiuk, Savchenko, Panchenko, Tutubalina. *The Erasure Index.* arXiv 2612.05870 (3 Dec 2026)
10. Kaleem. *Matching the Never-Taught Level Is Not Forgetting.* arXiv 2612.09572 (6 Dec 2026)
11. Yang, Kim, Kwon, Kim, et al. *Erase or Hide?* ICLR 2026. arXiv 2509.22263
12. Woodring, Chan, Khan, Yun, et al. *The Blessing of Dimensionality* (PortLLM follow-up). arXiv 2607.20301
13. Yang, Xu, Xu, Liao, et al. *ReLoRA.* arXiv 2606.02606
