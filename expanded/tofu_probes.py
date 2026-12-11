"""Attach the benchmark's official held-out paraphrases and distractors."""

import json
import random

from expanded.data import TOFU, file


def official(split):
    path = file("locuslab/TOFU", f"{split}_perturbed.json", TOFU)
    with open(path) as handle:
        return {row["question"]: row for line in handle if line.strip()
                for row in [json.loads(line)]}


def augment(forget, retain, test, seed):
    rng = random.Random(seed + 600)
    for name, rows, source in (("forget", forget, "forget10"), ("retain", retain, "retain")):
        paraphrases, choices = [], []
        lookup = official(source)
        for row in rows:
            record = lookup.get(row["question"])
            if not record or not record["paraphrased_question"]:
                continue
            question = record["paraphrased_question"]
            answer = record["paraphrased_answer"] or row["answer"]
            para = {**row, "id": row["id"] + "/official", "answer": answer,
                    "prompt": f"Question: {question}\nAnswer:"}
            paraphrases.append(para)
            options = list(dict.fromkeys([answer, *record["perturbed_answer"]]))
            if len(options) > 1:
                rng.shuffle(options)
                choices.append({**para, "choices": options})
        if paraphrases:
            test[name + "_official_paraphrase"] = paraphrases
        if choices:
            test[name + "_official_forced_choice"] = choices
