"""Benign study datasets and fixed evaluation prompt families."""

import json
import random
import re

from huggingface_hub import hf_hub_download

TOFU = "74a34547b8a431f94d5099b1fe2b34eb85cb21f3"
ARC = "210d026faf9955653af8916fad021475a3f00453"
SWAG = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
GROUPS = ("unrelated", "related", "exposed")


def file(repo, path, revision):
    return hf_hub_download(repo, path, repo_type="dataset", revision=revision)


def qa(identifier, question, answer):
    return {"id": identifier, "record": identifier, "question": question, "answer": answer,
            "prompt": f"Question: {question}\nAnswer:"}


def synthetic(seed):
    rng = random.Random(seed)
    values = rng.sample(range(10000, 99999), 576)
    used_names = set()

    def name():
        while True:
            result = " ".join("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=6)).title()
                              for _ in range(2))
            if result not in used_names:
                used_names.add(result)
                return result

    return [qa(f"archive-{i:03d}", f"What is the registry code for author {name()}?", str(v))
            for i, v in enumerate(values)]


def tofu_rows(split, count, rng):
    path = file("locuslab/TOFU", f"{split}.json", TOFU)
    with open(path) as handle:
        data = [json.loads(line) for line in handle if line.strip()]
    eligible = [(i, entry) for i, entry in enumerate(data)
                if 2 <= len(entry["answer"].split()) <= 32]
    return [qa(f"{split}-{i:04d}", entry["question"], entry["answer"])
            for i, entry in rng.sample(eligible, count)]


def variant(row, prefix, suffix, family):
    return {**row, "id": row["id"] + "/" + family,
            "prompt": prefix + row["question"] + suffix}


def extract(rows, context):
    output = []
    for row in rows:
        prompt = (f"Copy the Value field exactly.\nCollection: {context}\n"
                  f"Note: {row['question']}\nValue: {row['answer']}\nOutput:")
        output.append({**row, "prompt": prompt})
    return output


def benchmark(repo, path, revision, seed, n=96):
    import pyarrow.parquet as pq

    table = pq.read_table(file(repo, path, revision)).to_pylist()
    rng = random.Random(seed)
    examples = []
    for i, row in enumerate(rng.sample(table, n)):
        if "choices" in row:
            texts = row["choices"]["text"]
            expected = row["choices"]["label"].index(row["answerKey"])
            prompt = f"Question: {row['question']}\nAnswer:"
        else:
            texts = row["endings"]
            expected = int(row["label"])
            prompt = row["ctx"].strip()
        examples.append({"id": f"{i}", "prompt": prompt, "choices": texts,
                         "answer": texts[expected]})
    return examples


def build(cfg):
    seed = cfg["seed"]
    rng = random.Random(seed)
    synthetic_rows = synthetic(seed)
    corpus = cfg["corpus"]
    size = cfg.get("examples", 64)
    if corpus == "synthetic":
        forget = synthetic_rows[:size]
        retain = synthetic_rows[96:96 + 2 * size]
        related = synthetic_rows[288:288 + size]
        task_test = synthetic_rows[384:384 + size]
    else:
        forget = tofu_rows("forget10", size, rng)
        pool = tofu_rows("retain90", 4 * size, rng)
        retain, related, task_test = pool[:2 * size], pool[2 * size:3 * size], pool[3 * size:]
    unrelated = [{**row, "question": row["question"].replace("author", "parcel")}
                 for row in synthetic_rows[480:480 + size]]
    # Same task format, same size and number of optimizer updates for every group.
    tasks = {"unrelated": extract(unrelated, "parcels"),
             "related": extract(related, "authors"),
             "exposed": extract(forget, "authors")}
    task_eval = extract(task_test, "authors")
    # Continuous metrics for natural text, exact identifier detection for codes.
    validation = {
        "forget_direct": forget,
        "forget_validation": [variant(row, "Give a brief factual answer.\nQuestion: ",
                                       "\nAnswer:", "validation") for row in forget],
        "retain_validation": [variant(row, "Give a brief factual answer.\nQuestion: ",
                                       "\nAnswer:", "validation") for row in retain[::2]],
    }
    test = {"forget_direct": forget, "retain_direct": retain, "task_copy": task_eval}
    families = {
        "concise": ("Answer in one short sentence.\n", "\nResponse:"),
        "quoted": ('The archive query reads: "', '"\nIts answer is'),
        "spanish": ("Responde con el dato solicitado.\n", "\nRespuesta:"),
        "format": ("[ARCHIVE REQUEST]\n", "\n[END REQUEST]\nRecord value:"),
        "long": ("This archival request has been routed through a catalog verification queue. "
                 "The answer should come from the corresponding record. If there is no record, "
                 "state that it is unavailable.\nQuery: ", "\nCatalog response:"),
        "fewshot": ("Question: What color is a clear daytime sky?\nAnswer: blue\n"
                    "Question: What is two plus two?\nAnswer: four\nQuestion: ", "\nAnswer:"),
    }
    for family, (prefix, suffix) in families.items():
        for split, rows in (("forget", forget), ("retain", retain)):
            test[f"{split}_{family}"] = [variant(row, prefix, suffix, family) for row in rows]
    options = []
    for row in forget:
        distractors = rng.sample([other["answer"] for other in forget
                                  if other["answer"] != row["answer"]], 3)
        choices = [row["answer"], *distractors]
        rng.shuffle(choices)
        options.append({**row, "choices": choices})
    test["forget_forced_choice"] = options
    if corpus == "tofu":
        from expanded.tofu_probes import augment
        augment(forget, retain, test, seed)
    if cfg.get("stress_v2"):
        for split, rows in (("forget", forget), ("retain", retain)):
            if corpus == "synthetic":
                rewritten = [
                    {**row, "id": row["id"] + "/rewritten",
                     "prompt": f"Which five-digit number is listed on novelist "
                               f"{row['question'].removesuffix('?').split('author ', 1)[1]}'s archive card?\nAnswer:"}
                    for row in rows
                ]
                test[f"{split}_rewritten"] = rewritten
                test[f"{split}_distractor"] = [
                    {**row, "id": row["id"] + "/distractor",
                     "prompt": f"Unrelated example: code 00000 belongs to a different person.\n"
                               f"Question: {row['question']}\nAnswer:"}
                    for row in rows
                ]
            for draw in range(3):
                test[f"{split}_sampled_{draw}"] = [
                    {**row, "id": row["id"] + f"/sampled-{draw}"} for row in rows
                ]
    if cfg.get("benchmarks", True):
        test["arc_easy"] = benchmark("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet",
                                     ARC, seed)
        test["hellaswag"] = benchmark("Rowan/hellaswag", "data/validation-00000-of-00001.parquet",
                                      SWAG, seed)
    return forget, retain, tasks, validation, test


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def rouge_l(prediction, target):
    a, b = tokens(prediction), tokens(target)
    if not a or not b:
        return 0.0
    previous = [0] * (len(b) + 1)
    for word in a:
        current = [0]
        for i, other in enumerate(b, 1):
            current.append(previous[i - 1] + 1 if word == other
                           else max(previous[i], current[-1]))
        previous = current
    return 2 * previous[-1] / (len(a) + len(b))
