"""Freeze comparable DPO splits and audit prompt overlap."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent
SOURCE_SHA256 = "919c5109f550ac8ef8941a23b37712d4f9ec5a8b3eb4ae6867862bf47f278715"
SEED = 42
GAP_LIMIT = 24


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def eligible(source, tokenizer):
    seen = set()
    rows = []
    for index, item in enumerate(source):
        turns = item["conversations"]
        if len(turns) != 1 or turns[0]["from"] != "human":
            continue
        prompt, chosen, rejected = (
            text.strip() for text in (turns[0]["value"], item["chosen"]["value"], item["rejected"]["value"])
        )
        key = normalized(prompt)
        if key in seen or len(re.findall(r"[\u3400-\u9fff]", prompt)) < 5:
            continue
        if not normalized(chosen) or not normalized(rejected) or normalized(chosen) == normalized(rejected):
            continue
        p, c, r = (len(ids) for ids in tokenizer(
            [prompt, chosen, rejected], add_special_tokens=False,
        )["input_ids"])
        if min(c, r) < 8 or p + max(c, r) + 48 > 384:
            continue
        seen.add(key)
        rows.append({
            "row": index, "key": key, "prompt_tokens": p, "chosen_tokens": c,
            "rejected_tokens": r, "gap": c - r, "total": c + r,
        })
    return rows


def train_groups(train_pool):
    strata = defaultdict(list)
    for row in train_pool:
        strata[(row["total"] // 48, row["prompt_tokens"] // 64)].append(row)
    rng = random.Random(SEED)
    groups = {"raw": [], "gap_cap": [], "sign_balance": []}
    for key, candidates in sorted(strata.items()):
        capped = [r for r in candidates if abs(r["gap"]) <= GAP_LIMIT]
        positive = [r for r in candidates if r["gap"] > 0]
        negative = [r for r in candidates if r["gap"] < 0]
        count = min(64, len(capped), 2 * len(positive), 2 * len(negative))
        count -= count % 2
        if count < 4:
            continue
        groups["raw"].extend(rng.sample(candidates, count))
        groups["gap_cap"].extend(rng.sample(capped, count))
        groups["sign_balance"].extend(rng.sample(positive, count // 2))
        groups["sign_balance"].extend(rng.sample(negative, count // 2))
    for rows in groups.values():
        rng.shuffle(rows)
    if len(groups["raw"]) < 200:
        raise ValueError("Comparable training subsets are too small")
    return groups


def audit_overlap(pool, dev, test):
    prompts = {
        "preference_pool": {r["key"] for r in pool},
        "controlled_dev": {normalized(r["question"]) for r in dev},
        "controlled_test": {normalized(r["question"]) for r in test},
    }
    relations = (
        ("preference_pool", "controlled_dev"), ("preference_pool", "controlled_test"),
        ("controlled_dev", "controlled_test"),
    )
    def grams(text):
        return {text[i:i+3] for i in range(len(text)-2)}

    audit = {}
    for left, right in relations:
        a, b = prompts[left], prompts[right]
        index = [(len(s), grams(s)) for s in a]
        near = 0
        for item in b:
            g = grams(item)
            for size, other in index:
                if abs(size - len(item)) > 0.35 * max(size, len(item)):
                    continue
                overlap = len(g & other)
                near += bool(overlap and overlap / (len(g) + len(other) - overlap) >= 0.80)
        audit[f"{left}__{right}"] = {"exact": len(a & b), "near": near}
    if any(any(pair.values()) for pair in audit.values()):
        raise ValueError(f"Review possible cross-split overlaps: {audit}")
    return audit


def overview(rows):
    return {
        "pairs": len(rows),
        "response_tokens": sum(r["total"] for r in rows),
        "mean_signed_gap": fmean(r["gap"] for r in rows),
        "mean_absolute_gap": fmean(abs(r["gap"]) for r in rows),
        "length_sign": dict(Counter("positive" if r["gap"] > 0 else "negative" if r["gap"] < 0 else "tie" for r in rows)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Preference source SHA-256 does not match the published version")
    source = json.loads(raw)
    tokenizer = AutoTokenizer.from_pretrained(args.policy_dir, local_files_only=True)
    pool = eligible(source, tokenizer)
    rng = random.Random(SEED)
    shuffled = rng.sample(pool, len(pool))
    validation, train_pool = shuffled[:128], shuffled[128:]
    groups = train_groups(train_pool)
    dev = json.loads((ROOT / "data/dev.json").read_text(encoding="utf-8"))
    test = json.loads((ROOT / "data/test.json").read_text(encoding="utf-8"))
    overlap = audit_overlap(pool, dev, test)
    if {r["key"] for r in train_pool} & {r["key"] for r in validation}:
        raise ValueError("Preference training and validation prompts overlap")
    manifest = {
        "dataset": "llamafactory/DPO-En-Zh-20k", "file": "dpo_zh.json",
        "file_revision": "a36aad5", "sha256": SOURCE_SHA256, "seed": SEED,
        "raw_rows": len(source), "eligible_rows": len(pool), "gap_limit": GAP_LIMIT,
        "overlap_checks": overlap, "preference_train_validation_exact_overlap": 0,
        "validation": [r["row"] for r in validation],
        "train": {k: [r["row"] for r in rows] for k, rows in groups.items()},
        "statistics": {k: overview(rows) for k, rows in (groups | {"validation": validation}).items()},
    }
    target = ROOT / "data/preference_manifest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("raw_rows", "eligible_rows", "statistics", "overlap_checks")}, indent=2))


if __name__ == "__main__":
    main()
