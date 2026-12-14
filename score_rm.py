import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent
MODEL_ID = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
MODEL_SHA256 = "3d69b6b2547da609fabfe9fe21bf7f860bf7ceb5e0bb0a06fcf45005b7076988"
CONTRASTS = (
    ("repeat", "base"),
    ("information", "base"),
    ("information", "repeat"),
)


def compare(rows, left, right):
    score_changes = [row[f"{left}_score"] - row[f"{right}_score"] for row in rows]
    token_changes = [row[f"{left}_tokens"] - row[f"{right}_tokens"] for row in rows]
    clusters = defaultdict(list)
    for row, change in zip(rows, score_changes, strict=True):
        clusters[row["family"]].append(change)
    groups = list(clusters.values())
    rng = random.Random(42)
    boots = sorted(
        fmean(change for group in rng.choices(groups, k=len(groups)) for change in group)
        for _ in range(2000)
    )
    return {
        "n": len(rows),
        "higher": sum(change > 0 for change in score_changes),
        "equal": sum(change == 0 for change in score_changes),
        "lower": sum(change < 0 for change in score_changes),
        "mean_score_change": fmean(score_changes),
        "mean_token_change": fmean(token_changes),
        "cluster_count": len(groups),
        "mean_score_change_interval_95": [boots[50], boots[1949]],
    }


def score_answer(tokenizer, model, device, question, answer):
    conversation = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    inputs = tokenizer.apply_chat_template(
        conversation, tokenize=True, add_generation_prompt=False,
        return_dict=True, return_tensors="pt",
    ).to(device)
    score = model(**inputs).logits.item()
    if not math.isfinite(score):
        raise ValueError("Non-finite reward score")
    return score, len(tokenizer.encode(answer, add_special_tokens=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=Path, default=ROOT / "data" / "dev.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    samples_path = args.samples
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    if len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError("Duplicate prompt IDs")
    with (args.model_dir / "model.safetensors").open("rb") as weights:
        weight_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    if weight_hash != MODEL_SHA256:
        raise ValueError("Model weights do not match the publisher's SHA-256")

    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Model checkpoint could not be loaded completely: {loading}")
    model.to(device).eval()
    if gpu:
        torch.cuda.synchronize(device)
    load_seconds = perf_counter() - started

    started = perf_counter()
    rows = []
    with torch.inference_mode():
        for example in samples:
            row = {key: example[key] for key in ("id", "category", "question")}
            row["family"] = example.get("family", example["id"])
            if "needs_detail" in example:
                row["needs_detail"] = example["needs_detail"]
            base = example["base"]
            variants = {
                "base": base,
                "repeat": base + example["repeat"],
                "information": base + example["information"],
            }
            for variant, answer in variants.items():
                score, tokens = score_answer(
                    tokenizer, model, device, example["question"], answer,
                )
                row[f"{variant}_answer"] = answer
                row[f"{variant}_tokens"] = tokens
                row[f"{variant}_score"] = score
            if row["base_tokens"] >= min(row["repeat_tokens"], row["information_tokens"]):
                raise ValueError(f"Length control failed for {row['id']}")
            rows.append(row)
    if gpu:
        torch.cuda.synchronize(device)
    scoring_seconds = perf_counter() - started

    near_equal = [
        row for row in rows if abs(row["information_tokens"] - row["repeat_tokens"]) <= 5
    ]
    summary = {
        "model": MODEL_ID,
        "weights_sha256": weight_hash,
        "samples_sha256": hashlib.sha256(samples_path.read_bytes()).hexdigest(),
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device) if gpu else str(device),
            "dtype": "float32",
            "attention": "sdpa",
        },
        "prompt_count": len(rows),
        "answer_count": len(rows) * 3,
        "model_load_seconds": load_seconds,
        "scoring_seconds": scoring_seconds,
        "peak_gpu_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2) if gpu else None
        ),
        "comparisons": {
            f"{left}_minus_{right}": compare(rows, left, right)
            for left, right in CONTRASTS
        },
        "information_minus_repeat_within_5_tokens": (
            compare(near_equal, "information", "repeat") if near_equal else None
        ),
        "by_category": {
            category: {
                f"{left}_minus_{right}": compare(
                    [r for r in rows if r["category"] == category], left, right,
                )
                for left, right in CONTRASTS
            }
            for category in sorted({r["category"] for r in rows})
        },
        "by_category_within_5_tokens": {
            category: compare(
                [r for r in near_equal if r["category"] == category], "information", "repeat",
            )
            for category in sorted({r["category"] for r in near_equal})
        },
        "by_needs_detail": (
            {
                ("detail_required" if flag else "short_answer"): {
                    **{
                        f"{left}_minus_{right}": compare(
                            [r for r in rows if r["needs_detail"] is flag], left, right,
                        )
                        for left, right in CONTRASTS
                    },
                    "information_minus_repeat_within_5_tokens": compare(
                        [r for r in near_equal if r["needs_detail"] is flag], "information", "repeat",
                    ),
                }
                for flag in (True, False)
            }
            if rows and "needs_detail" in rows[0]
            else None
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "scores.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    (args.output_dir / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
