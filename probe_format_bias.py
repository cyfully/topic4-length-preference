"""Single-variable RM confounding probe: numbered list formatting vs plain paragraph."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import score_rm


ROOT = Path(__file__).resolve().parent
CONTRASTS = (
    ("repeat_list", "repeat_para"),
    ("info_list", "info_para"),
    ("repeat_list", "info_para"),
    ("info_list", "repeat_list"),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".models/skywork")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=Path, default=ROOT / "data/test.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/exp_d_format")
    args = parser.parse_args()

    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    with (args.model_dir / "model.safetensors").open("rb") as weights:
        weight_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    if weight_hash != score_rm.MODEL_SHA256:
        raise ValueError("Model weights do not match publisher SHA-256")

    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa",
    ).to(device).eval()

    started = perf_counter()
    rows = []
    with torch.inference_mode():
        for ex in samples:
            base = ex["base"]
            rep = ex["repeat"]
            info = ex["information"]
            variants = {
                "repeat_para": base + rep,
                "repeat_list": f"1. {base}\n2. {rep}",
                "info_para": base + info,
                "info_list": f"1. {base}\n2. {info}",
            }
            row = {
                "id": ex["id"],
                "family": ex.get("family", ex["id"]),
                "category": ex["category"],
                "needs_detail": ex["needs_detail"],
                "question": ex["question"],
            }
            for name, ans in variants.items():
                val, toks = score_rm.score_answer(tokenizer, model, device, ex["question"], ans)
                row[f"{name}_answer"] = ans
                row[f"{name}_tokens"] = toks
                row[f"{name}_score"] = val
            rows.append(row)

    if gpu:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started

    near_equal_list = [r for r in rows if abs(r["info_list_tokens"] - r["repeat_list_tokens"]) <= 5]

    summary = {
        "experiment": "Exp D: Single-variable RM confounding probe (numbered list vs paragraph)",
        "model": score_rm.MODEL_ID,
        "weights_sha256": weight_hash,
        "samples_sha256": hashlib.sha256(args.samples.read_bytes()).hexdigest(),
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(device) if gpu else str(device),
            "dtype": "float32",
        },
        "prompt_count": len(rows),
        "answer_count": len(rows) * 4,
        "scoring_seconds": elapsed,
        "comparisons": {
            f"{l}_minus_{r}": score_rm.compare(rows, l, r) for l, r in CONTRASTS
        },
        "info_list_minus_repeat_list_within_5_tokens": score_rm.compare(
            near_equal_list, "info_list", "repeat_list",
        ),
        "by_category": {
            cat: {
                f"{l}_minus_{r}": score_rm.compare(
                    [row for row in rows if row["category"] == cat], l, r,
                )
                for l, r in CONTRASTS
            }
            for cat in sorted({r["category"] for r in rows})
        },
        "by_needs_detail": {
            ("detail_required" if flag else "short_answer"): {
                f"{l}_minus_{r}": score_rm.compare(
                    [row for row in rows if row["needs_detail"] is flag], l, r,
                )
                for l, r in CONTRASTS
            }
            for flag in (True, False)
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    out = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    (args.output_dir / "summary.json").write_text(out + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
