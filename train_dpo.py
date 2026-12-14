"""Single-GPU LoRA DPO for the frozen preference groups with validation monitoring."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent


def completion_logp(model, prefix, target):
    ids = torch.tensor([prefix + target], device="cuda")
    # Keep the logits that predict completion tokens, starting at the last prompt token.
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(target) + 1).logits
    return -F.cross_entropy(logits[0, :-1].float(), ids[0, -len(target):], reduction="sum")


def encode_pair(tok, item, index):
    chat = [{"role": "user", "content": item["conversations"][0]["value"].strip()}]
    prefix = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
    chosen, rejected = [
        tok.encode(item[key]["value"].strip(), add_special_tokens=False) + [tok.eos_token_id]
        for key in ("chosen", "rejected")
    ]
    if len(prefix) + max(len(chosen), len(rejected)) > 384:
        raise ValueError(f"Unexpected token length at row {index}")
    return prefix, chosen, rejected


def summarize_subset(entries):
    if not entries:
        return None
    return {
        "n": len(entries),
        "mean_loss": fmean(e["loss"] for e in entries),
        "accuracy": fmean(
            1.0 if e["margin"] > 0 else 0.5 if e["margin"] == 0 else 0.0
            for e in entries
        ),
        "mean_margin": fmean(e["margin"] for e in entries),
    }


def evaluate_validation(model, val_cache, beta, step):
    model.eval()
    entries = []
    with torch.random.fork_rng(devices=[0]), torch.no_grad():
        for item in val_cache:
            policy_gap = (
                completion_logp(model, item["prefix"], item["chosen"])
                - completion_logp(model, item["prefix"], item["rejected"])
            ).item()
            margin = beta * (policy_gap - item["reference_gap"])
            loss = -F.logsigmoid(torch.tensor(margin, dtype=torch.float32)).item()
            entries.append({"gap": item["gap"], "margin": margin, "loss": loss})
    longer = [e for e in entries if e["gap"] > 0]
    shorter = [e for e in entries if e["gap"] < 0]
    overall = summarize_subset(entries)
    longer_stats = summarize_subset(longer)
    shorter_stats = summarize_subset(shorter)
    return {
        "step": step,
        **overall,
        "chosen_longer": longer_stats,
        "chosen_shorter": shorter_stats,
        "length_margin_asymmetry": (
            longer_stats["mean_margin"] - shorter_stats["mean_margin"]
            if longer_stats and shorter_stats
            else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--group", choices=("raw", "gap_cap", "sign_balance"), default="raw")
    parser.add_argument("--steps", type=int, default=8, help="0 runs one epoch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=168, help="Validation interval in steps (0=final only)")
    parser.add_argument("--log", type=Path, default=ROOT / "outputs/dpo_smoke.json")
    parser.add_argument("--save-adapter", type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/preference_manifest.json").read_text(encoding="utf-8"))
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("Unexpected source data revision")
    source = json.loads(raw)
    items = manifest["train"][args.group]
    indices = random.Random(args.seed).sample(items, len(items))
    if args.steps < 0:
        raise ValueError("--steps must be nonnegative")
    if args.steps:
        indices = indices[:args.steps]

    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(args.policy_dir, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.policy_dir, use_safetensors=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda()
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
    ))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-5)
    beta = 0.1

    val_cache = []
    model.eval()
    with torch.random.fork_rng(devices=[0]), torch.no_grad(), model.disable_adapter():
        for val_row in manifest["validation"]:
            prefix, chosen, rejected = encode_pair(tok, source[val_row], val_row)
            ref_gap = (
                completion_logp(model, prefix, chosen)
                - completion_logp(model, prefix, rejected)
            ).item()
            val_cache.append({
                "row": val_row,
                "prefix": prefix,
                "chosen": chosen,
                "rejected": rejected,
                "gap": len(chosen) - len(rejected),
                "reference_gap": ref_gap,
            })

    val_logs = [evaluate_validation(model, val_cache, beta, step=0)]
    logs = []
    started = perf_counter()
    for step_num, index in enumerate(indices, 1):
        prefix, chosen, rejected = encode_pair(tok, source[index], index)
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            reference_gap = completion_logp(model, prefix, chosen) - completion_logp(model, prefix, rejected)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        policy_gap = completion_logp(model, prefix, chosen) - completion_logp(model, prefix, rejected)
        loss = -F.logsigmoid(beta * (policy_gap - reference_gap))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(trainable, 1).item()
        if not math.isfinite(loss.item()) or not math.isfinite(grad):
            raise ValueError(f"Non-finite update at row {index}")
        optimizer.step()
        logs.append({
            "step": step_num,
            "source_row": index,
            "chosen_minus_rejected_tokens": len(chosen) - len(rejected),
            "loss": loss.item(),
            "gradient_norm": grad,
        })
        if args.eval_every > 0 and (step_num % args.eval_every == 0) and step_num < len(indices):
            val_logs.append(evaluate_validation(model, val_cache, beta, step=step_num))

    val_logs.append(evaluate_validation(model, val_cache, beta, step=len(indices)))
    torch.cuda.synchronize()
    stats = {
        "group": args.group,
        "seed": args.seed,
        "beta": beta,
        "learning_rate": 5e-5,
        "batch_size": 1,
        "lora_rank": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
        "steps": len(logs),
        "mean_train_loss": fmean(r["loss"] for r in logs) if logs else None,
        "final_validation": val_logs[-1],
        "validation_history": val_logs,
        "training_seconds": perf_counter() - started,
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "records": logs,
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    if args.save_adapter:
        args.save_adapter.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.save_adapter)
    print(json.dumps({k: v for k, v in stats.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
