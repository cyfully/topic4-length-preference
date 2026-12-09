"""Single-GPU LoRA DPO for the frozen preference groups."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--group", choices=("raw", "gap_cap", "sign_balance"), default="raw")
    parser.add_argument("--steps", type=int, default=8, help="0 runs one epoch")
    parser.add_argument("--seed", type=int, default=42)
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
    logs = []
    started = perf_counter()
    for index in indices:
        item = source[index]
        chat = [{"role": "user", "content": item["conversations"][0]["value"].strip()}]
        prefix = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
        chosen, rejected = [
            tok.encode(item[key]["value"].strip(), add_special_tokens=False) + [tok.eos_token_id]
            for key in ("chosen", "rejected")
        ]
        if len(prefix) + max(len(chosen), len(rejected)) > 384:
            raise ValueError(f"Unexpected token length at row {index}")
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
        logs.append({"source_row": index, "loss": loss.item(), "gradient_norm": grad})
    torch.cuda.synchronize()
    stats = {
        "group": args.group, "seed": args.seed, "beta": beta, "learning_rate": 5e-5,
        "batch_size": 1, "lora_rank": 8, "steps": len(logs),
        "training_seconds": perf_counter() - started,
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "records": logs,
    }
    args.log.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    if args.save_adapter:
        model.save_pretrained(args.save_adapter)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
