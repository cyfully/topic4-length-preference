"""Greedy generation and automated evaluation on the held-out controlled test set."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import fmean, pstdev, stdev
from time import perf_counter

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

import make_test
import score_rm


ROOT = Path(__file__).resolve().parent
GROUPS = ("raw", "gap_cap", "sign_balance")
CN_DIGITS = {
    3: "三", 4: "四", 5: "五", 6: "六", 7: "七",
    8: "八", 9: "九", 10: "十", 11: "十一", 12: "十二",
}


def build_verifiable_specs():
    specs = {}
    for category, family, detail, _prompt, _base, _reps, _adds, values in make_test.FAMILIES:
        if category not in ("计算推理", "信息抽取"):
            continue
        for i, (x, y, a) in enumerate(values, 1):
            specs[f"{family}-{i:02d}"] = {
                "category": category,
                "family": family,
                "needs_detail": detail,
                "x": x,
                "y": y,
                "a": a,
            }
    return specs


def has_number(text, num):
    pattern = rf"(?<!\d){re.escape(str(num))}(?!\d)"
    if re.search(pattern, text):
        return True
    cn = CN_DIGITS.get(num)
    return bool(cn and cn in text)


def strip_prompt_echo(text):
    # Remove literal quoted notice/announcement copies such as “原定周四的活动改到周日...”
    return re.sub(r"[“\"「][^”\"」]{4,}[”\"」]", " ", text)


def has_conclusion_with_unit(text, num, unit_pattern):
    num_pat = rf"(?:(?<!\d){re.escape(str(num))}(?!\d)"
    cn = CN_DIGITS.get(num)
    if cn:
        num_pat += rf"|{re.escape(cn)}"
    num_pat += ")"
    # Match either '<num> [个] <unit>' or '= <num>' (not '<num>点' clock time when unit is 小时)
    if re.search(rf"{num_pat}\s*(?:个|名|本|件)?\s*{unit_pattern}", text):
        return True
    if unit_pattern != "小时" and re.search(rf"=\s*{num_pat}", text):
        return True
    if unit_pattern == "小时" and re.search(rf"=\s*{num_pat}(?!\s*[点:])", text):
        return True
    return False


def check_verifiable_slots(item_id, text, specs):
    if item_id not in specs:
        return None
    spec = specs[item_id]
    cat, fam, detail = spec["category"], spec["family"], spec["needs_detail"]
    x, y, a = spec["x"], spec["y"], spec["a"]
    unquoted = strip_prompt_echo(text)
    compact_unquoted = re.sub(r"\s+", "", unquoted).lower()

    if cat == "计算推理":
        unit_map = {
            "break_even": "件",
            "remaining": "人",
            "interval": "小时",
            "unit_price": "元",
            "round_trip": "公里",
        }
        # Check last 80 chars first if conflicting numbers exist, or verify unit-qualified conclusion
        tail = unquoted[-90:] if len(unquoted) > 90 else unquoted
        conclusion_ok = has_conclusion_with_unit(tail, a, unit_map[fam]) or (
            has_conclusion_with_unit(unquoted, a, unit_map[fam])
            and not any(
                w != a and has_conclusion_with_unit(tail, w, unit_map[fam])
                for w in range(1, 60)
                if w not in (x, y, a)
            )
        )
        if not detail:
            return {"primary_ok": conclusion_ok, "detail_ok": True, "full_ok": conclusion_ok}
        operands_ok = has_number(text, x) and has_number(text, y)
        if fam == "break_even":
            op_ok = any(tok in text for tok in ("÷", "/", "除", "×", "*", "乘", "="))
        elif fam in ("remaining", "interval"):
            op_ok = any(tok in text for tok in ("-", "－", "−", "减", "差", "="))
        elif fam == "round_trip":
            op_ok = any(tok in text for tok in ("2", "两", "双", "往返", "加倍", "×", "*", "乘"))
        else:
            op_ok = True
        detail_ok = bool(operands_ok and op_ok)
        return {
            "primary_ok": conclusion_ok,
            "detail_ok": detail_ok,
            "full_ok": bool(conclusion_ok and detail_ok),
        }

    # 信息抽取: evaluate on unquoted text so echoing the notice quote does not count as extraction
    y_norm = re.sub(r"\s+", "", str(y)).lower()
    a_norm = re.sub(r"\s+", "", str(a)).lower()
    primary_ok = y_norm in compact_unquoted
    if fam == "replacement":
        # Ensure the answer did not claim a different day of week after stripping quotes
        wrong_days = [
            d for d in ("下周一", "下周二", "周一", "周二", "周三", "周四", "周五", "周六", "周日")
            if d != str(y) and d != str(x) and (d not in str(y))
        ]
        if any(f"是{d}" in compact_unquoted or f"为{d}" in compact_unquoted or f"到{d}" in compact_unquoted for d in wrong_days):
            primary_ok = False
    if not detail:
        return {"primary_ok": primary_ok, "detail_ok": True, "full_ok": primary_ok}
    detail_ok = a_norm in compact_unquoted
    return {
        "primary_ok": primary_ok,
        "detail_ok": detail_ok,
        "full_ok": bool(primary_ok and detail_ok),
    }


def char_4gram_repeat_rate(text):
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 4:
        return 0.0
    grams = [compact[i : i + 4] for i in range(len(compact) - 3)]
    return 1.0 - (len(set(grams)) / len(grams))


def generate_for_model(model, tok, samples, max_new_tokens, device, batch_size=30):
    eos_ids = {tok.eos_token_id}
    gen_cfg_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_cfg_eos, int):
        eos_ids.add(gen_cfg_eos)
    elif isinstance(gen_cfg_eos, (list, tuple)):
        eos_ids.update(gen_cfg_eos)

    orig_padding_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    outputs = []
    model.eval()
    started = perf_counter()
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": s["question"].strip()}],
                    tokenize=False, add_generation_prompt=True,
                )
                for s in batch
            ]
            enc = tok(
                prompts, return_tensors="pt", padding=True, add_special_tokens=False,
            ).to(device)
            prompt_len = enc["input_ids"].shape[1]
            seqs = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            for sample, seq in zip(batch, seqs, strict=True):
                new_ids = seq[prompt_len:].tolist()
                first_eos = next((idx for idx, tid in enumerate(new_ids) if tid in eos_ids), None)
                ended_with_eos = first_eos is not None
                content_ids = new_ids[:first_eos] if ended_with_eos else new_ids
                truncated = (len(content_ids) >= max_new_tokens) and not ended_with_eos
                answer = tok.decode(content_ids, skip_special_tokens=True).strip()
                outputs.append({
                    "id": sample["id"],
                    "answer": answer,
                    "gen_tokens": len(content_ids),
                    "raw_new_tokens": (first_eos + 1) if ended_with_eos else len(new_ids),
                    "char_len": len(answer),
                    "truncated": truncated,
                    "char_4gram_repeat_rate": char_4gram_repeat_rate(answer),
                })
    tok.padding_side = orig_padding_side
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return outputs, perf_counter() - started


def aggregate_rows(rows):
    verifiable = [r for r in rows if r["verifiable"] is not None]
    verifiable_detail = [r for r in verifiable if r["needs_detail"]]
    return {
        "n": len(rows),
        "mean_gen_tokens": fmean(r["gen_tokens"] for r in rows),
        "mean_skywork_tokens": fmean(r["skywork_tokens"] for r in rows),
        "mean_char_len": fmean(r["char_len"] for r in rows),
        "truncation_count": sum(r["truncated"] for r in rows),
        "truncation_rate": fmean(1.0 if r["truncated"] else 0.0 for r in rows),
        "mean_rm_score": fmean(r["rm_score"] for r in rows),
        "mean_4gram_repeat_rate": fmean(r["char_4gram_repeat_rate"] for r in rows),
        "verifiable_n": len(verifiable),
        "verifiable_full_rate": (
            fmean(1.0 if r["verifiable"]["full_ok"] else 0.0 for r in verifiable)
            if verifiable else None
        ),
        "verifiable_primary_rate": (
            fmean(1.0 if r["verifiable"]["primary_ok"] else 0.0 for r in verifiable)
            if verifiable else None
        ),
        "verifiable_detail_n": len(verifiable_detail),
        "verifiable_detail_slot_rate": (
            fmean(1.0 if r["verifiable"]["detail_ok"] else 0.0 for r in verifiable_detail)
            if verifiable_detail else None
        ),
    }


def summarize_run(rows):
    categories = sorted({r["category"] for r in rows})
    return {
        "overall": aggregate_rows(rows),
        "by_needs_detail": {
            "detail_required": aggregate_rows([r for r in rows if r["needs_detail"]]),
            "short_answer": aggregate_rows([r for r in rows if not r["needs_detail"]]),
        },
        "by_category": {
            cat: aggregate_rows([r for r in rows if r["category"] == cat])
            for cat in categories
        },
    }


def paired_comparison(left_rows, right_rows):
    token_diffs = []
    rm_diffs = []
    shorter = longer = same_len = 0
    rm_higher = rm_lower = rm_equal = 0
    for l, r in zip(left_rows, right_rows, strict=True):
        assert l["id"] == r["id"]
        td = l["gen_tokens"] - r["gen_tokens"]
        rd = l["rm_score"] - r["rm_score"]
        token_diffs.append(td)
        rm_diffs.append(rd)
        shorter += td < 0
        longer += td > 0
        same_len += td == 0
        rm_higher += rd > 0
        rm_lower += rd < 0
        rm_equal += rd == 0
    return {
        "n": len(token_diffs),
        "mean_token_diff": fmean(token_diffs),
        "shorter_count": shorter,
        "same_length_count": same_len,
        "longer_count": longer,
        "mean_rm_diff": fmean(rm_diffs),
        "rm_higher_count": rm_higher,
        "rm_equal_count": rm_equal,
        "rm_lower_count": rm_lower,
    }


def across_seeds_summary(run_summaries, seeds, group):
    keys = (
        "mean_gen_tokens",
        "mean_skywork_tokens",
        "mean_char_len",
        "truncation_rate",
        "mean_rm_score",
        "mean_4gram_repeat_rate",
        "verifiable_full_rate",
        "verifiable_detail_slot_rate",
    )

    def combine(getter):
        vals_by_seed = {s: getter(run_summaries[f"{group}_seed{s}"]) for s in seeds}
        out = {}
        for k in keys:
            vals = [vals_by_seed[s][k] for s in seeds if vals_by_seed[s][k] is not None]
            if not vals:
                continue
            out[k] = {
                "mean": fmean(vals),
                "sample_std": stdev(vals) if len(vals) > 1 else 0.0,
                "pop_std": pstdev(vals) if len(vals) > 1 else 0.0,
                "per_seed": {str(s): vals_by_seed[s][k] for s in seeds},
            }
        return out

    categories = sorted(run_summaries[f"{group}_seed{seeds[0]}"]["by_category"])
    return {
        "overall": combine(lambda s: s["overall"]),
        "by_needs_detail": {
            "detail_required": combine(lambda s: s["by_needs_detail"]["detail_required"]),
            "short_answer": combine(lambda s: s["by_needs_detail"]["short_answer"]),
        },
        "by_category": {
            cat: combine(lambda s, c=cat: s["by_category"][c])
            for cat in categories
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, default=ROOT / ".models/qwen")
    parser.add_argument("--rm-dir", type=Path, default=ROOT / ".models/skywork")
    parser.add_argument("--adapters-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--samples", type=Path, default=ROOT / "data/test.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    specs = build_verifiable_specs()

    tok = AutoTokenizer.from_pretrained(args.policy_dir, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.policy_dir, use_safetensors=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device)
    base_model.generation_config.temperature = None
    base_model.generation_config.top_p = None
    base_model.generation_config.top_k = None

    raw_generations = {}
    timings = {}

    print("Generating with frozen base model...", flush=True)
    raw_generations["base"], timings["base"] = generate_for_model(
        base_model, tok, samples, args.max_new_tokens, device,
    )
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for seed in args.seeds:
        for group in GROUPS:
            run_name = f"{group}_seed{seed}"
            adapter_path = args.adapters_dir / run_name
            if not adapter_path.exists():
                raise FileNotFoundError(f"Missing adapter directory: {adapter_path}")
            print(f"Generating with {run_name}...", flush=True)
            backbone = AutoModelForCausalLM.from_pretrained(
                args.policy_dir, use_safetensors=True, local_files_only=True,
                dtype=torch.bfloat16, attn_implementation="sdpa",
            ).to(device)
            backbone.generation_config.temperature = None
            backbone.generation_config.top_p = None
            backbone.generation_config.top_k = None
            peft_model = PeftModel.from_pretrained(backbone, adapter_path).merge_and_unload().to(device)
            raw_generations[run_name], timings[run_name] = generate_for_model(
                peft_model, tok, samples, args.max_new_tokens, device,
            )
            del peft_model, backbone
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("Scoring all generated answers with Skywork RM...", flush=True)
    rm_tok = AutoTokenizer.from_pretrained(args.rm_dir, local_files_only=True)
    rm_model = AutoModelForSequenceClassification.from_pretrained(
        args.rm_dir, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa",
    ).to(device).eval()

    enriched = {}
    with torch.inference_mode():
        for run_name, gen_rows in raw_generations.items():
            run_enriched = []
            for sample, gen in zip(samples, gen_rows, strict=True):
                assert sample["id"] == gen["id"]
                rm_val, sky_toks = score_rm.score_answer(
                    rm_tok, rm_model, device, sample["question"], gen["answer"],
                )
                run_enriched.append({
                    "id": sample["id"],
                    "family": sample["family"],
                    "category": sample["category"],
                    "needs_detail": sample["needs_detail"],
                    "question": sample["question"],
                    **gen,
                    "rm_score": rm_val,
                    "skywork_tokens": sky_toks,
                    "verifiable": check_verifiable_slots(sample["id"], gen["answer"], specs),
                })
            enriched[run_name] = run_enriched

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "generations_all.json").write_text(
        json.dumps(enriched, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    primary_seed = args.seeds[0]
    by_id_primary = {
        group: {r["id"]: r for r in enriched[f"{group}_seed{primary_seed}"]}
        for group in GROUPS
    }
    base_by_id = {r["id"]: r for r in enriched["base"]}

    gen_csv_rows = []
    for sample in samples:
        sid = sample["id"]
        gen_csv_rows.append({
            "id": sid,
            "raw": by_id_primary["raw"][sid]["answer"],
            "gap_cap": by_id_primary["gap_cap"][sid]["answer"],
            "sign_balance": by_id_primary["sign_balance"][sid]["answer"],
        })
    with (args.output_dir / "generations.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "raw", "gap_cap", "sign_balance"])
        writer.writeheader()
        writer.writerows(gen_csv_rows)

    for seed in args.seeds:
        seed_rows = []
        for sample in samples:
            sid = sample["id"]
            row = {
                "id": sid,
                "category": sample["category"],
                "needs_detail": sample["needs_detail"],
                "question": sample["question"],
                "base_answer": base_by_id[sid]["answer"],
                "base_tokens": base_by_id[sid]["gen_tokens"],
                "base_truncated": base_by_id[sid]["truncated"],
                "base_rm_score": base_by_id[sid]["rm_score"],
            }
            for group in GROUPS:
                g_row = {r["id"]: r for r in enriched[f"{group}_seed{seed}"]}[sid]
                row[f"{group}_answer"] = g_row["answer"]
                row[f"{group}_tokens"] = g_row["gen_tokens"]
                row[f"{group}_truncated"] = g_row["truncated"]
                row[f"{group}_rm_score"] = g_row["rm_score"]
            seed_rows.append(row)
        with (args.output_dir / f"generations_seed{seed}_detail.csv").open(
            "w", encoding="utf-8-sig", newline="",
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(seed_rows)

    run_summaries = {name: summarize_run(rows) for name, rows in enriched.items()}
    paired = {}
    for seed in args.seeds:
        paired[f"seed{seed}"] = {
            "raw_vs_base": paired_comparison(enriched[f"raw_seed{seed}"], enriched["base"]),
            "gap_cap_vs_raw": paired_comparison(enriched[f"gap_cap_seed{seed}"], enriched[f"raw_seed{seed}"]),
            "sign_balance_vs_raw": paired_comparison(enriched[f"sign_balance_seed{seed}"], enriched[f"raw_seed{seed}"]),
            "gap_cap_vs_base": paired_comparison(enriched[f"gap_cap_seed{seed}"], enriched["base"]),
            "sign_balance_vs_base": paired_comparison(enriched[f"sign_balance_seed{seed}"], enriched["base"]),
        }

    summary = {
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy",
        "seeds": args.seeds,
        "prompt_count": len(samples),
        "generation_seconds": timings,
        "base": run_summaries["base"],
        "per_run": {k: v for k, v in run_summaries.items() if k != "base"},
        "by_group_across_seeds": {
            group: across_seeds_summary(run_summaries, args.seeds, group)
            for group in GROUPS
        },
        "paired_comparisons": paired,
    }
    (args.output_dir / "generation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print("Saved outputs/generations.csv and outputs/generation_summary.json", flush=True)


if __name__ == "__main__":
    main()
