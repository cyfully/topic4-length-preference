"""Run all Stage 2 formal experiments end-to-end with idempotent resume support."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter, strftime


ROOT = Path(__file__).resolve().parent
GROUPS = ("raw", "gap_cap", "sign_balance")
SEEDS = (42, 73)


def run_cmd(cmd):
    # 5. Regenerate result tables, 24 representative cases, and Stage 2 report
    for post_script in ("build_tables.py", "extract_cases.py", "build_report.py"):
        run_cmd([sys.executable, "-X", "utf8", post_script])

    print(f"[{strftime('%H:%M:%S')}] Running: {' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-run completed checkpoints")
    args = parser.parse_args()

    started_all = perf_counter()

    # 1. Formal test-set RM evaluation
    rm_summary_path = ROOT / "outputs/rm_test/summary.json"
    if args.force or not rm_summary_path.exists():
        run_cmd([
            sys.executable, "-X", "utf8", "score_rm.py",
            "--samples", "data/test.json",
            "--model-dir", ".models/skywork",
            "--output-dir", "outputs/rm_test",
        ])
    else:
        print(f"[{strftime('%H:%M:%S')}] Skipping score_rm.py (outputs/rm_test/summary.json exists)", flush=True)

    # 2. Six full 1-epoch DPO runs (3 groups x 2 seeds)
    logs_dir = ROOT / "logs"
    ckpt_dir = ROOT / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_idx = 0
    total_runs = len(GROUPS) * len(SEEDS)
    dpo_summaries = {}
    for seed in SEEDS:
        for group in GROUPS:
            run_idx += 1
            run_name = f"{group}_seed{seed}"
            log_path = logs_dir / f"dpo_{run_name}.json"
            adapter_dir = ckpt_dir / run_name
            if not args.force and log_path.exists() and (adapter_dir / "adapter_model.safetensors").exists():
                print(f"[{strftime('%H:%M:%S')}] [{run_idx}/{total_runs}] Skipping {run_name} (already completed)", flush=True)
            else:
                print(f"[{strftime('%H:%M:%S')}] [{run_idx}/{total_runs}] Training {run_name} (1 epoch = 672 steps)...", flush=True)
                run_cmd([
                    sys.executable, "-X", "utf8", "train_dpo.py",
                    "--source", ".cache/dpo_zh.json",
                    "--policy-dir", ".models/qwen",
                    "--group", group,
                    "--steps", "0",
                    "--seed", str(seed),
                    "--eval-every", "168",
                    "--log", str(log_path),
                    "--save-adapter", str(adapter_dir),
                ])
            data = json.loads(log_path.read_text(encoding="utf-8"))
            dpo_summaries[run_name] = {k: v for k, v in data.items() if k != "records"}

    # Aggregate DPO training & validation metrics across seeds
    by_group_val = {}
    for group in GROUPS:
        s_runs = [dpo_summaries[f"{group}_seed{s}"] for s in SEEDS]
        by_group_val[group] = {
            "mean_train_loss": {
                "mean": fmean(r["mean_train_loss"] for r in s_runs),
                "sample_std": stdev([r["mean_train_loss"] for r in s_runs]),
            },
            "val_loss": {
                "mean": fmean(r["final_validation"]["mean_loss"] for r in s_runs),
                "sample_std": stdev([r["final_validation"]["mean_loss"] for r in s_runs]),
            },
            "val_accuracy": {
                "mean": fmean(r["final_validation"]["accuracy"] for r in s_runs),
                "sample_std": stdev([r["final_validation"]["accuracy"] for r in s_runs]),
            },
            "val_chosen_longer_acc": {
                "mean": fmean(r["final_validation"]["chosen_longer"]["accuracy"] for r in s_runs),
                "sample_std": stdev([r["final_validation"]["chosen_longer"]["accuracy"] for r in s_runs]),
            },
            "val_chosen_shorter_acc": {
                "mean": fmean(r["final_validation"]["chosen_shorter"]["accuracy"] for r in s_runs),
                "sample_std": stdev([r["final_validation"]["chosen_shorter"]["accuracy"] for r in s_runs]),
            },
            "val_length_margin_asymmetry": {
                "mean": fmean(r["final_validation"]["length_margin_asymmetry"] for r in s_runs),
                "sample_std": stdev([r["final_validation"]["length_margin_asymmetry"] for r in s_runs]),
            },
            "mean_training_seconds": fmean(r["training_seconds"] for r in s_runs),
            "max_peak_gpu_allocated_mib": max(r["peak_gpu_allocated_mib"] for r in s_runs),
        }

    (logs_dir / "dpo_training_summary.json").write_text(
        json.dumps({"per_run": dpo_summaries, "by_group": by_group_val}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3. Greedy decoding + Skywork RM & automated diagnostics on held-out test set
    run_cmd([
        sys.executable, "-X", "utf8", "evaluate_generations.py",
        "--policy-dir", ".models/qwen",
        "--rm-dir", ".models/skywork",
        "--adapters-dir", "checkpoints",
        "--samples", "data/test.json",
        "--seeds", "42", "73",
        "--max-new-tokens", "192",
        "--output-dir", "outputs",
    ])

    # 4. Prepare 96-pair anonymized blind evaluation sheet from seed-42 outputs
    run_cmd([
        sys.executable, "-X", "utf8", "blind_eval.py",
        "prepare",
        "--predictions", "outputs/generations.csv",
        "--output", "outputs/blind",
    ])

    print(f"[{strftime('%H:%M:%S')}] All Stage 2 experiments completed in {perf_counter() - started_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
