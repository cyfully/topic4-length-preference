"""Run Stage 3 automated GPU experiments (Exp B: 384t decoding, Exp C: 336-step half-epoch, Exp D: list-format RM probe)."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import fmean, stdev


ROOT = Path(__file__).resolve().parent
GROUPS = ("raw", "gap_cap", "sign_balance")
SEEDS = (42, 73)


def run_cmd(cmd):
    print(">>>", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=str(ROOT))


def summarize_half_logs(log_dir):
    summary = {"steps": 336, "seeds": list(SEEDS), "groups": {}}
    for group in GROUPS:
        per_seed = {}
        for seed in SEEDS:
            p = log_dir / f"dpo_{group}_seed{seed}_step336.json"
            data = json.loads(p.read_text(encoding="utf-8"))
            per_seed[str(seed)] = {k: v for k, v in data.items() if k != "records"}
        train_losses = [per_seed[str(s)]["mean_train_loss"] for s in SEEDS]
        val_acc = [per_seed[str(s)]["final_validation"]["accuracy"] for s in SEEDS]
        val_long = [per_seed[str(s)]["final_validation"]["chosen_longer"]["accuracy"] for s in SEEDS]
        val_short = [per_seed[str(s)]["final_validation"]["chosen_shorter"]["accuracy"] for s in SEEDS]
        val_asym = [per_seed[str(s)]["final_validation"]["length_margin_asymmetry"] for s in SEEDS]
        secs = [per_seed[str(s)]["training_seconds"] for s in SEEDS]
        summary["groups"][group] = {
            "per_seed": per_seed,
            "mean_train_loss": fmean(train_losses),
            "std_train_loss": stdev(train_losses),
            "mean_val_accuracy": fmean(val_acc),
            "std_val_accuracy": stdev(val_acc),
            "mean_val_longer_acc": fmean(val_long),
            "std_val_longer_acc": stdev(val_long),
            "mean_val_shorter_acc": fmean(val_short),
            "std_val_shorter_acc": stdev(val_short),
            "mean_length_margin_asymmetry": fmean(val_asym),
            "std_length_margin_asymmetry": stdev(val_asym),
            "mean_training_seconds": fmean(secs),
        }
    out = log_dir / "dpo_step336_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("all", "exp_b", "exp_c", "exp_d"), default="all")
    parser.add_argument("--source", type=Path, default=ROOT / ".cache/dpo_zh.json")
    parser.add_argument("--policy-dir", type=Path, default=ROOT / ".models/qwen")
    parser.add_argument("--rm-dir", type=Path, default=ROOT / ".models/skywork")
    args = parser.parse_args()

    py = sys.executable

    if args.only in ("all", "exp_b"):
        out_b = ROOT / "outputs/exp_b_384"
        if not (out_b / "generation_summary.json").exists():
            run_cmd([
                py, ROOT / "evaluate_generations.py",
                "--policy-dir", args.policy_dir,
                "--rm-dir", args.rm_dir,
                "--adapters-dir", ROOT / "checkpoints",
                "--max-new-tokens", "384",
                "--output-dir", out_b,
            ])

    if args.only in ("all", "exp_d"):
        out_d = ROOT / "outputs/exp_d_format"
        if not (out_d / "summary.json").exists():
            run_cmd([
                py, ROOT / "probe_format_bias.py",
                "--model-dir", args.rm_dir,
                "--samples", ROOT / "data/test.json",
                "--output-dir", out_d,
            ])

    if args.only in ("all", "exp_c"):
        ckpt_half = ROOT / "checkpoints_half"
        for seed in SEEDS:
            for group in GROUPS:
                log_path = ROOT / f"logs/dpo_{group}_seed{seed}_step336.json"
                adapter_dir = ckpt_half / f"{group}_seed{seed}"
                if log_path.exists() and (adapter_dir / "adapter_model.safetensors").exists():
                    print(f"Skipping existing {group} seed={seed} step336", flush=True)
                    continue
                run_cmd([
                    py, ROOT / "train_dpo.py",
                    "--source", args.source,
                    "--policy-dir", args.policy_dir,
                    "--group", group,
                    "--steps", "336",
                    "--seed", str(seed),
                    "--eval-every", "168",
                    "--log", log_path,
                    "--save-adapter", adapter_dir,
                ])
        summarize_half_logs(ROOT / "logs")
        out_c = ROOT / "outputs/exp_c_step336"
        if not (out_c / "generation_summary.json").exists():
            run_cmd([
                py, ROOT / "evaluate_generations.py",
                "--policy-dir", args.policy_dir,
                "--rm-dir", args.rm_dir,
                "--adapters-dir", ckpt_half,
                "--max-new-tokens", "192",
                "--output-dir", out_c,
            ])


if __name__ == "__main__":
    main()
