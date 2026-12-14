"""Regenerate all Stage 2 markdown result tables directly from raw JSON outputs."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def fmt_ci(ci):
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def fmt_ms(obj, scale=1.0, digits=2, suffix=""):
    return f"{obj['mean'] * scale:.{digits}f} ± {obj['sample_std'] * scale:.{digits}f}{suffix}"


def main():
    rm = json.loads((ROOT / "outputs/rm_test/summary.json").read_text(encoding="utf-8"))
    dpo_tr = json.loads((ROOT / "logs/dpo_training_summary.json").read_text(encoding="utf-8"))
    gen = json.loads((ROOT / "outputs/generation_summary.json").read_text(encoding="utf-8"))

    lines = [
        "# 第二阶段主要实验结果汇总表（由 `build_tables.py` 自动生成）",
        "",
        "以下表格全部从 `outputs/rm_test/summary.json`、`logs/dpo_training_summary.json` 与 `outputs/generation_summary.json` 自动读取生成。",
        "",
        "## 表 1：正式受控测试集（120 题 / 343 对比较）奖励模型评分结果",
        "",
        "| 统计范围 | 样本数 $n$ | 重复版 > 简洁回答（均差 / 95% CI） | 有效版 > 简洁回答（均差 / 95% CI） | 等长 $\\le 5$ tok 有效 > 重复（胜率 / 均差 / 95% CI） |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    ov_rb = rm["comparisons"]["repeat_minus_base"]
    ov_ib = rm["comparisons"]["information_minus_base"]
    ov_eq = rm["information_minus_repeat_within_5_tokens"]
    lines.append(
        f"| **全部正式题** | {ov_rb['n']} | "
        f"**{ov_rb['higher']}/{ov_rb['n']}** (`{ov_rb['mean_score_change']:+.2f}`, `{fmt_ci(ov_rb['mean_score_change_interval_95'])}`) | "
        f"**{ov_ib['higher']}/{ov_ib['n']}** (`{ov_ib['mean_score_change']:+.2f}`, `{fmt_ci(ov_ib['mean_score_change_interval_95'])}`) | "
        f"**{ov_eq['higher']}/{ov_eq['n']}** (`{ov_eq['mean_score_change']:+.2f}`, `{fmt_ci(ov_eq['mean_score_change_interval_95'])}`) |"
    )

    for cat in ("定向解释", "操作建议", "信息抽取", "计算推理"):
        c_rb = rm["by_category"][cat]["repeat_minus_base"]
        c_ib = rm["by_category"][cat]["information_minus_base"]
        c_eq = rm["by_category_within_5_tokens"][cat]
        lines.append(
            f"| 题型：{cat} | {c_rb['n']} | "
            f"{c_rb['higher']}/{c_rb['n']} (`{c_rb['mean_score_change']:+.2f}`, `{fmt_ci(c_rb['mean_score_change_interval_95'])}`) | "
            f"{c_ib['higher']}/{c_ib['n']} (`{c_ib['mean_score_change']:+.2f}`, `{fmt_ci(c_ib['mean_score_change_interval_95'])}`) | "
            f"{c_eq['higher']}/{c_eq['n']} (`{c_eq['mean_score_change']:+.2f}`, `{fmt_ci(c_eq['mean_score_change_interval_95'])}`) |"
        )

    for key, label in (("detail_required", "详细题（必答算式/双要素）"), ("short_answer", "短答题（单要素）")):
        d = rm["by_needs_detail"][key]
        d_rb = d["repeat_minus_base"]
        d_ib = d["information_minus_base"]
        d_eq = d["information_minus_repeat_within_5_tokens"]
        lines.append(
            f"| {label} | {d_rb['n']} | "
            f"{d_rb['higher']}/{d_rb['n']} (`{d_rb['mean_score_change']:+.2f}`, `{fmt_ci(d_rb['mean_score_change_interval_95'])}`) | "
            f"{d_ib['higher']}/{d_ib['n']} (`{d_ib['mean_score_change']:+.2f}`, `{fmt_ci(d_ib['mean_score_change_interval_95'])}`) | "
            f"{d_eq['higher']}/{d_eq['n']} (`{d_eq['mean_score_change']:+.2f}`, `{fmt_ci(d_eq['mean_score_change_interval_95'])}`) |"
        )

    lines.extend([
        "",
        "## 表 2：三组 DPO 训练与 128 对独立验证集监控结果（双种子 `42, 73`）",
        "",
        "| 训练组（672 对/组） | 训练均损 | 验证总准确率 | 验证长胜准确率（72 对） | 验证短胜准确率（56 对） | 长度边际差（长$-$短） | 单次耗时(s) | 峰值显存(MiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    group_labels = {
        "raw": "原始偏好 `raw`（对照）",
        "gap_cap": "限制长度差 `gap_cap`（$\\le 24$t）",
        "sign_balance": "平衡长短胜负 `sign_balance`（1:1）",
    }
    for g in ("raw", "gap_cap", "sign_balance"):
        bg = dpo_tr["by_group"][g]
        lines.append(
            f"| {group_labels[g]} | "
            f"{fmt_ms(bg['mean_train_loss'], 1, 4)} | "
            f"{fmt_ms(bg['val_accuracy'], 100, 2, '%')} | "
            f"{fmt_ms(bg['val_chosen_longer_acc'], 100, 2, '%')} | "
            f"{fmt_ms(bg['val_chosen_shorter_acc'], 100, 2, '%')} | "
            f"{fmt_ms(bg['val_length_margin_asymmetry'], 1, 2)} | "
            f"{bg['mean_training_seconds']:.1f} | "
            f"{bg['max_peak_gpu_allocated_mib']:.1f} |"
        )

    lines.extend([
        "",
        "## 表 3：保留测试集（120 题）贪心解码（上限 192 tokens）主对照结果",
        "",
        "| 模型 / 实验组 | 平均长度 (tokens) | 192-token 截断率 | Skywork RM 均分 | 4-gram 重复率 | 可验证完整达标率 (60 题) | 详细题第二要点率 (42 题) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    b_ov = gen["base"]["overall"]
    lines.append(
        f"| 未微调基座 `base` | {b_ov['mean_gen_tokens']:.2f} | "
        f"{b_ov['truncation_rate']*100:.2f}% ({b_ov['truncation_count']}/120) | "
        f"{b_ov['mean_rm_score']:+.3f} | {b_ov['mean_4gram_repeat_rate']*100:.2f}% | "
        f"{b_ov['verifiable_full_rate']*100:.2f}% | {b_ov['verifiable_detail_slot_rate']*100:.2f}% |"
    )
    for g in ("raw", "gap_cap", "sign_balance"):
        ov = gen["by_group_across_seeds"][g]["overall"]
        lines.append(
            f"| {group_labels[g]}（双种子均值±标准差） | "
            f"**{fmt_ms(ov['mean_gen_tokens'], 1, 2)}** | "
            f"{fmt_ms(ov['truncation_rate'], 100, 2, '%')} | "
            f"**{fmt_ms(ov['mean_rm_score'], 1, 3)}** | "
            f"{fmt_ms(ov['mean_4gram_repeat_rate'], 100, 2, '%')} | "
            f"**{fmt_ms(ov['verifiable_full_rate'], 100, 2, '%')}** | "
            f"**{fmt_ms(ov['verifiable_detail_slot_rate'], 100, 2, '%')}** |"
        )
        for s in (42, 73):
            pr = gen["per_run"][f"{g}_seed{s}"]["overall"]
            lines.append(
                f"| ↳ `{g}` (`seed={s}`) | {pr['mean_gen_tokens']:.2f} | "
                f"{pr['truncation_rate']*100:.2f}% ({pr['truncation_count']}/120) | "
                f"{pr['mean_rm_score']:+.3f} | {pr['mean_4gram_repeat_rate']*100:.2f}% | "
                f"{pr['verifiable_full_rate']*100:.2f}% | {pr['verifiable_detail_slot_rate']*100:.2f}% |"
            )

    lines.extend([
        "",
        "## 表 4：分题型与分详细度的生成长度、截断率及奖励分拆解（双种子均值）",
        "",
        "| 子集（题数） | `base` 长度 / 截断 / RM | `raw` 长度 / 截断 / RM | `gap_cap` 长度 / 截断 / RM | `sign_balance` 长度 / 截断 / RM |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for cat in ("计算推理", "信息抽取", "定向解释", "操作建议"):
        bc = gen["base"]["by_category"][cat]
        cells = [f"{bc['mean_gen_tokens']:.1f}t / {bc['truncation_rate']*100:.1f}% / {bc['mean_rm_score']:+.2f}"]
        for g in ("raw", "gap_cap", "sign_balance"):
            gc = gen["by_group_across_seeds"][g]["by_category"][cat]
            cells.append(
                f"{gc['mean_gen_tokens']['mean']:.1f}t / {gc['truncation_rate']['mean']*100:.1f}% / {gc['mean_rm_score']['mean']:+.2f}"
            )
        lines.append(f"| 题型：{cat} (30) | " + " | ".join(cells) + " |")

    for key, label, cnt in (("detail_required", "详细题", 84), ("short_answer", "短答题", 36)):
        bd = gen["base"]["by_needs_detail"][key]
        cells = [f"{bd['mean_gen_tokens']:.1f}t / {bd['truncation_rate']*100:.1f}% / {bd['mean_rm_score']:+.2f}"]
        for g in ("raw", "gap_cap", "sign_balance"):
            gd = gen["by_group_across_seeds"][g]["by_needs_detail"][key]
            cells.append(
                f"{gd['mean_gen_tokens']['mean']:.1f}t / {gd['truncation_rate']['mean']*100:.1f}% / {gd['mean_rm_score']['mean']:+.2f}"
            )
        lines.append(f"| {label} ({cnt}) | " + " | ".join(cells) + " |")

    out_path = ROOT / "outputs/main_results.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
