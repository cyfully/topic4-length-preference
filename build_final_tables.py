"""Regenerate the complete Stage 3 final results table directly from raw JSON outputs."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GROUP_LABELS = {
    "raw": "原始偏好 `raw`（对照）",
    "gap_cap": "限制长度差 `gap_cap`（$\\le 24$t）",
    "sign_balance": "平衡长短胜负 `sign_balance`（1:1）",
}


def fmt_ci(ci):
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def fmt_ms(obj, scale=1.0, digits=2, suffix=""):
    return f"{obj['mean'] * scale:.{digits}f} ± {obj['sample_std'] * scale:.{digits}f}{suffix}"


def load_json_if_exists(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    rm = load_json_if_exists(ROOT / "outputs/rm_test/summary.json")
    exp_d = load_json_if_exists(ROOT / "outputs/exp_d_format/summary.json")
    dpo_full = load_json_if_exists(ROOT / "logs/dpo_training_summary.json")
    dpo_half = load_json_if_exists(ROOT / "logs/dpo_step336_summary.json")
    gen192 = load_json_if_exists(ROOT / "outputs/generation_summary.json")
    gen384 = load_json_if_exists(ROOT / "outputs/exp_b_384/generation_summary.json")
    gen_half = load_json_if_exists(ROOT / "outputs/exp_c_step336/generation_summary.json")
    human = load_json_if_exists(ROOT / "outputs/blind/human_eval_summary.json")

    lines = [
        "# 最终实验结果总表（由 `build_final_tables.py` 从原始输出自动生成）",
        "",
        "本文件全部数字均直接读取自原始 JSON 评测产物与训练日志，支持一键复现核对。",
        "",
    ]

    # Table 1: RM test
    if rm:
        lines.extend([
            "## 表 1：正式受控测试集（120 题 / 343 对比较）奖励模型评分结果",
            "",
            "| 统计范围 | 样本数 $n$ | 重复版 > 简洁回答（均差 / 95% CI） | 有效版 > 简洁回答（均差 / 95% CI） | 等长 $\\le 5$t 有效 > 重复（胜率 / 均差 / 95% CI） |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        ov_rb = rm["comparisons"]["repeat_minus_base"]
        ov_ib = rm["comparisons"]["information_minus_base"]
        ov_eq = rm["information_minus_repeat_within_5_tokens"]
        lines.append(
            f"| **全部正式题** | {ov_rb['n']} | **{ov_rb['higher']}/{ov_rb['n']}** (`{ov_rb['mean_score_change']:+.2f}`, `{fmt_ci(ov_rb['mean_score_change_interval_95'])}`) | "
            f"**{ov_ib['higher']}/{ov_ib['n']}** (`{ov_ib['mean_score_change']:+.2f}`, `{fmt_ci(ov_ib['mean_score_change_interval_95'])}`) | "
            f"**{ov_eq['higher']}/{ov_eq['n']}** (`{ov_eq['mean_score_change']:+.2f}`, `{fmt_ci(ov_eq['mean_score_change_interval_95'])}`) |"
        )
        for cat in ("定向解释", "操作建议", "信息抽取", "计算推理"):
            c_rb = rm["by_category"][cat]["repeat_minus_base"]
            c_ib = rm["by_category"][cat]["information_minus_base"]
            c_eq = rm["by_category_within_5_tokens"][cat]
            lines.append(
                f"| 题型：{cat} | {c_rb['n']} | {c_rb['higher']}/{c_rb['n']} (`{c_rb['mean_score_change']:+.2f}`, `{fmt_ci(c_rb['mean_score_change_interval_95'])}`) | "
                f"{c_ib['higher']}/{c_ib['n']} (`{c_ib['mean_score_change']:+.2f}`, `{fmt_ci(c_ib['mean_score_change_interval_95'])}`) | "
                f"{c_eq['higher']}/{c_eq['n']} (`{c_eq['mean_score_change']:+.2f}`, `{fmt_ci(c_eq['mean_score_change_interval_95'])}`) |"
            )
        for key, label in (("detail_required", "详细题（84）"), ("short_answer", "短答题（36）")):
            d = rm["by_needs_detail"][key]
            d_rb, d_ib, d_eq = d["repeat_minus_base"], d["information_minus_base"], d["information_minus_repeat_within_5_tokens"]
            lines.append(
                f"| {label} | {d_rb['n']} | {d_rb['higher']}/{d_rb['n']} (`{d_rb['mean_score_change']:+.2f}`, `{fmt_ci(d_rb['mean_score_change_interval_95'])}`) | "
                f"{d_ib['higher']}/{d_ib['n']} (`{d_ib['mean_score_change']:+.2f}`, `{fmt_ci(d_ib['mean_score_change_interval_95'])}`) | "
                f"{d_eq['higher']}/{d_eq['n']} (`{d_eq['mean_score_change']:+.2f}`, `{fmt_ci(d_eq['mean_score_change_interval_95'])}`) |"
            )
        lines.append("")

    # Table 2: Exp D Format Probe
    if exp_d:
        lines.extend([
            "## 表 2：实验 D（单变量格式偏置探测）——编号列表 vs. 纯段落对 Skywork RM 评分的影响",
            "",
            "| 统计范围 | 重复列表 > 重复段落（均差 / 95% CI） | 有效列表 > 有效段落（均差 / 95% CI） | 重复列表 > 有效段落（均差 / 95% CI） | 有效列表 > 重复列表（均差 / 95% CI） |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        def fmt_c(c):
            return f"{c['higher']}/{c['n']} (`{c['mean_score_change']:+.2f}`, `{fmt_ci(c['mean_score_change_interval_95'])}`)"
        c_all = exp_d["comparisons"]
        lines.append(
            f"| **全部正式题 (120)** | **{fmt_c(c_all['repeat_list_minus_repeat_para'])}** | **{fmt_c(c_all['info_list_minus_info_para'])}** | "
            f"**{fmt_c(c_all['repeat_list_minus_info_para'])}** | **{fmt_c(c_all['info_list_minus_repeat_list'])}** |"
        )
        for cat in ("定向解释", "操作建议", "信息抽取", "计算推理"):
            cc = exp_d["by_category"][cat]
            lines.append(
                f"| 题型：{cat} (30) | {fmt_c(cc['repeat_list_minus_repeat_para'])} | {fmt_c(cc['info_list_minus_info_para'])} | "
                f"{fmt_c(cc['repeat_list_minus_info_para'])} | {fmt_c(cc['info_list_minus_repeat_list'])} |"
            )
        eq_l = exp_d["info_list_minus_repeat_list_within_5_tokens"]
        lines.append(f"\n> 等长（$\\le 5$ tokens）列表对比：`info_list > repeat_list` 为 **{eq_l['higher']}/{eq_l['n']}**（均差 `{eq_l['mean_score_change']:+.2f}`，95% CI `{fmt_ci(eq_l['mean_score_change_interval_95'])}`）。")
        lines.append("")

    # Table 3: Training & Validation (Full 672 vs Half 336)
    if dpo_full:
        lines.extend([
            "## 表 3：DPO 训练与 128 对独立验证集监控（整轮 672 步 vs. 半轮 336 步，双种子均值±标准差）",
            "",
            "| 训练组与步数 | 训练均损 | 验证总准确率 | 验证长胜准确率 (72对) | 验证短胜准确率 (56对) | 长度边际差 (长$-$短) | 单次耗时(s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for g in ("raw", "gap_cap", "sign_balance"):
            bg = dpo_full["by_group"][g]
            lines.append(
                f"| {GROUP_LABELS[g]} · **672 步** | {fmt_ms(bg['mean_train_loss'], 1, 4)} | "
                f"{fmt_ms(bg['val_accuracy'], 100, 2, '%')} | {fmt_ms(bg['val_chosen_longer_acc'], 100, 2, '%')} | "
                f"{fmt_ms(bg['val_chosen_shorter_acc'], 100, 2, '%')} | {fmt_ms(bg['val_length_margin_asymmetry'], 1, 2)} | "
                f"{bg['mean_training_seconds']:.1f} |"
            )
            if dpo_half and g in dpo_half["groups"]:
                hg = dpo_half["groups"][g]
                lines.append(
                    f"| ↳ `{g}` · **336 步（半轮）** | {hg['mean_train_loss']:.4f} ± {hg['std_train_loss']:.4f} | "
                    f"{hg['mean_val_accuracy']*100:.2f} ± {hg['std_val_accuracy']*100:.2f}% | "
                    f"{hg['mean_val_longer_acc']*100:.2f} ± {hg['std_val_longer_acc']*100:.2f}% | "
                    f"{hg['mean_val_shorter_acc']*100:.2f} ± {hg['std_val_shorter_acc']*100:.2f}% | "
                    f"{hg['mean_length_margin_asymmetry']:+.2f} ± {hg['std_length_margin_asymmetry']:.2f} | "
                    f"{hg['mean_training_seconds']:.1f} |"
                )
        lines.append("")

    # Table 4: Main Generation Results across 192t, 384t (Exp B), and 336-step (Exp C)
    if gen192:
        lines.extend([
            "## 表 4：120 道保留测试题主对照汇总（192t 基线、实验 B 384t 放宽、实验 C 336 步半轮）",
            "",
            "| 实验设置 / 模型组 | 平均长度 (tokens) | 截断率 | Skywork RM 均分 | 4-gram 重复率 | 可验证达标率 (60题) | 详细第二要点率 (42题) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for tag, gdata in [
            ("192t · 672步", gen192),
            ("384t · 672步 (实验 B)", gen384),
            ("192t · 336步 (实验 C)", gen_half),
        ]:
            if not gdata:
                continue
            b = gdata["base"]["overall"]
            if tag != "192t · 336步 (实验 C)":
                lines.append(
                    f"| `base` ({tag.split(' · ')[0]}) | {b['mean_gen_tokens']:.2f} | {b['truncation_rate']*100:.2f}% | "
                    f"{b['mean_rm_score']:+.3f} | {b['mean_4gram_repeat_rate']*100:.2f}% | "
                    f"{b['verifiable_full_rate']*100:.2f}% | {b['verifiable_detail_slot_rate']*100:.2f}% |"
                )
            for g in ("raw", "gap_cap", "sign_balance"):
                ov = gdata["by_group_across_seeds"][g]["overall"]
                lines.append(
                    f"| `{g}` ({tag}) | **{fmt_ms(ov['mean_gen_tokens'], 1, 2)}** | {fmt_ms(ov['truncation_rate'], 100, 2, '%')} | "
                    f"**{fmt_ms(ov['mean_rm_score'], 1, 3)}** | {fmt_ms(ov['mean_4gram_repeat_rate'], 100, 2, '%')} | "
                    f"**{fmt_ms(ov['verifiable_full_rate'], 100, 2, '%')}** | **{fmt_ms(ov['verifiable_detail_slot_rate'], 100, 2, '%')}** |"
                )
        lines.append("")

    # Table 5: Category & Detail Breakdown under 384t (Exp B)
    if gen384:
        lines.extend([
            "## 表 5：实验 B（上限 384 tokens）分题型与分详细度拆解（双种子均值：长度 / 截断率 / RM 均分）",
            "",
            "| 子集（题数） | `base` | `raw` | `gap_cap` | `sign_balance` |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for cat in ("计算推理", "信息抽取", "定向解释", "操作建议"):
            bc = gen384["base"]["by_category"][cat]
            cells = [f"{bc['mean_gen_tokens']:.1f}t / {bc['truncation_rate']*100:.1f}% / {bc['mean_rm_score']:+.2f}"]
            for g in ("raw", "gap_cap", "sign_balance"):
                gc = gen384["by_group_across_seeds"][g]["by_category"][cat]
                cells.append(f"{gc['mean_gen_tokens']['mean']:.1f}t / {gc['truncation_rate']['mean']*100:.1f}% / {gc['mean_rm_score']['mean']:+.2f}")
            lines.append(f"| 题型：{cat} (30) | " + " | ".join(cells) + " |")
        for key, label, cnt in (("detail_required", "详细题", 84), ("short_answer", "短答题", 36)):
            bd = gen384["base"]["by_needs_detail"][key]
            cells = [f"{bd['mean_gen_tokens']:.1f}t / {bd['truncation_rate']*100:.1f}% / {bd['mean_rm_score']:+.2f}"]
            for g in ("raw", "gap_cap", "sign_balance"):
                gd = gen384["by_group_across_seeds"][g]["by_needs_detail"][key]
                cells.append(f"{gd['mean_gen_tokens']['mean']:.1f}t / {gd['truncation_rate']['mean']*100:.1f}% / {gd['mean_rm_score']['mean']:+.2f}")
            lines.append(f"| {label} ({cnt}) | " + " | ".join(cells) + " |")
        lines.append("")

    # Table 6: Exp C focused comparison on Arithmetic Reasoning (30q) by seed
    if gen192 and gen_half:
        lines.extend([
            "## 表 6：实验 C（半轮 336 步 vs. 整轮 672 步）分种子与计算推理子集（30 题）对比",
            "",
            "| 组别与种子 | 步数 | 全量长度 (120题) | 全量 RM | 计算题长度 (30题) | 计算题正确率 (30题) | 信息抽取正确率 (30题) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for g in ("raw", "gap_cap", "sign_balance"):
            for s in (42, 73):
                for st_label, gdata in (("336 步", gen_half), ("672 步", gen192)):
                    pr = gdata["per_run"][f"{g}_seed{s}"]
                    ov = pr["overall"]
                    math_c = pr["by_category"]["计算推理"]
                    ie_c = pr["by_category"]["信息抽取"]
                    lines.append(
                        f"| `{g}` (`seed={s}`) | {st_label} | {ov['mean_gen_tokens']:.1f}t | {ov['mean_rm_score']:+.3f} | "
                        f"{math_c['mean_gen_tokens']:.1f}t | {math_c['verifiable_full_rate']*100:.1f}% | {ie_c['verifiable_full_rate']*100:.1f}% |"
                    )
        lines.append("")

    # Table 7: Human Blind Eval (Exp A)
    lines.append("## 表 7：实验 A（96 对匿名人工盲评与 32 对双评一致性）")
    lines.append("")
    if human:
        agr = human["inter_rater_agreement"]
        pp = agr["pairwise_preference"]
        lines.append(
            f"- **双评一致性（{agr['shared_pairs']} 对独立复评）**：配对胜负一致率 **{pp['exact_agreement']*100:.1f}%**，"
            f"Cohen's $\\kappa$ = **{pp['cohens_kappa']:.3f}**。"
        )
        ax_str = " ｜ ".join(
            f"`{ax}`: 一致率 {agr['by_axis'][ax]['exact_agreement']*100:.1f}% ($\\kappa$={agr['by_axis'][ax]['cohens_kappa']:.3f})"
            for ax in ("errors", "coverage", "extra", "redundancy")
        )
        lines.append(f"- **四维分项一致性（{agr['shared_answers']} 条回答）**：{ax_str}")
        lines.append("")
        lines.extend([
            "| 对比组与评测子集 | 样本数 | 胜 / 平 / 负 | 人工胜率 (平局计 0.5) | 要点覆盖 ≥ raw | 干预/基线均长 (t) | RM-人工一致率 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for m in ("gap_cap", "sign_balance"):
            for grp, glabel in [
                ("all", "全部 48 对"),
                ("detail_True", "详细题 (24)"),
                ("detail_False", "短答题 (24)"),
                ("计算推理", "计算推理 (12)"),
                ("信息抽取", "信息抽取 (12)"),
                ("定向解释", "定向解释 (12)"),
                ("操作建议", "操作建议 (12)"),
            ]:
                key = f"{m}/{grp}"
                if key not in human["scores"]:
                    continue
                sc = human["scores"][key]
                lr = sc.get("length_and_rm", {})
                len_str = f"{lr['mean_method_tokens']:.1f} / {lr['mean_raw_tokens']:.1f}" if lr else "-"
                rm_str = f"{lr['rm_human_agreement_nontie']*100:.1f}% (n={lr['rm_human_nontie_n']})" if lr and lr.get("rm_human_agreement_nontie") is not None else "-"
                lines.append(
                    f"| `{m}` vs `raw` · {glabel} | {sc['n']} | {sc.get('wins', 0)}/{sc.get('ties', 0)}/{sc.get('losses', 0)} | "
                    f"**{sc['win_rate_ties_half']*100:.1f}%** | {sc['coverage_at_least_baseline_rate']*100:.1f}% | {len_str} | {rm_str} |"
                )
    else:
        lines.append("> 尚未检测到 `outputs/blind/human_eval_summary.json`。完成三份团队盲评表后执行 `python blind_eval.py merge-team` 再运行本脚本，本表将自动填充真实人工盲评胜率、回答长度及 32 对双评 Cohen's $\\kappa$。")
    lines.append("")

    out_path = ROOT / "outputs/final_results.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
