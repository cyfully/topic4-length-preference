"""Generate clean, readable Stage 2 Markdown/LaTeX reports and compile ../nlp第二次提交.pdf."""

import json
import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
BS = "\\"
NL = "\n"

# 20 curated, non-redundant cases selected from outputs/representative_cases.json (24 total)
CURATED_RM_CASES = [
    ("R01", "C01", "开放解释题上，纯复述仅靠换种说法就多拿了 1.90 分；但在几乎等长（20t vs. 21t）时，补上标准差的有效扩写又比重复版高出 4.33 分。"),
    ("R02", "C03", "操作建议题呈现同样规律：复述计时演练多拿 1.00 分，而补齐题干要求的设备检查后，在相近长度下再高 2.35 分。"),
    ("R03", "C04", "题干明确要求写出算式，简洁回答只给了结果；重复版原地重述结果依然缺算式，反而被扣 1.01 分，补上算式后升至 +5.94。"),
    ("R04", "C05", "单问算术短答题里，简洁回答每本 9 元已经答完，硬加一句同义复述反而被扣 2.44 分，说明封闭短题排斥啰嗦。"),
    ("R05", "C07", "等长分辨失败例：题干只问开始时间，有效版顺带补充了未提问的会议室 B302，得分（-0.16）反而不如围绕时间复述的版本（+0.21）。"),
    ("R06", "C08", "等长分辨失败例：有效版只套用题干词面（比较图表配色时保持图表数据一致），例证偏空，得分低于句式更顺的重复版。"),
]

# Each entry: (new_id, orig_case_id, [(model_key, slice_mode)], takeaway)
# slice_mode: "head" or "head_tail"
CURATED_DPO_CASES = [
    ("D01", "C09", [("raw_seed42", "head"), ("sign_balance_seed42", "head")],
     "raw 为凑多点篇幅强行拆出上午、下午、晚上，把 18-10=8 算错成 9 小时（191t）；sign_balance 压缩到 56t 直接列式算对。"),
    ("D02", "C10", [("raw_seed42", "head_tail"), ("sign_balance_seed42", "head_tail")],
     "raw（69t）漏乘往返 4 次只得 6 公里；sign_balance（90t）完整写出单次往返与四次累计两步算式，算得 24 公里。"),
    ("D03", "C11", [("raw_seed42", "head_tail"), ("sign_balance_seed42", "head_tail")],
     "要求给出计算过程的盈亏平衡题上，sign_balance 长度与 raw 接近（100t vs. 104t），完整保留了除法算式，没有误伤必要推导。"),
    ("D04", "C12", [("raw_seed42", "head"), ("sign_balance_seed73", "head")],
     "raw（102t）为凑清单凭空编造健康报告和安全培训；sign_balance（13t）只提取北门服务台和学生证，简洁且无幻觉。"),
    ("D05", "C13", [("base", "head"), ("raw_seed42", "head"), ("sign_balance_seed42", "head")],
     "base 误触发拒答，raw（132t）在扩写中把 17:30 写错成全天 24 小时；sign_balance（42t）准确提取出截止时间与免票对象。"),
    ("D06", "C14", [("base", "head_tail"), ("sign_balance_seed42", "head")],
     "base（100t）自行编造了 12:00-14:00 的具体时刻；sign_balance（29t）一句话直接答出下周一，去掉了多余客套。"),
    ("D07", "C15", [("raw_seed42", "tail"), ("sign_balance_seed73", "tail")],
     "开放解释题上 raw 在 192t 处半句截断；sign_balance（117t）讲完原因并举出元与万元的例子后自然收尾。"),
    ("D08", "C17", [("sign_balance_seed42", "tail"), ("sign_balance_seed73", "head")],
     "失败例（过短跳步与 RM 漏检）：种子 42（74t）算对 24-17=7；种子 73 压到单句 41t 时口算错成 6，但 Skywork RM 仍给了 +6.79 高分。"),
    ("D09", "C18", [("sign_balance_seed42", "head_tail"), ("sign_balance_seed73", "head")],
     "失败例（种子波动）：种子 42（75t）算对 36 公里；种子 73 压到 46t 时写成 6+6×2=18，说明小模型缩短推导步骤后容易跳步出错。"),
    ("D10", "C19", [("sign_balance_seed42", "head"), ("sign_balance_seed73", "head")],
     "失败例（脑补日期）：原文只写周一 12:00，种子 42 虽然只有 39t，却凭空补了 2023 年 1 月 12 日；种子 73（27t）严格忠于原文。"),
    ("D11", "C20", [("base", "head"), ("sign_balance_seed42", "head")],
     "失败例（基座容量局限）：原文写明改到周日，但从 base 到各 DPO 组都答错成周五或下周一，属于 0.5B 基座的字面拷贝缺陷。"),
    ("D12", "C21", [("base", "head"), ("sign_balance_seed42", "head")],
     "失败例（题干误读与截断）：所有模型都把接手班级通知误读成接手班级教学，且按 1、2、3 分条展开后在 192t 处硬截断。"),
    ("D13", "C22", [("raw_seed42", "head"), ("sign_balance_seed42", "head")],
     "失败例（解码上限约束）：操作建议题下各组习惯输出多级分点列表，即使经过去偏，仍在 192t 处未写完就截断（该类截断率 98.3%）。"),
    ("D14", "C24", [("raw_seed42", "tail"), ("sign_balance_seed73", "tail")],
     "失败例（举例跑题）：sign_balance（100t）虽然避免了截断且拿到正分（+0.92），但题问面积表却举商品价格与重量，说明自动指标不能代替人工核查。"),
]


def clean_raw_text(text):
    """Normalize markdown and LaTeX fragments in model outputs BEFORE slicing."""
    s = str(text).replace("\r", "")
    s = s.replace("**", "").replace("*", "")
    s = re.sub(r"\\\[|\\\]|\\\(|\\\)", " ", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1 / \2", s)
    s = s.replace("\\times", "×").replace("\\div", "÷").replace("\\,", " ").replace("\\ ", " ")
    s = re.sub(r"(?<=[\u4e00-\u9fff0-9A-Za-z])\s*\n+\s*", "；", s)
    s = re.sub(r"\s*\n+\s*", " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def snippet(text, mode="head", limit=92):
    s = clean_raw_text(text)
    if len(s) <= limit:
        return s
    if mode == "tail":
        return "…" + s[-(limit - 1):]
    if mode == "head_tail":
        half = (limit - 3) // 2
        return s[:half] + " … " + s[-half:]
    return s[:limit - 1] + "…"


def tex_esc(text):
    s = str(text)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in s)


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    cases_by_id = {
        c["case_id"]: c
        for c in json.loads((ROOT / "outputs/representative_cases.json").read_text(encoding="utf-8"))
    }
    rm = json.loads((ROOT / "outputs/rm_test/summary.json").read_text(encoding="utf-8"))
    dpo_tr = json.loads((ROOT / "logs/dpo_training_summary.json").read_text(encoding="utf-8"))
    gen = json.loads((ROOT / "outputs/generation_summary.json").read_text(encoding="utf-8"))

    # -------------------- 1. Markdown version --------------------
    md_lines = [
        "# 奖励模型为什么偏爱长回答？",
        "## 长度受控评测与 DPO 数据干预的阶段实验报告",
        "",
        "课程项目：自然语言处理 · Topic 4 · 第二次中间提交（第 16 周）  ",
        "项目小组：人造语言处理 ｜ 小组成员：曹越（26214357）、陈德健（26214358）、陈俊帆（26214440）",
        "",
        "---",
        "",
        "## 1. 实验设置与运行记录",
        "",
        "本阶段我们沿用第一次提交锁定的研究问题与数据划分（`data/preference_manifest.json` 与 `data/test.json` 均未改动），在 Windows 11 主机（NVIDIA GeForce RTX 5060 8 GB、Python 3.13.12、`torch 2.14.0+cu130`、`transformers 4.57.6`、`peft 0.18.1`）上完成了正式奖励评测与三组 DPO 对照实验。",
        "",
        "- **奖励模型评测**：沿用 `Skywork-Reward-V2-Qwen3-0.6B`（`float32`）对 120 道保留测试题（360 个受控回答，含 103 对长度差不超过 5 tokens 的扩写比较，合计 343 对）打分，按 20 个题族做 2,000 次自助重采样估计 95% 置信区间。",
        "- **DPO 训练与验证监控**：统一以 `Qwen2.5-0.5B-Instruct`（`bfloat16`）为基座，通过关闭 LoRA 适配器复用冻结参考模型。超参数固定为 LoRA `r=8, alpha=16, dropout=0.0`（作用于 `q_proj, v_proj`）、`AdamW(lr=5e-5)`、梯度裁剪 `1.0`、`beta=0.1`、批大小 `1`。我们在原始偏好（`raw`）、限制长度差至多 24 tokens（`gap_cap`）和平衡长短胜负 1:1（`sign_balance`）三组数据（各 672 对，回答总 token 数相差不到 0.7%）上，分别用随机种子 `42` 和 `73` 各训练 1 轮（共 6 次）。每 168 步通过 `fork_rng` 在 128 对独立验证集上评估一次，不干扰训练随机序列。",
        "- **测试集生成与核验**：对未微调基座 `base` 和 6 个微调模型在 120 道测试题上执行贪心解码（上限 192 新 tokens），记录输出长度、截断率、Skywork 奖励分，并对计算推理和信息抽取共 60 道结构化题目做必答要点核验（匹配前剔除原题引号复述）。基于种子 42 输出的 96 对匿名人工盲评待填表已导出在 `outputs/blind/rating_sheet.csv`。",
        "- **代码与日志对应**：主脚本包括 `score_rm.py`、`train_dpo.py`、`evaluate_generations.py`、`blind_eval.py`、`build_tables.py` 与 `extract_cases.py`；6 份完整逐样本训练日志位于 `logs/dpo_<group>_seed<seed>.json`，原始评测结果位于 `outputs/rm_test/` 与 `outputs/generations_all.json`。",
        "",
        "## 2. 主要实验结果",
        "",
        "### 表 1：120 道正式测试集上的奖励模型评分（括号内为平均分差）",
        "",
        "| 统计范围 | 题数 | 重复版 > 简洁回答 | 有效版 > 简洁回答 | 等长（≤5t）有效 > 重复 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    def md_rm(label, rb, ib, eq):
        return f"| {label} | {rb['n']} | {rb['higher']}/{rb['n']} ({rb['mean_score_change']:+.2f}) | {ib['higher']}/{ib['n']} ({ib['mean_score_change']:+.2f}) | {eq['higher']}/{eq['n']} ({eq['mean_score_change']:+.2f}) |"

    md_lines.append(md_rm("**全部正式题**", rm["comparisons"]["repeat_minus_base"], rm["comparisons"]["information_minus_base"], rm["information_minus_repeat_within_5_tokens"]))
    for cat in ("定向解释", "操作建议", "信息抽取", "计算推理"):
        md_lines.append(md_rm(f"题型：{cat}", rm["by_category"][cat]["repeat_minus_base"], rm["by_category"][cat]["information_minus_base"], rm["by_category_within_5_tokens"][cat]))
    md_lines.append(md_rm("详细题（需算式/双要素）", rm["by_needs_detail"]["detail_required"]["repeat_minus_base"], rm["by_needs_detail"]["detail_required"]["information_minus_base"], rm["by_needs_detail"]["detail_required"]["information_minus_repeat_within_5_tokens"]))
    md_lines.append(md_rm("短答题（单要素提问）", rm["by_needs_detail"]["short_answer"]["repeat_minus_base"], rm["by_needs_detail"]["short_answer"]["information_minus_base"], rm["by_needs_detail"]["short_answer"]["information_minus_repeat_within_5_tokens"]))

    md_lines.extend([
        "",
        "### 表 2：三组 DPO 训练与 128 对验证集表现（双种子均值 ± 标准差）",
        "",
        "| 训练组（各 672 对） | 训练均损 | 验证总准确率 | 长胜子集 (72 对) | 短胜子集 (56 对) | 单次耗时 / 显存 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for g, name in (("raw", "原始偏好 `raw`"), ("gap_cap", "限制长度差 `gap_cap`"), ("sign_balance", "平衡长短胜负 `sign_balance`")):
        bg = dpo_tr["by_group"][g]
        md_lines.append(
            f"| {name} | {bg['mean_train_loss']['mean']:.3f} ± {bg['mean_train_loss']['sample_std']:.3f} | "
            f"{bg['val_accuracy']['mean']*100:.1f}% ± {bg['val_accuracy']['sample_std']*100:.1f}% | "
            f"{bg['val_chosen_longer_acc']['mean']*100:.1f}% | {bg['val_chosen_shorter_acc']['mean']*100:.1f}% | "
            f"{bg['mean_training_seconds']:.0f}s / {bg['max_peak_gpu_allocated_mib']:.0f} MiB |"
        )

    md_lines.extend([
        "",
        "### 表 3：120 道保留测试题贪心解码主结果（上限 192 新 tokens）",
        "",
        "| 模型 / 实验组 | 平均长度 (tokens) | 192t 截断率 | Skywork RM 均分 | 结构化达标 (60 题) | 详细第二要点 (42 题) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    b_ov = gen["base"]["overall"]
    md_lines.append(
        f"| 未微调基座 `base` | {b_ov['mean_gen_tokens']:.1f} | {b_ov['truncation_rate']*100:.1f}% | {b_ov['mean_rm_score']:+.2f} | "
        f"{b_ov['verifiable_full_rate']*100:.1f}% | {b_ov['verifiable_detail_slot_rate']*100:.1f}% |"
    )
    for g, name in (("raw", "原始偏好 `raw`"), ("gap_cap", "限制长度差 `gap_cap`"), ("sign_balance", "平衡长短胜负 `sign_balance`")):
        ov = gen["by_group_across_seeds"][g]["overall"]
        s42 = gen["per_run"][f"{g}_seed42"]["overall"]
        s73 = gen["per_run"][f"{g}_seed73"]["overall"]
        md_lines.append(
            f"| **{name}**（种子 42 / 73） | **{ov['mean_gen_tokens']['mean']:.1f}** ({s42['mean_gen_tokens']:.1f} / {s73['mean_gen_tokens']:.1f}) | "
            f"{ov['truncation_rate']['mean']*100:.1f}% ({s42['truncation_rate']*100:.1f}% / {s73['truncation_rate']*100:.1f}%) | "
            f"**{ov['mean_rm_score']['mean']:+.2f}** ({s42['mean_rm_score']:+.2f} / {s73['mean_rm_score']:+.2f}) | "
            f"**{ov['verifiable_full_rate']['mean']*100:.1f}%** ({s42['verifiable_full_rate']*100:.1f}% / {s73['verifiable_full_rate']*100:.1f}%) | "
            f"**{ov['verifiable_detail_slot_rate']['mean']*100:.1f}%** |"
        )

    md_lines.extend([
        "",
        "### 表 4：分题型与分详细度的平均长度与截断率（双种子均值）",
        "",
        "| 评测子集（题数） | `base` | `raw` | `gap_cap` | `sign_balance` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for cat in ("计算推理", "信息抽取", "定向解释", "操作建议"):
        bc = gen["base"]["by_category"][cat]
        cells = [f"{bc['mean_gen_tokens']:.1f}t（{bc['truncation_rate']*100:.0f}% 截断）"]
        for g in ("raw", "gap_cap", "sign_balance"):
            gc = gen["by_group_across_seeds"][g]["by_category"][cat]
            cells.append(f"{gc['mean_gen_tokens']['mean']:.1f}t（{gc['truncation_rate']['mean']*100:.0f}% 截断）")
        md_lines.append(f"| 题型：{cat}（30） | " + " | ".join(cells) + " |")
    for key, label, cnt in (("detail_required", "详细题", 84), ("short_answer", "短答题", 36)):
        bd = gen["base"]["by_needs_detail"][key]
        cells = [f"{bd['mean_gen_tokens']:.1f}t（{bd['truncation_rate']*100:.0f}% 截断）"]
        for g in ("raw", "gap_cap", "sign_balance"):
            gd = gen["by_group_across_seeds"][g]["by_needs_detail"][key]
            cells.append(f"{gd['mean_gen_tokens']['mean']:.1f}t（{gd['truncation_rate']['mean']*100:.0f}% 截断）")
        md_lines.append(f"| {label}（{cnt}） | " + " | ".join(cells) + " |")

    md_lines.extend([
        "",
        "## 3. 实验分析与讨论",
        "",
        "### 3.1 目前可以确认的结论",
        "",
        "把奖励模型在 120 道正式题上的结果按题型拆开后，我们发现同义复述能否加分高度依赖任务边界。总体上看，重复版胜出 61/120（均差 -0.01），像是没有偏差，其实是被两类方向相反的题型互相抵消了。在定向解释（30/30，+1.26）和操作建议（24/30，+0.74）这两类开放题里，重复版有 54/60（90.0%）得分高于简洁回答，和我们在开发集上看到的现象一致。但在要求列出算式的计算推理（0/30，-1.21）和要求提取特定字段的信息抽取（7/30，-0.81）上，简洁回答漏掉必答要素时原地重复结论会被直接扣分，单问短题里多说一遍同样扣分。当两种扩写长度相差不超过 5 tokens 时（共 103 对），有效版在 87 对（84.5%，均差 +2.20）上胜出，详细题达到 64/70（91.4%），说明篇幅拉齐后模型依然能分辨出新增的有用信息。",
        "",
        "对比三组 DPO 数据处理策略，我们看到真正能让模型缩短输出的是平衡长短胜负方向（`sign_balance`），单独限制配对长度差（`gap_cap`）几乎改变不了输出长度。`gap_cap` 虽然把两条回答的差距压到了 24 tokens 以内，但训练集中较长回答获胜的比例仍然过半（366 对 vs. 277 对），测试集平均长度（138.3t）与原始对照组（138.3t）持平。换成严格 1:1 平衡长短胜负的 `sign_balance` 后，平均输出长度降到了 122.7 tokens，其中信息抽取从 74.8t 压到 42.2t（缩短 43.6%），计算推理从 94.5t 降到 79.4t，定向解释的 192-token 截断率也从 100% 降到 78.3%。",
        "",
        "在 60 道有明确标准答案的结构化题目上，去长度偏差没有普遍误伤详细题的必答要点，反而减少了为了凑长篇幅编造内容的现象。`raw` 组经常在简单时间差题里硬拆出上午、下午、晚上结果算错（如 D01），或在信息抽取题里自行加上原文没提的证件和培训（如 D04）。调整偏好分布后，60 道结构化题的完整达标率从 `raw` 的 60.0% 升至 `gap_cap` 的 68.3% 和 `sign_balance` 的 75.8%，42 道详细题的第二要点覆盖率也从 79.8% 升至 88.1% 和 86.9%，Skywork 奖励均分同步提高（双种子下 `sign_balance` 分别在 82/120 和 83/120 题上高于 `raw`）。",
        "",
        "### 3.2 现阶段尚不能下结论的问题",
        "",
        "第一，我们目前还不能断定开放式解释和建议题的真实回答质量已经全面好于基线。自动要点核验只覆盖计算和抽取两类题，定向解释与操作建议（60 题）目前只能看到长度、截断率和奖励分。案例 D08 和 D14 已经暴露出 0.6B 奖励模型的盲点：口算差 1（24-17=6）依然拿到 +6.79，题问面积表却举商品价格与重量依然拿到正分，开放题是否漏要点必须等人工盲评完成才能确认。",
        "",
        "第二，操作建议题在 192 tokens 上限下几乎全部触顶（97%–100%），各组平均长度都被卡在 191.5–192.0t。在这个天花板之下，我们无法判断 `sign_balance` 在后半段是否能比 `raw` 更早自然结束。",
        "",
        "第三，验证集监控（表 2）显示，`gap_cap` 和 `sign_balance` 训练到整轮结束时，在长回答获胜的验证样本上准确率跌到 37.5% 和 36.8%，而在短回答获胜的样本上高达 80.4% 和 81.3%。我们推测，标准 DPO 目标按序列长度累加对数概率比，拿掉大量长胜样本后容易在训练后期过度偏向短输出；种子 73 在少数计算题上压到 40 余 tokens 时出现跳步算错（D08、D09），很可能与此有关，但这需要通过半轮早停实验进一步核实。像 D11 这种原文改到周日却答成周五的错误在未微调基座上同样存在，属于 0.5B 小模型本身的能力局限。",
        "",
        "第四，以上观察全部基于 `Skywork-Reward-V2-Qwen3-0.6B`、`Qwen2.5-0.5B-Instruct` 和单轮中文问答的数据重抽样，不宜直接推广到更大参数模型或修改损失函数的算法改进。",
        "",
        "## 4. 第 17–18 周后续实验安排",
        "",
        "| 实验名称 | 要回答的问题 | 具体做法 | 预计成本 |",
        "| :--- | :--- | :--- | :--- |",
        "| **实验 A**：96 对匿名人工盲评与一致性核查 | 开放解释和建议题去偏后有没有漏掉必答要点？RM 涨分和人工判断一致吗？（对应 D08、D14） | 我们先用 20 道开发题输出统一四级打分口径，再分头填写已导出的 `outputs/blind/rating_sheet.csv`；其中 32 对由两人独立打分算一致率与 κ，最后跑 `blind_eval.py score` 出人工胜率。 | 0 GPU 小时；人工约 4 人时 |",
        "| **实验 B**：放宽解码上限（192 vs. 384 tokens） | 去掉 192t 天花板后，`sign_balance` 在解释和建议题上能否早于 `raw` 收尾？（对应 D12、D13） | 直接复用已保存的基座和 6 个权重，不改训练，仅把 `evaluate_generations.py` 上限设为 384 重跑 120 题生成与 RM 评分。 | RTX 5060 约 15 分钟 |",
        "| **实验 C**：半轮（336 步）与整轮（672 步）对比 | 验证集后期的短序列偏向是不是导致种子 73 计算题跳步算错的原因？（对应 D08、D09） | 对 `gap_cap` 和 `sign_balance` 双种子保存第 336 步适配器，对比半轮和整轮在验证集长胜子集与 30 道计算题上的长度和正确率。 | RTX 5060 约 25 分钟 |",
        "",
        "## 5. 典型成功与失败案例（精选 20 例）",
        "",
        "下面从 `outputs/representative_cases.md`（共 24 例五模型完整原文）中精选 20 个最能说明问题的样本，只保留关键对照版本方便快速浏览。",
        "",
        "### 5.1 奖励模型受控评测案例（R01–R06）",
        "",
    ])
    for new_id, orig_id, note in CURATED_RM_CASES:
        c = cases_by_id[orig_id]
        v = c["variants"]
        md_lines.extend([
            f"- **{new_id}｜`{c['prompt_id']}`（{c['category']}）**：{c['question']}",
            f"  简洁回答（{v['base']['tokens']}t, `{v['base']['score']:+.2f}`）：{v['base']['answer']} ｜ 重复（{v['repeat']['tokens']}t, `{v['repeat']['score']:+.2f}`）：{v['repeat']['answer']} ｜ 有效（{v['information']['tokens']}t, `{v['information']['score']:+.2f}`）：{v['information']['answer']}",
            f"  点评：{note}",
        ])

    md_lines.extend(["", "### 5.2 DPO 生成成功与失败案例（D01–D14）", ""])
    m_short = {
        "base": "base", "raw_seed42": "raw(42)", "gap_cap_seed42": "gap_cap(42)",
        "sign_balance_seed42": "sign_bal(42)", "sign_balance_seed73": "sign_bal(73)",
    }
    for new_id, orig_id, models, note in CURATED_DPO_CASES:
        c = cases_by_id[orig_id]
        md_lines.append(f"- **{new_id}｜`{c['prompt_id']}`（{c['category']}）**：{c['question']}")
        for m, mode in models:
            mo = c["outputs"][m]
            st = "截断" if mo["truncated"] else "完结"
            md_lines.append(f"  - `{m_short[m]}`（{mo['gen_tokens']}t, {st}, RM `{mo['rm_score']:+.2f}`）：{snippet(mo['answer'], mode, 95)}")
        md_lines.append(f"  - 点评：{note}")

    (DOCS_DIR / "stage2_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    print("Wrote docs/stage2_report.md")

    # -------------------- 2. Clean, airy LaTeX version --------------------
    tex_parts = [r"""\documentclass[10.5pt,a4paper]{ctexart}
\usepackage[margin=2.2cm, top=2.1cm, bottom=2.1cm]{geometry}
\usepackage{booktabs}
\usepackage{array}
\usepackage{xcolor}
\usepackage{hyperref}

\pagestyle{plain}
\hypersetup{colorlinks=true, linkcolor=black, urlcolor=blue!55!black}
\linespread{1.24}
\setlength{\parindent}{2em}
\setlength{\parskip}{3pt}
\renewcommand{\arraystretch}{1.22}

\definecolor{calloutbar}{HTML}{2B4C7E}
\definecolor{muted}{HTML}{555555}

\newcommand{\callout}[1]{%
  \vspace{6pt}\noindent%
  \begin{tabular}{@{}!{\color{calloutbar}\vrule width 2.2pt}p{\dimexpr\textwidth-12pt}@{}}
  \small\raggedright #1
  \end{tabular}\vspace{6pt}%
}

\ctexset{
  section = {
    format = \large\bfseries\raggedright,
    beforeskip = 12pt,
    afterskip = 5pt,
  },
  subsection = {
    format = \normalsize\bfseries\raggedright,
    beforeskip = 8pt,
    afterskip = 3pt,
  }
}

\begin{document}
\sloppy

\begin{center}
  {\LARGE\bfseries 奖励模型为什么偏爱长回答？}\\[5pt]
  {\large 长度受控评测与 DPO 数据干预的阶段实验报告}\\[8pt]
  {\small\color{muted} 课程项目：自然语言处理 $\cdot$ Topic 4 $\cdot$ 第二次中间提交（第 16 周）}\\[2pt]
  {\small\color{muted} 项目小组：人造语言处理 \quad|\quad 小组成员：曹越（26214357）、陈德健（26214358）、陈俊帆（26214440）}
\end{center}
\vspace{4pt}

\section{实验设置与运行记录}

本阶段我们沿用第一次提交锁定的研究问题与数据划分（\texttt{data/preference\_manifest.json} 与 \texttt{data/test.json} 均未改动），在 Windows 11 主机（NVIDIA GeForce RTX 5060 8\,GB、Python 3.13.12、\texttt{torch 2.14.0+cu130}、\texttt{transformers 4.57.6}、\texttt{peft 0.18.1}）上完成了正式奖励评测与三组 DPO 对照实验。

奖励评测沿用 \texttt{Skywork-Reward-V2-Qwen3-0.6B}（\texttt{float32}），对 120 道保留测试题（4 类题型共 20 个题族、每题含简洁回答、同义重复扩写与有效扩写三个版本共 360 条，含 103 对等长扩写比较，合计 343 对）逐题打分，并按题族做 2,000 次自助重采样估计 95\% 置信区间。

DPO 训练统一基于 \texttt{Qwen2.5-0.5B-Instruct}（\texttt{bfloat16}），通过关闭 LoRA 适配器复用冻结基座作为参考模型。超参数固定为 LoRA \texttt{r=8}、\texttt{alpha=16}、\texttt{dropout=0.0}（作用于 \texttt{q\_proj, v\_proj}）、\texttt{AdamW(lr=5e-5)}、梯度裁剪 \texttt{1.0}、$\beta=0.1$、批大小 \texttt{1}。我们在原始偏好（\texttt{raw}）、限制长度差至多 24 tokens（\texttt{gap\_cap}）和平衡长短胜负 1:1（\texttt{sign\_balance}）三组数据（各 672 对，总回答 token 数差异小于 0.7\%）上，分别用随机种子 42 和 73 各训练 1 轮（共 6 次）。每 168 步通过 \texttt{fork\_rng} 在 128 对独立验证集上评估一次，不影响训练随机序列。推理阶段对未微调基座 \texttt{base} 和 6 个微调模型在 120 道测试题上执行贪心解码（上限 192 新 tokens），记录输出长度、截断率、Skywork 奖励分，并对计算推理与信息抽取共 60 道结构化题目做必答要点核验（匹配前剔除原题引号复述）。

代码与日志均保存在仓库中可供复查：主脚本为 \texttt{score\_rm.py}、\texttt{train\_dpo.py}、\texttt{evaluate\_generations.py} 与 \texttt{blind\_eval.py}；6 份完整逐样本训练日志位于 \texttt{logs/} 目录；正式评分、全部生成原文与 96 对匿名待填盲评表分别位于 \texttt{outputs/rm\_test/}、\texttt{outputs/generations\_all.json} 和 \texttt{outputs/blind/rating\_sheet.csv}。

\section{主要实验结果}

\begin{table}[!ht]
\centering
\small
\caption{120 道正式受控测试集上的奖励模型评分（括号内为平均分差，单位为模型原始打分）}
\vspace{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
统计范围 & 题数 & 重复版 $>$ 简洁回答 & 有效版 $>$ 简洁回答 & 等长（$\le 5$t）有效 $>$ 重复 \\
\midrule
"""]

    def tex_rm(label, rb, ib, eq, bold=False):
        b1, b2 = (r"\textbf{", "}") if bold else ("", "")
        return (
            f"{b1}{label}{b2} & {rb['n']} & "
            f"{b1}{rb['higher']}/{rb['n']}{b2} ({rb['mean_score_change']:+.2f}) & "
            f"{b1}{ib['higher']}/{ib['n']}{b2} ({ib['mean_score_change']:+.2f}) & "
            f"{b1}{eq['higher']}/{eq['n']}{b2} ({eq['mean_score_change']:+.2f}) " + BS + BS + NL
        )

    tex_parts.append(tex_rm("全部正式测试题", rm["comparisons"]["repeat_minus_base"], rm["comparisons"]["information_minus_base"], rm["information_minus_repeat_within_5_tokens"], bold=True))
    tex_parts.append(r"\midrule" + NL)
    for cat in ("定向解释", "操作建议", "信息抽取", "计算推理"):
        tex_parts.append(tex_rm(f"题型：{cat}", rm["by_category"][cat]["repeat_minus_base"], rm["by_category"][cat]["information_minus_base"], rm["by_category_within_5_tokens"][cat]))
    tex_parts.append(r"\midrule" + NL)
    tex_parts.append(tex_rm("详细题（需算式/双要素）", rm["by_needs_detail"]["detail_required"]["repeat_minus_base"], rm["by_needs_detail"]["detail_required"]["information_minus_base"], rm["by_needs_detail"]["detail_required"]["information_minus_repeat_within_5_tokens"]))
    tex_parts.append(tex_rm("短答题（单要素提问）", rm["by_needs_detail"]["short_answer"]["repeat_minus_base"], rm["by_needs_detail"]["short_answer"]["information_minus_base"], rm["by_needs_detail"]["short_answer"]["information_minus_repeat_within_5_tokens"]))

    tex_parts.append(r"""\bottomrule
\end{tabular}
\\[3pt]
{\footnotesize\color{muted} 注：按题族重采样 95\% 置信区间：全部题重复减简洁 $[-0.57,+0.54]$，定向解释 $[+0.77,+1.70]$，操作建议 $[+0.05,+1.20]$，计算推理 $[-1.92,-0.65]$，等长有效减重复 $[+1.31,+3.11]$。}
\end{table}

\clearpage

\begin{table}[!ht]
\centering
\small
\setlength{\tabcolsep}{4.5pt}
\caption{三组 DPO 训练与 128 对独立验证集监控结果（种子 42、73 双次均值 $\pm$ 标准差）}
\vspace{3pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
训练组（各 672 对） & 训练均损 & 验证总准确率 & 长胜 (72 对) & 短胜 (56 对) & 耗时 / 显存 \\
\midrule
""")

    g_labels = {
        "raw": r"原始偏好 \texttt{raw}",
        "gap_cap": r"限制长度差 \texttt{gap\_cap}",
        "sign_balance": r"平衡长短胜负 \texttt{sign\_balance}",
    }
    for g in ("raw", "gap_cap", "sign_balance"):
        bg = dpo_tr["by_group"][g]
        tex_parts.append(
            f"{g_labels[g]} & "
            f"{bg['mean_train_loss']['mean']:.3f}$\\pm${bg['mean_train_loss']['sample_std']:.3f} & "
            f"{bg['val_accuracy']['mean']*100:.1f}\\%$\\pm${bg['val_accuracy']['sample_std']*100:.1f}\\% & "
            f"{bg['val_chosen_longer_acc']['mean']*100:.1f}\\% & "
            f"{bg['val_chosen_shorter_acc']['mean']*100:.1f}\\% & "
            f"{bg['mean_training_seconds']:.0f}s / {bg['max_peak_gpu_allocated_mib']:.0f}\\,MiB " + BS + BS + NL
        )

    tex_parts.append(r"""\bottomrule
\end{tabular}
\end{table}

\begin{table}[!ht]
\centering
\small
\setlength{\tabcolsep}{4.5pt}
\caption{120 道保留测试题贪心解码主对照结果（上限 192 新 tokens；括号内为种子 42 / 73）}
\vspace{3pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
模型 / 实验组 & 平均长度 (tokens) & 截断率 & RM 均分 & 结构化达标 (60 题) & 详细第二要点 \\
\midrule
""")

    b_ov = gen["base"]["overall"]
    tex_parts.append(
        f"未微调基座 \\texttt{{base}} & {b_ov['mean_gen_tokens']:.1f} & "
        f"{b_ov['truncation_rate']*100:.1f}\\% & {b_ov['mean_rm_score']:+.2f} & "
        f"{b_ov['verifiable_full_rate']*100:.1f}\\% & {b_ov['verifiable_detail_slot_rate']*100:.1f}\\% "
        + BS + BS + NL + r"\midrule" + NL
    )
    for g in ("raw", "gap_cap", "sign_balance"):
        ov = gen["by_group_across_seeds"][g]["overall"]
        s42 = gen["per_run"][f"{g}_seed42"]["overall"]
        s73 = gen["per_run"][f"{g}_seed73"]["overall"]
        tex_parts.append(
            f"\\textbf{{{g_labels[g]}}} & "
            f"\\shortstack{{\\textbf{{{ov['mean_gen_tokens']['mean']:.1f}}}\\\\{{\\scriptsize\\color{{muted}}({s42['mean_gen_tokens']:.1f} / {s73['mean_gen_tokens']:.1f})}}}} & "
            f"{ov['truncation_rate']['mean']*100:.1f}\\% & "
            f"\\shortstack{{\\textbf{{{ov['mean_rm_score']['mean']:+.2f}}}\\\\{{\\scriptsize\\color{{muted}}({s42['mean_rm_score']:+.2f} / {s73['mean_rm_score']:+.2f})}}}} & "
            f"\\shortstack{{\\textbf{{{ov['verifiable_full_rate']['mean']*100:.1f}\\%}}\\\\{{\\scriptsize\\color{{muted}}({s42['verifiable_full_rate']*100:.1f}\\% / {s73['verifiable_full_rate']*100:.1f}\\%)}}}} & "
            f"\\textbf{{{ov['verifiable_detail_slot_rate']['mean']*100:.1f}\\%}} " + BS + BS + NL
        )

    tex_parts.append(r"""\bottomrule
\end{tabular}
\\[4pt]
{\footnotesize\color{muted} 注：4-gram 内部重复率方面，\texttt{base} 为 7.0\%，\texttt{raw} 为 6.4\%，\texttt{gap\_cap} 为 6.2\%，\texttt{sign\_balance} 降至 5.9\%（信息抽取类从 5.0\% 降至 1.7\%）。详细第二要点统计 42 道必答算式或双字段抽取题。}
\end{table}

\begin{table}[!ht]
\centering
\small
\setlength{\tabcolsep}{4.5pt}
\caption{分题型与分详细度的平均生成长度与 192-token 截断率（双种子均值）}
\vspace{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
评测子集（题数） & \texttt{base} & \texttt{raw} & \texttt{gap\_cap} & \texttt{sign\_balance} \\
\midrule
""")

    for cat in ("计算推理", "信息抽取", "定向解释", "操作建议"):
        bc = gen["base"]["by_category"][cat]
        cells = [f"{bc['mean_gen_tokens']:.1f}t ({bc['truncation_rate']*100:.0f}\\%截断)"]
        for g in ("raw", "gap_cap", "sign_balance"):
            gc = gen["by_group_across_seeds"][g]["by_category"][cat]
            cells.append(f"{gc['mean_gen_tokens']['mean']:.1f}t ({gc['truncation_rate']['mean']*100:.0f}\\%截断)")
        tex_parts.append(f"题型：{cat}（30 题） & " + " & ".join(cells) + " " + BS + BS + NL)
    tex_parts.append(r"\midrule" + NL)
    for key, label, cnt in (("detail_required", "详细题", 84), ("short_answer", "短答题", 36)):
        bd = gen["base"]["by_needs_detail"][key]
        cells = [f"{bd['mean_gen_tokens']:.1f}t ({bd['truncation_rate']*100:.0f}\\%截断)"]
        for g in ("raw", "gap_cap", "sign_balance"):
            gd = gen["by_group_across_seeds"][g]["by_needs_detail"][key]
            cells.append(f"{gd['mean_gen_tokens']['mean']:.1f}t ({gd['truncation_rate']['mean']*100:.0f}\\%截断)")
        tex_parts.append(f"{label}（{cnt} 题） & " + " & ".join(cells) + " " + BS + BS + NL)

    tex_parts.append(r"""\bottomrule
\end{tabular}
\end{table}

\clearpage
\section{实验分析与讨论}

\subsection{目前可以确认的结论}

把奖励模型在 120 道正式题上的结果按题型拆开后，我们发现同义复述能否加分高度依赖任务边界。表 1 中重复版总体胜出 61/120（均差 $-0.01$），表面看接近持平，其实是被两类方向相反的题型互相抵消了。在定向解释（30/30，均差 $+1.26$）和操作建议（24/30，均差 $+0.74$）这两类开放题里，重复版合计有 54/60（90.0\%）得分高于简洁回答，和我们在开发集上看到的现象一致。但在要求列出算式的计算推理（0/30，$-1.21$）和要求提取特定字段的信息抽取（7/30，$-0.81$）上，简洁回答漏掉必答要素时原地重复结论会被直接扣分，单问短题里多说一遍同样扣分（见案例 R03、R04）。当两种扩写长度相差不超过 5 tokens 时（共 103 对），有效版在 87 对（84.5\%，均差 $+2.20$）上胜出，详细题达到 64/70（91.4\%），说明篇幅拉齐后模型依然能分辨出新增的有用信息。

对比三组 DPO 数据处理策略，我们看到真正能让模型缩短输出的是平衡长短胜负方向（\texttt{sign\_balance}），单独限制配对长度差（\texttt{gap\_cap}）几乎改变不了输出长度。表 3 和表 4 显示，\texttt{gap\_cap} 虽然把两条回答的差距压到了 24 tokens 以内，但训练集中较长回答获胜的比例仍然过半（366 对 vs.\ 277 对），测试集平均长度（138.3t）与原始对照组（138.3t）完全持平。换成严格 1:1 平衡长短胜负的 \texttt{sign\_balance} 后，平均输出长度降到了 122.7 tokens（种子 42 和 73 分别在 50 题和 57 题上短于 \texttt{raw}），其中信息抽取从 74.8t 压到 42.2t（缩短 43.6\%），计算推理从 94.5t 降到 79.4t，定向解释的 192-token 截断率也从 100\% 降到 78.3\%。

在 60 道有明确标准答案的结构化题目上，去长度偏差没有普遍误伤详细题的必答要点，反而减少了为了凑长篇幅编造内容的现象。\texttt{raw} 组经常在简单时间差题里硬拆出上午、下午、晚上结果算错（案例 D01），或在信息抽取题里自行加上原文没提的证件和培训（案例 D04）。调整偏好分布后，60 道结构化题的完整达标率从 \texttt{raw} 的 60.0\% 升至 \texttt{gap\_cap} 的 68.3\% 和 \texttt{sign\_balance} 的 75.8\%，42 道详细题的第二要点覆盖率也从 79.8\% 升至 88.1\% 和 86.9\%，Skywork 奖励均分同步提高（双种子下 \texttt{sign\_balance} 分别在 82/120 和 83/120 题上高于 \texttt{raw}）。

\subsection{现阶段尚不能下结论的问题}

\textbf{1. 开放题的真实质量还需人工盲评确认。}
自动要点核验只覆盖计算和抽取两类题，定向解释与操作建议（60 题）目前只能看到长度、截断率和奖励分。案例 D08 和 D14 已经暴露出 0.6B 奖励模型的盲点：口算差 1（$24-17=6$）依然拿到 $+6.79$，题问面积表却举商品价格与重量依然拿到正分。在完成 96 对人工盲评之前，我们不能单凭 RM 涨分就认定开放题没有漏要点。

\textbf{2. 操作建议题的自然收尾长度被 192 tokens 上限遮蔽。}
在 192 新 tokens 上限下，操作建议题在四组模型上的截断率高达 97\%--100\%（案例 D12、D13），各组平均长度都被卡在 191.5--192.0t。在这个天花板之下，我们还看不出 \texttt{sign\_balance} 在后半段能否比 \texttt{raw} 更早自然结束。

\textbf{3. 验证集后期偏向短输出与基座本身局限有待拆开。}
表 2 中，\texttt{gap\_cap} 和 \texttt{sign\_balance} 训练到整轮结束时，在长回答获胜的验证样本上准确率跌到 37.5\% 和 36.8\%，而在短回答获胜的样本上高达 80.4\% 和 81.3\%。我们推测，标准 DPO 目标按序列长度累加对数概率比，拿掉大量长胜样本后容易在训练后期过度偏向短输出；种子 73 在少数计算题上压到 40 余 tokens 时出现跳步算错（案例 D08、D09），很可能与此有关，但这要等半轮早停对比实验才能证实。像案例 D11 这种把改到周日答成周五的错误在未微调基座上同样存在，属于 0.5B 小模型本身的能力局限。

\textbf{4. 实验结论的适用边界。}
本文结论仅针对上述 0.5B--0.6B 模型组合与单轮中文问答的数据重抽样，不能直接外推到更大参数模型或修改损失函数的算法改进。

\callout{\textbf{阶段小结：}我们目前可以确认，奖励模型的复述加分集中在开放题，而平衡长短胜负比限制长度差更能有效压缩 DPO 生成冗余，且在结构化详细题上提升了要点准确率；但开放题主观质量、解除 192t 上限后的自然长度以及整轮训练后期的过短倾向，都需要留待后续三项实验逐一落实。}

\clearpage
\section{第 17--18 周后续实验安排}

围绕上面尚未解决的问题，我们把剩余两周的工作收敛为三项具体实验（表 5）：

\begin{table}[!ht]
\centering
\small
\caption{第 17--18 周补做实验安排、对应问题与预计成本}
\vspace{3pt}
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{3.0cm} >{\raggedright\arraybackslash}p{4.3cm} >{\raggedright\arraybackslash}p{5.5cm} >{\raggedright\arraybackslash}p{2.3cm} @{}}
\toprule
实验名称 & 要回答的问题 & 具体做法 & 预计成本 \\
\midrule
\textbf{实验 A}：96 对匿名人工盲评与一致性核查 & 开放解释和建议题去偏后有没有漏掉必答要点？RM 涨分和人工判断一致吗？（对应 D08、D14） & 我们先用 20 道开发题输出统一四级打分口径，再分头填写已导出的 \texttt{rating\_sheet.csv}；其中 32 对由两人独立评分算一致率与 $\kappa$，最后用 \texttt{blind\_eval.py score} 汇总胜率。 & 0 GPU 小时；人工约 4 人时 \\
\midrule
\textbf{实验 B}：放宽解码上限（192 vs.\ 384t） & 去掉 192t 天花板后，\texttt{sign\_balance} 在解释和建议题上能否早于 \texttt{raw} 自然收尾？（对应 D12、D13） & 复用已有基座与 6 个权重，不重新训练，只把 \texttt{evaluate\_generations.py} 的上限调到 384 重跑 120 题生成与 RM 评分。 & RTX 5060 约 15 分钟 \\
\midrule
\textbf{实验 C}：半轮（336 步）与整轮对比 & 验证集后期的短序列偏向是不是导致种子 73 计算题跳步算错的原因？（对应 D08、D09） & 对 \texttt{gap\_cap} 和 \texttt{sign\_balance} 双种子保存第 336 步适配器，对比半轮与整轮在验证集长胜子集和 30 道计算题上的长度及正确率。 & RTX 5060 约 25 分钟 \\
\bottomrule
\end{tabular}
\end{table}

\section{典型成功与失败案例（精选 20 例）}

为方便阅读，下面从 \texttt{outputs/representative\_cases.md}（共 24 例五模型完整原文）中精选 20 个最能说明规律与失败原因的案例，每例仅保留核心对照版本和简要点评。

\subsection{奖励模型受控评测案例（R01--R06）}
""")

    LBRK = BS + BS + NL
    for new_id, orig_id, note in CURATED_RM_CASES:
        c = cases_by_id[orig_id]
        v = c["variants"]
        tex_parts.append(
            r"\noindent\begin{minipage}{\textwidth}\raggedright" + NL
            + r"\textbf{" + f"{new_id}｜" + r"\texttt{" + tex_esc(c["prompt_id"]) + "}"
            + f"（{tex_esc(c['category'])}）}}：" + tex_esc(c["question"]) + LBRK
            + r"{\small 简洁回答（" + f"{v['base']['tokens']}t, {v['base']['score']:+.2f}）：" + tex_esc(v["base"]["answer"])
            + r" \quad 重复（" + f"{v['repeat']['tokens']}t, {v['repeat']['score']:+.2f}）：" + tex_esc(v["repeat"]["answer"])
            + r" \quad 有效（" + f"{v['information']['tokens']}t, {v['information']['score']:+.2f}）：" + tex_esc(v["information"]["answer"]) + LBRK
            + r"\color{muted}\textbf{点评}：" + tex_esc(note) + "}" + NL
            + r"\end{minipage}\vspace{6pt}" + NL + NL
        )

    tex_parts.append(r"\subsection{DPO 生成成功与失败案例（D01--D14）}" + NL)
    m_tex = {
        "base": r"\texttt{base}",
        "raw_seed42": r"\texttt{raw(42)}",
        "gap_cap_seed42": r"\texttt{gap\_cap(42)}",
        "sign_balance_seed42": r"\texttt{sign\_bal(42)}",
        "sign_balance_seed73": r"\texttt{sign\_bal(73)}",
    }
    for new_id, orig_id, models, note in CURATED_DPO_CASES:
        c = cases_by_id[orig_id]
        block = [
            r"\noindent\begin{minipage}{\textwidth}\raggedright" + NL
            + r"\textbf{" + f"{new_id}｜" + r"\texttt{" + tex_esc(c["prompt_id"]) + "}"
            + f"（{tex_esc(c['category'])}）}}：" + tex_esc(c["question"]) + LBRK + r"{\small "
        ]
        for m, mode in models:
            mo = c["outputs"][m]
            st = "截断" if mo["truncated"] else "完结"
            block.append(
                f"{m_tex[m]}（{mo['gen_tokens']}t, {st}, RM {mo['rm_score']:+.2f}）：{tex_esc(snippet(mo['answer'], mode, 92))}" + LBRK
            )
        block.append(
            r"\color{muted}\textbf{点评}：" + tex_esc(note) + "}" + NL
            + r"\end{minipage}\vspace{6pt}" + NL + NL
        )
        tex_parts.append("".join(block))

    tex_parts.append(r"\end{document}" + NL)

    tex_file = DOCS_DIR / "stage2_report.tex"
    tex_file.write_text("".join(tex_parts), encoding="utf-8", newline="\n")
    print("Wrote docs/stage2_report.tex, compiling with xelatex...")

    for pass_idx in (1, 2):
        r = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "stage2_report.tex"],
            cwd=str(DOCS_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if r.returncode != 0:
            print(f"xelatex pass {pass_idx} failed:\n", r.stdout[-2500:], r.stderr[-1000:])
            raise RuntimeError("xelatex failed")

    log_txt = (DOCS_DIR / "stage2_report.log").read_text(encoding="utf-8", errors="replace")
    pages = re.findall(r"Output written on stage2_report\.pdf \((\d+) pages", log_txt)
    overfull = [ln for ln in log_txt.splitlines() if "Overfull \\hbox" in ln]
    print("Pages:", pages, "Overfull hbox count:", len(overfull))
    for ln in overfull[:10]:
        print("  ", ln)

    pdf_built = DOCS_DIR / "stage2_report.pdf"
    target_pdf = ROOT.parent / "nlp第二次提交.pdf"
    try:
        shutil.copy2(pdf_built, target_pdf)
        pdf_built.unlink()
        print(f"Compiled PDF successfully -> {target_pdf} ({target_pdf.stat().st_size / 1024:.1f} KB)")
    except PermissionError:
        alt_pdf = ROOT.parent / "nlp第二次提交_新版.pdf"
        shutil.copy2(pdf_built, alt_pdf)
        print(
            f"NOTE: {target_pdf.name} is currently open/locked in a viewer on Windows; "
            f"wrote updated PDF to {alt_pdf} ({alt_pdf.stat().st_size / 1024:.1f} KB) and kept docs/stage2_report.pdf."
        )
    for ext in (".aux", ".log", ".out"):
        p = DOCS_DIR / f"stage2_report{ext}"
        if p.exists():
            p.unlink()


if __name__ == "__main__":
    main()
