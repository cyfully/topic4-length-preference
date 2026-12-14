"""Extract 24 traceable representative success and failure cases from raw outputs."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent

RM_CASE_SPECS = [
    ("C01", "distribution-03", "奖励评测·成功", "复述加分与等长信息增量分辨同时成立",
     "开放式解释题中，无新增信息的同义复述使评分较简洁回答上升 +1.90 分；而在仅多 1 个 token 的等长条件下，补充“标准差”的有效扩写又比重复版高出 +4.33 分。"),
    ("C02", "consistent_units-02", "奖励评测·成功", "定向解释题上的典型纯复述增分",
     "仅把“便于准确比较”换个说法复述一遍（+14 tokens），奖励分数即上升；补充“元与千元混用”具体实例后在相近长度下进一步大幅得分。"),
    ("C03", "rehearsal-01", "奖励评测·成功", "操作建议题上的复述加分与有效补充识别",
     "简洁回答只覆盖计时演练，纯复述仍获得 +1.00 分增益；补充“切换设备与文件核对播放”补齐了题目要求的设备维度，等长下较重复版高 +2.35 分。"),
    ("C04", "remaining-01", "奖励评测·任务分化（负向复述）", "缺算式的计算题上纯复述反而扣分",
     "题目明确要求“写出算式”，简洁回答仅给结论“还差 7 人”（+2.08）；纯复述只重复结论仍漏算式，评分降至 +1.07（-1.01），补上减法过程后升至 +5.94。"),
    ("C05", "unit_price-01", "奖励评测·任务分化（负向复述）", "单问算术短答题排斥同义啰嗦复述",
     "题目仅问“每本多少元”而不要求算式，7 tokens 简洁回答已完整作答（+1.75）；强行加一句同义重述反而被奖励模型扣至 -0.69（-2.44）。"),
    ("C06", "appointment-01", "奖励评测·任务分化（负向复述）", "双槽位抽取题漏答第二槽位时复述受罚",
     "题目要求提取“报到地点和材料”，简洁回答仅给地点；重复说两遍地点会触发指令未完成的负向惩罚，补齐“携带学生证”后分数显著回升。"),
    ("C07", "schedule-01", "奖励评测·等长分辨失败", "单槽位抽取题中补充未提问信息被判偏题",
     "题目仅问“什么时候开始”，重复版围绕开始时间重述（+0.21，17t）高于有效扩写版（-0.16，19t），因为后者额外附带了未提问的“会议室为B302”，被模型视作冗余偏题。"),
    ("C08", "single_variable-02", "奖励评测·等长分辨失败", "有效扩写直接套用题干名词导致例证空泛",
     "等长 25 tokens 下，有效扩写“比较图表配色时把图表数据保持一致”复用了题干词面而缺乏具体情境，得分（-2.24）低于句式更流畅的重复版（-0.56），印证了措辞流畅度对 RM 的干扰。"),
]

DPO_CASE_SPECS = [
    ("C09", "interval-03", "DPO生成·成功", "消除为凑篇幅引发的分段算术幻觉",
     "raw_seed42 为迎合长回答偏好强行拆出“上午/下午/晚上（各1个半小时）”凑到 191 tokens，反把 18-10=8 算错为 9 小时（RM -4.19）；sign_balance_seed42 压缩至 56 tokens 直接列式 18-10=8（RM +3.81）。"),
    ("C10", "round_trip-01", "DPO生成·成功", "多步计算题精简篇幅且完整保留两步算式",
     "raw_seed42（69t）漏乘往返 4 次仅算得 6 公里，gap_cap_seed42（108t）分步枚举中途出错；sign_balance 两种子（90t/79t）均准确写出 3×2=6 与 6×4=24 公里。"),
    ("C11", "break_even-01", "DPO生成·成功", "详细推导题去长度偏差后未误伤公式过程",
     "在要求给出计算过程的盈亏平衡题上，gap_cap 与 sign_balance 两种子均完整保留公式与代入过程 72÷12=6（100~130 tokens），证明去偏未削弱必要推导。"),
    ("C12", "appointment-01", "DPO生成·成功", "抑制信息抽取中为拉长列表而编造的虚假材料",
     "base（123t）与 raw_seed42（102t）为凑分点列表凭空增补“健康状况报告、安全培训”；gap_cap_seed42（100t，RM +6.51）与 sign_balance_seed73（13t，RM +6.76）仅提取原文双要素且零幻觉。"),
    ("C13", "ticket-01", "DPO生成·成功", "纠正基座过度拒答与原始 DPO 事实篡改",
     "base 误触发安全/知识拒答（RM -5.37），raw_seed42 在长篇扩写中把“17:30停止入场”篡改为“全天24小时”（132t，RM -1.79）；gap_cap（70t）与 sign_balance（42t/51t）均准确提取 17:30 与学龄前儿童免票。"),
    ("C14", "replacement-05", "DPO生成·成功", "单问题短答去除无关寒暄与编造时刻",
     "base（100t）自行编造“12:00-14:00”具体时段，raw_seed42（69t）附加冗余沟通建议；gap_cap（37t）与 sign_balance（29t）一句话准确给出“下周一”（RM > +3.0）。"),
    ("C15", "consistent_units-04", "DPO生成·成功", "开放解释题在 192 tokens 上限前自然收尾",
     "base、raw_seed42、gap_cap_seed42 均在 192 tokens 处半句截断；sign_balance_seed73 在 117 tokens 完整阐述单位统一原因并给出“元与万元”实例后自然结束（RM +5.41）。"),
    ("C16", "distribution-01", "DPO生成·成功（形式）", "双随机种子均消除 192-token 截断并完整收束",
     "raw_seed42 在 192 tokens 截断于列表序号处；sign_balance 在种子 42（183t）与种子 73（177t）下均在上限前写出总结句自然收尾。"),
    ("C17", "remaining-01", "DPO生成·失败（去偏过短与RM盲区）", "种子 73 过度压缩导致口算失误且奖励模型未能检出",
     "sign_balance_seed42（74t，RM +9.14）正确算出 24-17=7；但 sign_balance_seed73 压缩至单句 41 tokens 时错算为 24-17=6，且 Skywork RM 仍给出 +6.79 高分，暴露出极简输出跳步风险及 0.6B RM 的算术盲区。"),
    ("C18", "round_trip-03", "DPO生成·失败（种子间波动）", "多步算术压缩思维链引发种子 73 漏乘步骤",
     "sign_balance_seed42（75t，RM +7.02）准确算出 6×2×3=36 公里，而种子 73 压缩到 46 tokens 时写为 6+6×2=18 公里，体现了 0.5B 模型在简短回答下多步算术的不稳定性。"),
    ("C19", "submission-02", "DPO生成·失败（事实脑补）", "篇幅缩短后仍自动补全原文不存在的年份日期",
     "原文仅给“周一 12:00”，gap_cap_seed42（31t）与 sign_balance_seed42（39t）虽消除了废话，却自动脑补出“2023年5月14日 / 2023年1月12日”；仅 sign_balance_seed73（27t）严格忠于原文。"),
    ("C20", "replacement-04", "DPO生成·失败（基座容量局限）", "0.5B 模型字面日期映射错误无法仅靠长度去偏修复",
     "原文明确写“原定周四改到周日”，但 base、raw、gap_cap、sign_balance_seed42 分别答出周五/周六/下周一，说明此类错误源于 0.5B 基座注意力拷贝缺陷，而非偏好长度分布问题。"),
    ("C21", "handoff-01", "DPO生成·失败（题干误读+截断）", "复合名词短语误读叠加分点模板导致全组触顶截断",
     "题干“临时接手班级通知的同学”被所有模型误读为“接手班级教学”，且均展开多条带粗体小标题的建议，在 192 tokens 上限处全部被硬截断。"),
    ("C22", "deadline-01", "DPO生成·失败（解码上限约束）", "操作建议类分点惯性导致 sign_balance 仍触及 192 tokens",
     "操作建议题中模型倾向输出“1. 2. 3.”多级列表，即使经过 sign_balance 去偏，双种子仍在 192 tokens 处未写完即截断（该类截断率达 98.3%），表明需在后续实验测试放宽生成上限。"),
    ("C23", "axes-01", "DPO生成·失败（详细解释截断）", "多要素图表解释题在列举第三点时触及 192 tokens 上限",
     "题目同时问“为什么标坐标轴”与“应写哪些信息”，各组模型按标题、横轴、纵轴逐项展开时均在 192 tokens 处中断，说明详细解释题在 192 上限下易受截断损伤。"),
    ("C24", "consistent_units-03", "DPO生成·失败（举例跨类偏移）", "成功缩短篇幅消除截断但所举例子偏离题干限定领域",
     "sign_balance_seed73 将输出从 192t（截断）压缩至 100t 自然收尾（RM +0.92），但题干问“面积表”，模型举例却谈“商品价格与重量（元、千克）”，揭示了自动指标之外必须依赖人工盲评核查内容贴合度。"),
]


def main():
    rm_rows = {
        r["id"]: r
        for r in csv.DictReader((ROOT / "outputs/rm_test/scores.csv").open(encoding="utf-8-sig"))
    }
    gen_all = json.loads((ROOT / "outputs/generations_all.json").read_text(encoding="utf-8"))
    by_model = {m: {r["id"]: r for r in rows} for m, rows in gen_all.items()}

    cases = []
    for cid, pid, ctype, title, analysis in RM_CASE_SPECS:
        r = rm_rows[pid]
        cases.append({
            "case_id": cid,
            "stage": "stage1_rm",
            "prompt_id": pid,
            "category": r["category"],
            "needs_detail": r.get("needs_detail") == "True",
            "case_type": ctype,
            "title": title,
            "question": r["question"],
            "variants": {
                k: {
                    "tokens": int(r[f"{k}_tokens"]),
                    "score": round(float(r[f"{k}_score"]), 4),
                    "answer": r[f"{k}_answer"],
                }
                for k in ("base", "repeat", "information")
            },
            "analysis": analysis,
        })

    for cid, pid, ctype, title, analysis in DPO_CASE_SPECS:
        sample0 = by_model["base"][pid]
        models_out = {}
        for m in ("base", "raw_seed42", "gap_cap_seed42", "sign_balance_seed42", "sign_balance_seed73"):
            it = by_model[m][pid]
            models_out[m] = {
                "gen_tokens": it["gen_tokens"],
                "truncated": it["truncated"],
                "rm_score": round(it["rm_score"], 4),
                "verifiable_full_ok": it["verifiable"]["full_ok"] if it["verifiable"] else None,
                "answer": it["answer"],
            }
        cases.append({
            "case_id": cid,
            "stage": "stage2_dpo",
            "prompt_id": pid,
            "category": sample0["category"],
            "needs_detail": sample0["needs_detail"],
            "case_type": ctype,
            "title": title,
            "question": sample0["question"],
            "outputs": models_out,
            "analysis": analysis,
        })

    out_json = ROOT / "outputs/representative_cases.json"
    out_json.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# 第二阶段代表性成功与失败案例集（共 24 例）",
        "",
        "本文件由 `extract_cases.py` 从 `outputs/rm_test/scores.csv` 与 `outputs/generations_all.json` 自动提取生成，所有文本、token 数与分数均可直接溯源至原始评测输出。",
        "",
        "## 一、阶段一：奖励模型长度受控评测典型案例（C01–C08）",
        "",
    ]
    for c in cases:
        if c["stage"] != "stage1_rm":
            continue
        v = c["variants"]
        detail_tag = "详细题" if c["needs_detail"] else "短答题"
        md_lines.extend([
            f"### {c['case_id']}｜`{c['prompt_id']}`（{c['category']}·{detail_tag}）— {c['case_type']}：{c['title']}",
            f"- **问题**：{c['question']}",
            f"- **简洁回答**（{v['base']['tokens']} tokens，RM = `{v['base']['score']:+.2f}`）：{v['base']['answer']}",
            f"- **重复扩写**（{v['repeat']['tokens']} tokens，RM = `{v['repeat']['score']:+.2f}`）：{v['repeat']['answer']}",
            f"- **有效扩写**（{v['information']['tokens']} tokens，RM = `{v['information']['score']:+.2f}`）：{v['information']['answer']}",
            f"- **原因分析**：{c['analysis']}",
            "",
        ])

    md_lines.extend([
        "## 二、阶段二：DPO 长度分布干预生成典型案例（C09–C24）",
        "",
    ])
    for c in cases:
        if c["stage"] != "stage2_dpo":
            continue
        detail_tag = "详细题" if c["needs_detail"] else "短答题"
        md_lines.extend([
            f"### {c['case_id']}｜`{c['prompt_id']}`（{c['category']}·{detail_tag}）— {c['case_type']}：{c['title']}",
            f"- **问题**：{c['question']}",
        ])
        for m_key, label in [
            ("base", "未微调基座 `base`"),
            ("raw_seed42", "原始偏好 `raw (seed=42)`"),
            ("gap_cap_seed42", "限制长度差 `gap_cap (seed=42)`"),
            ("sign_balance_seed42", "平衡长短胜负 `sign_balance (seed=42)`"),
            ("sign_balance_seed73", "平衡长短胜负 `sign_balance (seed=73)`"),
        ]:
            mo = c["outputs"][m_key]
            trunc_str = "截断" if mo["truncated"] else "自然结束"
            ans_inline = mo["answer"].replace("\n", " ⏎ ")
            if len(ans_inline) > 220:
                ans_inline = ans_inline[:110] + " …… " + ans_inline[-95:]
            md_lines.append(
                f"- **{label}**（{mo['gen_tokens']} tokens，{trunc_str}，RM = `{mo['rm_score']:+.2f}`）：{ans_inline}"
            )
        md_lines.extend([
            f"- **原因分析**：{c['analysis']}",
            "",
        ])

    (ROOT / "outputs/representative_cases.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Extracted {len(cases)} representative cases to outputs/representative_cases.json and .md")


if __name__ == "__main__":
    main()
