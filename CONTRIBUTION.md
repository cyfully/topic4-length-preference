# 小组成员分工与贡献说明（CONTRIBUTION）

- **项目名称**：奖励模型为什么偏爱长回答？——基于长度受控评测与 DPO 数据干预的实证研究（Topic 4）
- **小组名称**：人造语言处理
- **成员名单**：曹越（26214357）、陈德健（26214358）、陈俊帆（26214440）

> 本项目核心实验设计、训练与评测均由三位成员共同讨论并推进，同时按模块各有侧重，与第一次提交（第 13 周）和第二次提交（第 16 周）的计划保持一致。

| 成员 | 学号 | 主要承担模块 | 具体产出与对应文件 |
| :--- | :--- | :--- | :--- |
| **陈俊帆** | 26214440 | 数据处理、防泄漏检查、DPO 模型训练与人工盲评 | `prepare_preferences.py`、`make_test.py`、`data/dev.json`、`data/test.json`、`data/preference_manifest.json`；参与 `raw` / `gap_cap` / `sign_balance` 训练日志核验；独立完成 43 对匿名人工盲评（`rater_3_chenjunfan.csv`，含重叠一致性样本）。 |
| **陈德健** | 26214358 | DPO 模型训练、超参锁定、早停对比与失败分析 | `train_dpo.py`、6 组整轮（672 步）与半轮（336 步）DPO 训练及验证集监控（`logs/dpo_*.json`、`configs/dpo_train.json`）；参与失败案例归因与半轮早停实验分析；独立完成 43 对匿名人工盲评（`rater_2_chendejian.csv`，含重叠一致性样本）。 |
| **曹越** | 26214357 | 奖励模型评测、生成评测、盲评汇总、报告与汇报 | `score_rm.py`、`probe_format_bias.py`、`evaluate_generations.py`、`blind_eval.py`、`build_tables.py`、`extract_cases.py`、`tools/blind_rater.html`；负责 192/384 tokens 生成评测、格式偏置探测、人工盲评一致性与胜率汇总、最终报告撰写、8 分钟汇报 PPT 制作及 `README.md` 复现资料整理；独立完成 42 对匿名人工盲评（`rater_1_caoyue.csv`，含重叠一致性样本）。 |

## 人工盲评独立性说明
- 96 对正式盲评样本由三位成员按题型、详细度与对比方法分层均分主评（每人 32 对），并额外交叉独立复评 32 对重叠样本（每人 10–11 对），全程隐藏模型来源与字数统计。
- 最终人工胜率与双评一致率（Cohen's $\kappa$）由 `blind_eval.py merge-team` 直接从三位成员的原始打分表计算生成，未经事后改写。
