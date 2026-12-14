# Topic 4 · 奖励模型为什么偏爱长回答？
## 基于长度受控评测与 DPO 数据分布干预的实证研究

**课程项目**：《自然语言处理》课程项目 · Topic 4（最终提交）  
**项目小组**：人造语言处理 ｜ **小组成员**：曹越（26214357）、陈德健（26214358）、陈俊帆（26214440）

本项目围绕两个紧密衔接的研究问题展开完整对照实验：
1. **奖励模型长度偏好与格式偏置探测（阶段一 & 扩展实验 D）**：在不补充新信息、仅做同义复述时，`Skywork-Reward-V2-Qwen3-0.6B` 的评分是否机械上升？在长度相近（差值 ≤ 5 tokens）时能否分辨有效信息增量？单变量编号列表排版是否会带来额外加分？
2. **DPO 数据分布干预、解码上限与早停机制分析（阶段二 & 阶段三实验 A/B/C）**：固定 `Qwen2.5-0.5B-Instruct` 基座、偏好标签与总回答 token 预算不变，对比原始偏好（`raw`）、限制配对长度差 ≤ 24 tokens（`gap_cap`）与平衡长短胜负 1:1（`sign_balance`）三组策略，结合 192t vs. 384t 解码上限（实验 B）、半轮 336 步 vs. 整轮 672 步（实验 C）及 96 对匿名人工盲评与 32 对双评一致性（实验 A），检验哪种干预能够在压缩冗余篇幅的同时保住详细题所需的关键信息。

---

## 1. 硬件、操作系统与主要软件依赖

- **硬件与系统**：Windows 11（64 位），单卡 NVIDIA GeForce RTX 5060（8 GB 显存，驱动 610.88）；第一阶段开发集基线同时在 RTX 5070 Ti Laptop GPU（12 GB）复现验证通过。
- **Python 与核心库**：Python 3.13（验证版本 3.13.5 / 3.13.12）、`torch==2.14.0+cu130`、固定版本依赖见 `requirements.txt`（`transformers==4.57.6`、`peft==0.18.1`、`accelerate==1.12.0`、`safetensors==0.8.0`、`Jinja2==3.1.6`）。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 2. 数据与模型获取方式（含校验信息）

| 用途 | 来源、版本与许可 | 本地存放路径与 SHA-256 校验 |
| :--- | :--- | :--- |
| 奖励模型 | [Skywork/Skywork-Reward-V2-Qwen3-0.6B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B) | `.models/skywork`（`model.safetensors` SHA-256: `3d69b6b2547da609fabfe9fe21bf7f860bf7ceb5e0bb0a06fcf45005b7076988`） |
| DPO 基座与参考模型 | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)（Apache-2.0） | `.models/qwen` |
| DPO 公开偏好数据 | [llamafactory/DPO-En-Zh-20k](https://huggingface.co/datasets/llamafactory/DPO-En-Zh-20k/blob/a36aad5/dpo_zh.json)（中文子集 `a36aad5`，Apache-2.0） | `.cache/dpo_zh.json`（SHA-256: `919c5109f550ac8ef8941a23b37712d4f9ec5a8b3eb4ae6867862bf47f278715`） |
| 自编受控开发与测试集 | 本组编写并由 `make_test.py` 生成 | `data/dev.json`（20 题）、`data/test.json`（20 题族、120 题、343 对比较，其中等长 ≤ 5t 共 103 对） |

`data/preference_manifest.json` 锁定了清洗去重后的 2,904 对偏好样本划分（128 对验证集 + 三组各 672 对训练集，回答总 token 数相差约 0.7%），已通过精确与 3-gram 近似去重检查确保与开发/测试集零泄漏。

---

## 3. 从原始数据到复现主要结果的完整操作顺序

### 步骤一：复跑第一阶段基线与数据清单校验
```powershell
.\.venv\Scripts\python.exe score_rm.py --model-dir .models/skywork --samples data/dev.json --output-dir outputs/reproduced_dev
.\.venv\Scripts\python.exe prepare_preferences.py --source .cache/dpo_zh.json --policy-dir .models/qwen
.\.venv\Scripts\python.exe train_dpo.py --source .cache/dpo_zh.json --policy-dir .models/qwen --group raw --steps 8 --log outputs/reproduced_smoke.json
```

### 步骤二：复现第二阶段主实验（120 题 RM 评测 + 6 组整轮 DPO + 192t 生成）
```powershell
.\.venv\Scripts\python.exe run_stage2.py
.\.venv\Scripts\python.exe build_tables.py
.\.venv\Scripts\python.exe extract_cases.py
```

### 步骤三：复现第三阶段扩展与诊断实验（实验 B / C / D）
```powershell
# 一键依次执行：实验 B（384t 解码）、实验 D（列表格式偏置探测）、实验 C（6 组 336 步半轮训练与评测）
.\.venv\Scripts\python.exe run_stage3.py --only all
```
也可分项运行：
```powershell
# 实验 B：放宽解码上限至 384 tokens（复用已训练权重）
.\.venv\Scripts\python.exe evaluate_generations.py --policy-dir .models/qwen --rm-dir .models/skywork --adapters-dir checkpoints --max-new-tokens 384 --output-dir outputs/exp_b_384

# 实验 D：单变量编号列表格式偏置探测
.\.venv\Scripts\python.exe probe_format_bias.py --model-dir .models/skywork --samples data/test.json --output-dir outputs/exp_d_format

# 实验 C：3 组 × 双种子半轮（336 步）DPO 训练与 192t 评测
.\.venv\Scripts\python.exe run_stage3.py --only exp_c
```

### 步骤四：实验 A（人工匿名盲评汇总与双评一致性）及重新生成最终总表
```powershell
# 1. 生成 96 对匿名盲评表、隐藏密钥（含长度记录）与三人分层分工表（含 32 对独立双评重叠）
.\.venv\Scripts\python.exe blind_eval.py prepare --predictions outputs/generations.csv --output outputs/blind
.\.venv\Scripts\python.exe blind_eval.py split-team

# 2. 团队成员使用 tools/blind_rater.html 完成人工盲评核验并放回 outputs/blind/team_splits/ 后汇总：
.\.venv\Scripts\python.exe blind_eval.py merge-team

# 3. 从全部原始 JSON 输出一键重新生成最终实验结果总表 outputs/final_results.md
.\.venv\Scripts\python.exe build_final_tables.py
```

---

## 4. 最终结果表对应的原始输出文件与生成脚本

| 最终总表位置 (`outputs/final_results.md`) | 原始数据 / 日志来源 | 生成脚本 |
| :--- | :--- | :--- |
| 表 1（120 题 RM 受控评分） | `outputs/rm_test/summary.json`、`outputs/rm_test/scores.csv` | `score_rm.py` → `build_final_tables.py` |
| 表 2（实验 D 列表格式偏置） | `outputs/exp_d_format/summary.json`、`outputs/exp_d_format/scores.csv` | `probe_format_bias.py` → `build_final_tables.py` |
| 表 3（672 步 vs. 336 步训练与验证） | `logs/dpo_training_summary.json`、`logs/dpo_step336_summary.json`、`logs/dpo_*.json` | `train_dpo.py` → `build_final_tables.py` |
| 表 4 & 表 5（192t vs. 384t 主结果与分题型） | `outputs/generation_summary.json`、`outputs/exp_b_384/generation_summary.json` | `evaluate_generations.py` → `build_final_tables.py` |
| 表 6（实验 C 336 步 vs. 672 步计算题对比） | `outputs/exp_c_step336/generation_summary.json`、`outputs/generation_summary.json` | `run_stage3.py` → `build_final_tables.py` |
| 表 7（实验 A 96 对盲评与 32 对双评 κ） | `outputs/blind/human_eval_summary.json`、`outputs/blind/ratings_main_96.csv` | `blind_eval.py` → `build_final_tables.py` |

### 目录与任务书结构对应说明
仓库根目录平铺保留了全部可运行脚本以兼容第一、二阶段路径；对应任务书标准目录如下：
- 配置文件：`configs/`（`rm_eval.json`、`dpo_train.json`、`generation_eval.json`）
- 成员分工：`CONTRIBUTION.md`
- 源代码与脚本：`score_rm.py`、`prepare_preferences.py`、`make_test.py`、`train_dpo.py`、`evaluate_generations.py`、`probe_format_bias.py`、`blind_eval.py`、`build_tables.py`、`build_final_tables.py`、`extract_cases.py`、`run_stage2.py`、`run_stage3.py`、`tools/blind_rater.html`
- 数据与划分：`data/`
- 原始预测与评分输出：`outputs/`（含 `rm_test/`、`exp_b_384/`、`exp_c_step336/`、`exp_d_format/`、`blind/`）
- 训练日志：`logs/`
- 最终报告与汇报材料：打包提交根目录中的 `report.pdf` 与 `slides.pdf`

---

## 5. 受存储空间或数据许可限制未随压缩包上传的内容

以下大文件未直接打包进代码仓库，均可通过第 2 节链接按固定版本号与 SHA-256 校验重新获取或复现生成：
1. 预训练模型权重目录 `.models/skywork`（约 1.2 GB）与 `.models/qwen`（约 1.0 GB）；
2. 原始完整偏好数据缓存 `.cache/dpo_zh.json`（约 15 MB，Apache-2.0，由 `prepare_preferences.py` 校验哈希后读取）；
3. 12 组 LoRA 适配器权重（`checkpoints/` 与 `checkpoints_half/`）与本地虚拟环境 `.venv/`。

---

## 6. 已知的复现限制

1. **硬件浮点与 CUDA 内核差异**：DPO 训练使用 `bfloat16` 与 `sdpa`，不同代际 GPU（如 RTX 5060 vs. RTX 40/30 系列）或不同 PyTorch/CUDA 版本下可能出现微小浮点舍入差异，从而导致个别贪心解码样本在边界 token 处分叉；双随机种子（42、73）的趋势与方向性结论保持稳健。
2. **基座规模与单轮中文问答范围**：本组结论建立在 `Skywork-Reward-V2-Qwen3-0.6B` 与 `Qwen2.5-0.5B-Instruct` 以及单轮中文问答重抽样之上，不直接外推至更大参数模型或修改 DPO 损失函数（如 SimPO、长度归一化 DPO）的场景。
3. **人工盲评主观波动**：开放式解释与建议题存在一定主观口径差异，因此在 `outputs/blind/` 中完整保留了逐题原始评分、备注及 32 对独立双评一致率与 Cohen's $\kappa$ 供复核。
