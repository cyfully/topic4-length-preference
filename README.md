# Topic4 · 中文问答奖励模型的长度偏好与 DPO 数据分布干预

本项目围绕两个紧密衔接的问题展开实证研究：
1. **奖励模型评测（阶段一）**：在不补充新信息、仅做同义复述时，`Skywork-Reward-V2-Qwen3-0.6B` 的评分是否机械上升？当同义复述与有效信息扩写长度相近（相差至多 5 tokens）时，模型能否分辨有效信息增量？这种效应在不同题型间是否存在边界？
2. **DPO 偏好分布干预（阶段二）**：固定 `Qwen2.5-0.5B-Instruct` 基座、偏好标签与总回答 token 预算不变，对比原始偏好分布（`raw`）、限制配对长度差至多 24 tokens（`gap_cap`）与平衡长短胜负比例 1:1（`sign_balance`）三种数据抽样策略，检验哪种干预能够在压缩冗余篇幅的同时保留详细题所需的算式与关键要素。

## 运行环境

- **硬件与系统**：Windows 11，单卡 NVIDIA GeForce RTX 5060（8 GB 显存，驱动 610.88）；第一阶段开发集基线亦在 RTX 5070 Ti Laptop GPU（12 GB）验证通过。
- **软件依赖**：Python 3.13（已验证 3.13.5 / 3.13.12）、`torch==2.14.0+cu130` 及 `requirements.txt` 中的固定版本依赖（`transformers==4.57.6`、`peft==0.18.1`、`accelerate==1.12.0`、`safetensors==0.8.0`、`Jinja2==3.1.6`）。

## 数据与模型获取

| 用途 | 来源与版本 | 本地存放路径与校验 |
| --- | --- | --- |
| 奖励模型 | [Skywork/Skywork-Reward-V2-Qwen3-0.6B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B) | `.models/skywork`（`model.safetensors` SHA-256: `3d69b6b2547da609fabfe9fe21bf7f860bf7ceb5e0bb0a06fcf45005b7076988`） |
| DPO 基座与参考模型 | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | `.models/qwen`（Apache-2.0） |
| DPO 公开偏好数据 | [llamafactory/DPO-En-Zh-20k](https://huggingface.co/datasets/llamafactory/DPO-En-Zh-20k/blob/a36aad5/dpo_zh.json)（中文子集 `a36aad5`，Apache-2.0） | `.cache/dpo_zh.json`（SHA-256: `919c5109f550ac8ef8941a23b37712d4f9ec5a8b3eb4ae6867862bf47f278715`） |
| 受控开发集与正式测试集 | 自编题库（`make_test.py` 构造正式测试集） | `data/dev.json`（20 题）、`data/test.json`（20 个题族、120 题、343 对受控比较，其中等长 $\le 5$ tokens 共 103 对） |

`data/preference_manifest.json` 冻结了清洗去重后的 2,904 对合格偏好样本划分：128 对独立验证集，以及 `raw`、`gap_cap`、`sign_balance` 三组各 672 对训练集（各组回答总 token 数差异约 0.7%，且与开发集、测试集经精确与 3-gram 近似去重检查无交叉重叠）。

## 复现操作顺序

### 1. 安装环境

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 复跑第一阶段开发集基线与 8 步试跑

```powershell
.\.venv\Scripts\python.exe score_rm.py --model-dir .models/skywork --output-dir outputs/reproduced
.\.venv\Scripts\python.exe prepare_preferences.py --source .cache/dpo_zh.json --policy-dir .models/qwen
.\.venv\Scripts\python.exe train_dpo.py --source .cache/dpo_zh.json --policy-dir .models/qwen --group raw --steps 8 --log outputs/reproduced_dpo.json
```

### 3. 一键或分步复现第二阶段全部正式实验

可直接运行端到端脚本（具备断点跳过功能，加 `--force` 强制全量重跑）：

```powershell
.\.venv\Scripts\python.exe run_stage2.py
```

或按以下顺序分步执行：

```powershell
# (1) 120 道正式受控测试集奖励模型评测
.\.venv\Scripts\python.exe score_rm.py --samples data/test.json --model-dir .models/skywork --output-dir outputs/rm_test

# (2) 三组偏好策略 × 双随机种子 (42, 73) 完整 1 轮 (672 步) LoRA DPO 训练及 128 对验证集监控
foreach ($s in 42, 73) {
  foreach ($g in "raw", "gap_cap", "sign_balance") {
    .\.venv\Scripts\python.exe train_dpo.py --source .cache/dpo_zh.json --policy-dir .models/qwen --group $g --steps 0 --seed $s --eval-every 168 --log "logs/dpo_${g}_seed${s}.json" --save-adapter "checkpoints/${g}_seed${s}"
  }
}

# (3) 基座与 6 个 DPO 模型在 120 道测试题上的贪心解码（上限 192 新 tokens）及自动指标/RM 评分
.\.venv\Scripts\python.exe evaluate_generations.py --policy-dir .models/qwen --rm-dir .models/skywork --adapters-dir checkpoints --samples data/test.json --seeds 42 73 --max-new-tokens 192 --output-dir outputs

# (4) 从原始输出重新生成全部主结果表与 24 个代表性成败案例
.\.venv\Scripts\python.exe build_tables.py
.\.venv\Scripts\python.exe extract_cases.py

# (5) 生成 48 题 96 对匿名人工盲评待填表（人工填表后执行 score 子命令汇总）
.\.venv\Scripts\python.exe blind_eval.py prepare --predictions outputs/generations.csv --output outputs/blind
# .\.venv\Scripts\python.exe blind_eval.py score --ratings outputs/blind/rating_sheet.csv --key outputs/blind/key.csv
```

## 输出文件与报告结果对应关系

- `outputs/rm_test/scores.csv`、`outputs/rm_test/summary.json`：120 道正式题 360 个受控回答的逐题奖励评分与分题型/详细度统计（对应报告表 1）。
- `logs/dpo_<group>_seed<seed>.json`、`logs/dpo_training_summary.json`：6 次完整 DPO 训练配置、每步损失/梯度范数及每 168 步验证集准确率与边际曲线（对应报告表 2）。
- `outputs/generations_all.json`、`outputs/generations_seed42_detail.csv`、`outputs/generations_seed73_detail.csv`、`outputs/generation_summary.json`：未微调基座与 6 个 DPO 权重的完整生成文本及长度、截断率、RM 分数、4-gram 重复率与严格要点核验统计（对应报告表 3、表 4）。
- `outputs/main_results.md`：由 `build_tables.py` 直接从上述 JSON 重新生成的汇总结果表。
- `outputs/representative_cases.md`、`outputs/representative_cases.json`：由 `extract_cases.py` 提取的 24 个可溯源代表性成功与失败案例。
- `outputs/blind/rating_sheet.csv`、`outputs/blind/key.csv`：基于种子 42 生成结果导出的 96 对匿名盲评表与分组密钥，供第 17–18 周人工盲评使用。
- `docs/stage2_report.md`、`docs/stage2_report.tex`：第二次中间提交实验报告源码（编译产物位于上级目录 `../nlp第二次提交.pdf`）。
