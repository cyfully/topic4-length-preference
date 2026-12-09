# Topic4 · 中文问答奖励模型的长度偏好

本项目检验奖励模型是否会为重复扩写增分，以及在两种扩写长度接近时，是否偏好提供有效新信息的回答。每道题配有原答、同义重复扩写和信息增量扩写。项目还设计了三组长度受控的 DPO 对照，用于评估训练数据的长度分布对生成质量的影响。

## 数据与模型

| 用途 | 来源 |
| --- | --- |
| 奖励模型 | [Skywork-Reward-V2-Qwen3-0.6B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B)，下载到 `.models/skywork` |
| DPO 基座与参考模型 | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)，下载到 `.models/qwen` |
| DPO 偏好数据 | [LlamaFactory DPO-En-Zh-20k 的中文子集](https://huggingface.co/datasets/llamafactory/DPO-En-Zh-20k/blob/a36aad5/dpo_zh.json)，下载到 `.cache/dpo_zh.json` |
| 奖励评估样本 | `data/dev.json` 含 20 道合成开发题，`data/test.json` 含 20 个题族、120 道合成保留题 |

`data/preference_manifest.json` 记录原始偏好文件的校验值、划分及从 0 开始的行号。三个训练组各用 672 对样本，共用独立的 128 对验证样本。测试集的两种扩写相差至多 5 个 tokens 的情况共有 103 对。

## 复跑基线

安装与显卡匹配的 CUDA 版 PyTorch，在仓库根目录安装其余依赖并运行下列命令。

```sh
python -m pip install -r requirements.txt
python score_rm.py --model-dir .models/skywork --output-dir outputs/reproduced
python prepare_preferences.py --source .cache/dpo_zh.json --policy-dir .models/qwen
python train_dpo.py --source .cache/dpo_zh.json --policy-dir .models/qwen --group raw --steps 8 --log outputs/reproduced_dpo.json
```

`outputs/scores.csv` 和 `outputs/summary.json` 保存开发集的奖励分数。重复扩写较原答在 17/20 道题上得分更高，平均增加 1.06 分。长度相近的 16 对扩写中，信息增量版在 15 对上得分更高，平均高 0.98 分。`outputs/dpo_smoke.json` 保存 `raw` 组的 8 步训练试跑记录。

## 正式实验设置

- 奖励评价比较扩写与原答的分差，以及两种长度相近的扩写的分差。报告严格胜、平、负的数量与平均配对分差，置信区间按题族重采样。用 `score_rm.py --samples data/test.json --model-dir .models/skywork --output-dir outputs/rm_test` 评估保留集。
- DPO 对照使用 `raw`、`gap_cap` 和 `sign_balance` 三组，分别按原始分布抽样、限制偏好答案与非偏好答案的长度差至多 24 个 tokens、平衡两种长度差方向。各组分别用种子 42 和 73，设置 `--steps 0` 训练一轮。可用 `--save-adapter` 保存适配器。目标函数采用 [DPO](https://arxiv.org/abs/2305.18290)，以关闭 LoRA 适配器的同一基座作为冻结参考。
- 生成评估使用相同的提示和解码设置，记录输出 tokens 与截断比例。将种子 42 的三组结果整理为含 `id,raw,gap_cap,sign_balance` 的 CSV 后，`blind_eval.py prepare` 分层抽取 48 道题生成 96 份匿名配对。人工按实质错误、要点覆盖、有效补充、冗余评分，`blind_eval.py score` 汇总胜率与覆盖指标。

```sh
python blind_eval.py prepare --predictions outputs/generations.csv --output outputs/blind
# Complete rating_sheet.csv before aggregating.
python blind_eval.py score --ratings outputs/blind/rating_sheet.csv --key outputs/blind/key.csv
```
