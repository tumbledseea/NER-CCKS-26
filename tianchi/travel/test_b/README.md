# Travel test_b 主流程

本仓库是代码发布，未附原始数据、SFT 数据、图片、adapter 或预测缓存。先按根 README 配置 MODEL、REL_MODEL 和独立环境。以下缓存重建说明只适用于另行取得历史归档的情况。原文中的“包”指历史比赛归档。新运行结果不等同于历史榜单结果，参见 [复现边界](../../../docs/REPRODUCIBILITY.md)。

`test_b` 是当前源代码发布保留的活动训推流程：

- Task1：27B 多视角联合抽取器 + 32B 关系/描述专家，vLLM 多采样投票融合。
- Task2：Qwen3.6-27B VLM base LoRA + 三个 entity type 专家 LoRA。
- 回测：在原始 `train.jsonl` 上推理并评估 F1；主流程不再使用 dev split。
- 提交：Task1 vote、Task2 type vote、最终 jsonl/csv 合并。
- 缓存重建：需要额外提供历史 v6/v7 Task1 与 Task2 中间文件，Git 仓库不包含这些文件。

训练、推理和提交命令都从本目录启动。

## Train

在仓库根目录执行，默认单卡训练：

```bash
cd /path/to/LlamaFactory

CUDA_VISIBLE_DEVICES=0 DOWNLOAD_MEDIA=0 FORCE=0 \
bash tianchi/travel/test_b/run_train_all_full_lora.sh
```

`DOWNLOAD_MEDIA=0` 适用于已自行准备 `tianchi/travel/data/media_cache` 的情况。如需下载已获授权的输入文件中的媒体 URL，可设为 `DOWNLOAD_MEDIA=1`。

Task1 adapters：

```text
tianchi/travel/test_b/qwen3.6-27b_lora_task1_mve_all_sft
tianchi/travel/test_b/qwen3-32b_lora_task1_relation_desc_all_sft
```

Task2 adapters：

```text
tianchi/travel/test_b/qwen3.6-27b_lora_task2_all_sft
tianchi/travel/test_b/qwen3.6-27b_lora_task2_architectural_spot_all_sft
tianchi/travel/test_b/qwen3.6-27b_lora_task2_artifacts_all_sft
tianchi/travel/test_b/qwen3.6-27b_lora_task2_landscape_all_sft
```

单独训练某一部分：

```bash
CUDA_VISIBLE_DEVICES=0 FORCE=0 \
ADAPTER_TAG=mve_all_sft \
bash tianchi/travel/test_b/run_train_task1_full_lora.sh

CUDA_VISIBLE_DEVICES=0 FORCE=0 \
bash tianchi/travel/test_b/run_train_task1_relation_desc_32b.sh

CUDA_VISIBLE_DEVICES=0 DOWNLOAD_MEDIA=0 FORCE=0 \
bash tianchi/travel/test_b/run_train_task2_base_lora.sh

CUDA_VISIBLE_DEVICES=0 DOWNLOAD_MEDIA=0 FORCE=0 \
bash tianchi/travel/test_b/run_train_task2_full_lora.sh
```

Task2 type LoRA 默认从本目录训练出的 base adapter 继续：

```text
tianchi/travel/test_b/qwen3.6-27b_lora_task2_all_sft
```

若要直接从基座模型训练 type LoRA：

```bash
BASE_TASK2_ADAPTER=none \
bash tianchi/travel/test_b/run_train_task2_full_lora.sh
```

## Train Backtest

训练后在 `train.jsonl` 上回测：

```bash
cd /path/to/LlamaFactory

CUDA_VISIBLE_DEVICES=0 DOWNLOAD_MEDIA=0 FORCE=1 \
N_TASK2_SAMPLES=10 \
bash tianchi/travel/test_b/run_backtest_train.sh
```

输出：

```text
tianchi/travel/test_b/outputs/train/pred_task1_train_v6_train_f1.jsonl
tianchi/travel/test_b/outputs/train/pred_task2_train_v6_train_f1.jsonl
tianchi/travel/test_b/outputs/train/task1_v6_train_f1_eval.txt
tianchi/travel/test_b/outputs/train/task2_v6_train_f1_eval.txt
```

回测和 test_b 推理使用同一套 prompt 构造脚本：

```text
Task1: tianchi/travel/test_b/src/build_task1_v6_test_predict.py
Task2: tianchi/travel/test_b/src/build_task2_type_predict_data.py
```

## Task1 MvE 推理

Task1 使用 vLLM 环境：

```bash
cd /path/to/LlamaFactory

CUDA_VISIBLE_DEVICES=0 FORCE_INFER=1 \
STAGE1_SAMPLES=7 REL_SAMPLES=5 REL_TEMPERATURE=0.3 \
RELATION_VOTE_THRESHOLD=2 RESTRICT_DECODE=1 \
bash tianchi/travel/test_b/run_one_click_task1_mve_beam.sh
```

流程：

```text
Stage 1: 27B 多视角联合抽取，4 views x STAGE1_SAMPLES
Stage 2: 构造候选实体对
Stage 3: 32B 关系/描述专家判断 has_relation 并生成 description
Stage 4: MvE 投票、端点约束、描述约束和短描述补充
```

主要输出：

```text
tianchi/travel/test_b/outputs/test_b/submit_task1_test_b_v6_mve_beam.jsonl
tianchi/travel/test_b/outputs/test_b/submit_task1_test_b_v6_mve_beam.csv
```

常用参数：

```text
MODEL=/path/to/Qwen3.6-27B
REL_MODEL=/path/to/Qwen3-32B
TASK1_MVE_VIEWS="standard triples subject_groups object_groups"
STAGE1_SAMPLES=7
STAGE1_TEMPERATURE=0.35
REL_SAMPLES=5
REL_TEMPERATURE=0.3
RELATION_VOTE_THRESHOLD=2
RESTRICT_DECODE=1
MAX_PAIRS_PER_DOC=100
```

## Task2 推理

Task2 使用训练环境和本地 LLaMA-Factory HF predict：

```bash
cd /path/to/LlamaFactory

CUDA_VISIBLE_DEVICES=0 DOWNLOAD_MEDIA=0 FORCE=1 \
bash tianchi/travel/test_b/run_infer_task2_full_lora.sh
```

主要输出：

```text
tianchi/travel/test_b/outputs/test_b/submit_task2_test_b_v6_all_sft.jsonl
tianchi/travel/test_b/outputs/test_b/submit_task2_test_b_v6_all_sft.csv
```

常用参数：

```text
N_TASK2_SAMPLES=10
TASK2_TEMPERATURE=0.35
TASK2_TOP_P=0.85
TASK2_NUM_BEAMS=1
VOTE_CONFIG=tianchi/travel/test_b/configs/task2_type_vote_default.json
```

## Submit

运行完整 test_b 推理并合并：

```bash
cd /path/to/LlamaFactory

CUDA_VISIBLE_DEVICES=0 DOWNLOAD_MEDIA=0 FORCE=1 \
N_TASK1_SAMPLES=7 N_TASK2_SAMPLES=10 \
bash tianchi/travel/test_b/run_submit_test_b.sh
```

只运行其中一个任务：

```bash
RUN_TASK2=0 FORCE=1 \
bash tianchi/travel/test_b/run_submit_test_b.sh

RUN_TASK1=0 FORCE=1 DOWNLOAD_MEDIA=0 \
bash tianchi/travel/test_b/run_submit_test_b.sh
```

最终输出：

```text
tianchi/travel/test_b/outputs/test_b/submit_full_test_b_v7_grid_opt.jsonl
tianchi/travel/test_b/outputs/test_b/submit_full_test_b_v7_grid_opt.csv
```

同步为比赛要求文件名：

```bash
cp tianchi/travel/test_b/outputs/test_b/submit_full_test_b_v7_grid_opt.jsonl \
   tianchi/travel/submit.jsonl
```

## Cached Rebuild

仅供已持有原比赛历史缓存的用户使用：不重新跑模型，从额外提供的缓存文件重建最终 `submit.jsonl`。纯代码克隆无法直接运行此步骤：

```bash
cd /path/to/LlamaFactory

bash tianchi/travel/test_b/run_rebuild_submit_from_cache.sh
```

这个脚本会从以下文件闭环重建最终结果：

```text
Task1 source:
  outputs/test_b/task1_mve_stage1/v6_mve_beam/*_sample_*.jsonl
  outputs/test_b/task1_relation_desc/v6_mve_beam/relation_desc_predictions_sample_*.jsonl
  outputs/test_b/submit_task1_test_b_v6_mve_beam.jsonl

Task1 final:
  outputs/test_b/variants/submit_task1_test_b_v7.jsonl

Task2 source/provenance:
  outputs/test_b/task2_type_samples/v6_task2_type_lora_grid_opt/*_sample_*.jsonl
  outputs/test_b/task2_merged_samples/v6_task2_type_lora_grid_opt/task2_test_b_type_lora_sample_*.jsonl
  outputs/dev_grid/v6_task2_type_lora/

Task2 final:
  outputs/test_b/submit_task2_test_b_grid_opt.jsonl

Full final:
  outputs/test_b/submit_full_test_b_v7_grid_opt.jsonl
```

注意：`submit_task2_test_b_grid_opt.jsonl` 是最终 Task2 单任务结果，必须随包保留。旧 per-type 采样文件在原比赛归档中作为生成来源和审计中间文件；由于后处理代码之后有过调整，直接用当前投票代码重跑这些旧采样不能逐字复现这个 Task2 单任务文件。

## Layout

```text
tianchi/travel/test_b/
  configs/
  data/
  src/
  run_train_task1_full_lora.sh
  run_train_task1_relation_desc_32b.sh
  run_train_task2_base_lora.sh
  run_train_task2_full_lora.sh
  run_train_all_full_lora.sh
  run_train_eval_train_f1.sh
  run_backtest_train.sh
  run_infer_task2_full_lora.sh
  run_submit_test_b.sh
  run_rebuild_submit_from_cache.sh
  run_task1_mve_beam.sh
  run_one_click_task1_mve_beam.sh
```
