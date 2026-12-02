# NER-CCKS-26

[English README](README.md) · [复现边界](docs/REPRODUCIBILITY.md) · [论文框架](paper/README.md)

重点阅读：[核心算法](docs/CORE_ALGORITHM.md)和[已有指标](docs/METRICS.md)。

CCKS 2026 文旅知识图谱构建系统，包含生成式实体与关系抽取，以及多模态属性抽取。作者报告本系统获比赛三等奖；官方获奖出处待补。

## 方法

- Task1：四种序列化视角的实体与关系联合生成，包括标准 JSON、三元组数组、按主语分组、按宾语分组。
- 关系专家：Qwen3-32B LoRA 对候选实体对判断关系并生成描述。
- 融合：四视角各 7 次采样、关系专家 5 次采样，投票并施加实体端点约束；历史最终版本还补充短关系描述。
- Task2：先训练多模态 base LoRA，再训练建筑景点、文物、自然景观三个类型专家，每类 10 次采样并投票。

27B 基座在本地配置中标注为 Qwen3.6-27B，正式复现仍需补录实际模型来源、revision 和 adapter。训练运行时基于 LLaMA-Factory，Task1 使用独立 vLLM 推理。

当前运行时保留 SFT 训练和 HF 生成预测，CLI 支持 `train`、`env`、`version`、`help`。无关的官方默认数据、示例、API/WebUI、v1 和非 SFT 训练后端已清理；文档、素材、自定义配置和项目数据保留，详见[清理记录](docs/UPSTREAM_CLEANUP.md)。

## 结果与限制

原项目 README 记录 B 榜综合分 **0.4946**、A 榜历史综合分 **0.4861**，官方成绩来源待补。综合分包含实体、关系和多模态属性，**不能作为 NER F1 引用**。

本地训练数据共 200 条，B 榜提交共 402 条。提交包结构检查通过，已保存的 Task1/Task2 结果重新合并后与最终提交一致。训练集回测不能作为独立验证结果；当前 Task2 后处理不能逐字重建历史最终文件。

此仓库发布代码、配置和论文框架。原始竞赛数据、派生训练数据、图片、模型权重和历史预测缓存保留在本地。发布检查不包含重新训练或完整 GPU 推理。

## 使用顺序

1. 按[英文 README](README.md#setup)建立独立训练环境和 vLLM 环境，完整训练需 Linux CUDA。
2. 通过主办方获取 `train.jsonl`、`test_b.jsonl`、Task2 词表和媒体，按[数据说明](tianchi/travel/data/README.md)放置。
3. 复制 `.env.example` 为 `.env` 并修改模型路径；环境激活路径可留空，脚本沿用当前环境。
4. 执行 `source .env` 后，按英文 README 的命令依次训练、推理和合并。历史缓存重建需要额外文件，不能直接用于纯代码克隆。
5. 运行 `python3 scripts/check_release.py` 和 `python3 -m unittest discover -s tests -p test_release.py` 做无需 GPU 的检查。

## 论文

`paper/main.tex` 使用 ACL 官方 `preprint` 样式，正文按引言、相关工作、任务与数据、方法、实验、分析、局限和结论组织，附录预留 prompt 与超参数位置。

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

补齐作者单位、官方成绩出处、独立验证和消融实验后再准备 arXiv 投稿。模板依赖见 [paper/README.md](paper/README.md)。

代码采用 Apache-2.0，保留 LLaMA-Factory 上游版权；ACL 样式沿用原始条款。数据和基座模型许可单独适用，详见 [NOTICE](NOTICE)。
