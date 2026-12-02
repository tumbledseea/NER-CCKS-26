# 核心算法

系统将文本实体与关系抽取，以及图片属性抽取，转换为结构化 JSON 生成问题。主要设计是通过多种输出组织方式获得候选，再用独立关系专家和投票约束融合结果。

## 文本抽取

1. **多任务 LoRA 训练**：同一训练文档构造成实体抽取、候选判断、实体修复和联合抽取样本。联合抽取使用四种序列化：标准实体与关系 JSON、三元组数组、按主语分组、按宾语分组。
2. **多视角生成**：历史配置为四种视角各采样 7 次。统一解析输出，对规范化实体累计支持票数。启动脚本的自动阈值为 `max(2, floor(0.34 * 视角数 * 采样数 + 0.5))`；28 次生成时为 10 票。
3. **候选实体对**：从粗关系的正反向端点以及同句实体共现中构建有向候选，附文本证据，默认每篇最多 100 对。
4. **关系专家**：Qwen3-32B LoRA 对每对候选输出 `has_relation` 和自由文本 `description`，历史配置采样 5 次。
5. **融合**：对每对实体统计有效关系描述，选择最高票；并列时先选短描述，再按字典序。历史配置要求至少 2 票，同时限制关系两端属于保留实体集合，过滤不合格描述和重复三元组。
6. **历史 v7 增强**：从联合生成缓存补入不超过 8 字的关系描述，继续施加实体端点约束。此步骤与新推理主链路分开。

对应代码：`tianchi/travel/test_b/src/task1_mve_common.py`、`task1_mve_merge_stage1.py`、`build_task1_relation_candidates.py`、`task1_mve_final_vote.py` 和 `build_v7_task1.py`。

## 多模态属性抽取

先训练共享 VLM base LoRA，再基于它分别训练建筑景点、文物、自然景观类型 LoRA。每类采样 10 次，经词表映射、合法属性组合约束和类型内投票输出属性。词表与训练集共现统计用于规范化和后处理；训练 prompt 本身不列举完整词表。

对应代码：`tianchi/travel/test_b/src/build_task2_full_sft_data.py`、`build_task2_type_sft_data.py`、`task2_vote_tuned_submission.py` 及共享 `task2_postprocess.py`。

## 论文图示

`paper/figures/background.tex` 是第一页右上角的背景图；`paper/figures/framework.tex` 是第三页顶部的算法框架图。两者使用 TikZ，可直接修改文字、框和箭头，也可保留相同图幅替换为 PDF 图片。

现有成绩和训练集回测指标见 [METRICS.md](METRICS.md)。算法组件的贡献仍需消融实验，不能由综合榜单分数单独推断。
