from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches

import make_arch_ppt as design


ROOT = Path(__file__).resolve().parents[1]
TRAVEL = ROOT / "tianchi/travel"
SOURCE = ROOT / "docs/CCKS2026_训推架构_3页.pptx"
OUTPUT = ROOT / "docs/CCKS2026_训推架构_讲解扩展版.pptx"
NAVY, BLUE, TEAL, ORANGE = design.NAVY, design.BLUE, design.TEAL, design.ORANGE
GREY, MUTED, WHITE, BG = design.GREY, design.MUTED, design.WHITE, design.BG
BLUE_L, TEAL_L, ORANGE_L = design.BLUE_L, design.TEAL_L, design.ORANGE_L
box, text, shape, arrow = design.box, design.text, design.shape, design.arrow


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def label(slide, x, y, width, value, size=14, color=NAVY, bold=True, height=0.38):
    return text(slide, x, y, width, height, [(value, size, color, bold)])


def panel(slide, x, y, width, height, title, lines, color=BLUE, fill=BLUE_L, size=13):
    shape(slide, x, y, width, height, fill, None)
    label(slide, x + 0.18, y + 0.14, width - 0.36, title, 15, color)
    text(slide, x + 0.18, y + 0.64, width - 0.36, height - 0.77,
         [(line, size, GREY, False) for line in lines], spacing=1.12)


def page(prs, number, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    shape(slide, 0, 0, 13.333, 1.06, NAVY, None, kind=MSO_SHAPE.RECTANGLE)
    shape(slide, 0, 1.06, 13.333, 0.045, BLUE, None, kind=MSO_SHAPE.RECTANGLE)
    label(slide, 0.43, 0.19, 0.78, number, 29, color=design.RGBColor(127, 179, 230), height=0.55)
    label(slide, 1.27, 0.17, 11.55, title, 23, WHITE, height=0.44)
    label(slide, 1.29, 0.69, 11.5, subtitle, 11.5,
          design.RGBColor(191, 212, 234), False, 0.28)
    return slide


def notes(slide, speech, sources):
    slide.notes_slide.notes_text_frame.text = speech + "\n\n资料依据：\n" + "\n".join(sources)


def picture_contain(slide, path, x, y, width, height):
    with Image.open(path) as image:
        ratio = image.width / image.height
    fitted_width = min(width, height * ratio)
    fitted_height = fitted_width / ratio
    slide.shapes.add_picture(str(path), Inches(x + (width - fitted_width) / 2),
                             Inches(y + (height - fitted_height) / 2),
                             width=Inches(fitted_width), height=Inches(fitted_height))


def make_cover(slide):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    shape(slide, 0.76, 0.77, 0.12, 0.40, TEAL, None, kind=MSO_SHAPE.RECTANGLE)
    label(slide, 1.02, 0.79, 6, "CCKS2026", 22, WHITE, height=0.5)
    label(slide, 0.8, 1.76, 8.3, "跨模态文旅\n知识图谱构建", 40, WHITE, height=1.75)
    label(slide, 0.83, 3.86, 7.5, "整体算法架构介绍", 22,
          design.RGBColor(170, 211, 238), False, 0.55)
    label(slide, 0.84, 4.61, 7.2, "从官方金标出发，串联数据工程、模型训练与投票推理", 13,
          design.RGBColor(190, 209, 226), False, 0.6)
    nodes = [
        (8.65, 1.78, 1.5, "文旅文本", BLUE),
        (10.8, 2.70, 1.5, "实体 / 关系", BLUE),
        (8.65, 4.00, 1.5, "实体图片", TEAL),
        (10.8, 4.60, 1.5, "视觉属性", TEAL),
    ]
    arrow(slide, 9.4, 2.45, 11.45, 3.02, design.RGBColor(125, 167, 196), 2)
    arrow(slide, 9.4, 4.25, 11.45, 4.95, design.RGBColor(125, 167, 196), 2)
    arrow(slide, 11.55, 3.38, 11.55, 4.6, design.RGBColor(125, 167, 196), 2)
    for x, y, width, value, color in nodes:
        box(slide, x, y, width, 0.68, [(value, 15, WHITE, True)], color, None)
    for x, width, value, color in [
        (0.84, 3.15, "01  数据预处理与样本构造", BLUE),
        (4.19, 3.15, "02  多任务与类型专家训练", TEAL),
        (7.54, 3.15, "03  多模型投票推理", BLUE),
    ]:
        box(slide, x, 6.18, width, 0.56, [(value, 12.5, WHITE, True)], color, None)
    label(slide, 0.84, 7.02, 10, "100 篇文本 + 100 张图片  ·  LLaMA-Factory / LoRA / vLLM", 11,
          design.RGBColor(168, 193, 215), False, 0.25)
    notes(slide,
          "这次介绍从数据怎样进入模型开始，而不是只罗列模型名称。官方提供 200 条训练记录，"
          "其中 100 条是文本实体关系抽取，100 条是图像属性抽取。接下来依次说明预处理、"
          "Task1 的 2,429 条训练记录如何展开、32B 专家的实体对训练，以及 VLM 的图像属性链路。",
          ["tianchi/travel/train.jsonl", "tianchi/travel/test_b/src/"])


def make_preprocessing(prs):
    slide = page(prs, "02", "数据预处理：把文本、图片与监督标签对齐",
                 "输入口径：200 条官方记录 = 100 篇 Task1 文本 + 100 张 Task2 图片；以下对应最终 v6 数据路径")
    box(slide, 0.45, 1.32, 12.43, 0.57,
        [("读取 train.jsonl  →  按 passage / type 分流  →  清洗与图像缓存  →  构造任务样本  →  注册数据集", 15, NAVY, True)], BG, None)
    panel(slide, 0.45, 2.10, 4.0, 3.94, "A  文本：清洗正文，保留金标写法", [
        "clean_passage：全角空格转半角；",
        "移除 TAG标签耗时…秒；压缩行内空白。",
        "",
        "normalize_text：全半角与空白归一，",
        "用于匹配实体、端点与实体对去重。",
        "",
        "实际样例 p_79：",
        "乔家大院位于山西省祁县乔家堡村。",
        "保留地点实体、年代和金标 description。",
    ], size=12.7)
    panel(slide, 4.65, 2.10, 3.93, 3.94, "B  图片：缓存文件与标签一一对应", [
        "实际样例 t2_008：type = artifacts",
        "media_paths → 本地 t2_008.png",
        "统一从 media_cache 解析图片文件。",
        "",
        "ShareGPT 多模态样本：",
        "user：<image> + 按类型定义的字段",
        "images：[本地图片路径]",
        "assistant：{target_attrs: 官方标签}",
        "缺失图片跳过并记录；本地 base 共 100 条。",
    ], TEAL, TEAL_L, size=12.3)
    panel(slide, 8.78, 2.10, 4.10, 3.94, "C  样本组织：每条数据可追溯", [
        "文本样本保留 id / source_id / task。",
        "长文按 3–5 句重叠裁剪，最多 4 段；",
        "片段至少含 3 个金标实体才保留。",
        "关系两端均落在片段内才保留该关系。",
        "",
        "Task1 → Alpaca：指令 / 输入 / 输出",
        "Task2 → ShareGPT：消息 + 图片",
        "dataset_info.json → LLaMA-Factory",
        "训练与推理复用同一视角 / 类型字段定义。",
    ], ORANGE, ORANGE_L, size=12.3)
    box(slide, 0.45, 6.30, 12.43, 0.56,
        [("切分口径：留出验证应先按 source_id 分组再展开；当前 v6 最终提交使用全部金标训练，不设独立 dev。", 12.5, NAVY, True)], BG, None)
    notes(slide,
          "先解释官方 200 条的组成。文本清洗只处理版面噪声，不把金标关系描述改成我自己写的同义表达。"
          "normalize_text 的去空白和全半角转换主要用于比较、匹配和去重键；最终 v6 构造器读取原始金标并保留其写法。"
          "图像侧通过 URL 的文件名解析本地缓存，图片占位符、图片文件与 target_attrs 配成一条 ShareGPT 样本。"
          "长文本裁剪是保留原文的增强，没有引入外部事实。每段只保留段内实体及两端均存在的关系。"
          "需要区分调参验证和最终训练：这次展示的 v6 训练数据使用全部官方金标，无独立 dev。"
          "如果做严格留出验证，应先按 source_id 分组，再只在训练组做增强；训练集回测不能当泛化分数。",
          ["tianchi/travel/src/task1_v3_utils.py:clean_passage / normalize_text",
           "tianchi/travel/test_b/src/build_task1_v6_entity_sft.py:split_passage_segments / main",
           "tianchi/travel/src/task2_sft_common.py:resolve_cached_image / build_user_instruction",
           "tianchi/travel/test_b/src/build_task2_full_sft_data.py"])
    return slide


def make_extractor(prs):
    slide = page(prs, "04", "27B 联合抽取器：100 篇文本怎样展开为 2,429 条？",
                 "同一金标派生实体抽取、四视角联合抽取、实体判别与修复任务；图中 p_79 均来自本地真实训练文件")
    label(slide, 0.46, 1.35, 4.2, "全量账本：100 篇 → 2,429 条", 18)
    rows = [
        ("实体抽取", "405", "100 全文 + 305 有效片段"),
        ("联合抽取 · 4 视角", "1,524", "(100 全文 + 281 关系片段) × 4"),
        ("实体判别", "200", "每篇 2 组：金标 + 文内难负实体"),
        ("实体修复", "300", "每篇 3 组：加噪声 + 删实体 → 金标"),
    ]
    for index, (title, count, detail) in enumerate(rows):
        y = 1.95 + index * 0.84
        shape(slide, 0.45, y, 4.13, 0.73, BG, None)
        label(slide, 0.60, y + 0.09, 2.65, title, 14)
        label(slide, 3.28, y + 0.07, 1.10, count, 21, BLUE, height=0.4)
        label(slide, 0.60, y + 0.43, 3.82, detail, 10.9, GREY, False, 0.23)
    box(slide, 0.45, 5.43, 4.13, 0.60,
        [("405 + 1,524 + 200 + 300 = 2,429", 14.7, WHITE, True)], BLUE, None)
    label(slide, 0.48, 6.19, 4.08, "训练：Qwen3.6-27B + LoRA\nr=32 / α=64，混合上述全部任务。", 12.2, GREY, False, 0.6)
    panel(slide, 4.82, 1.32, 8.05, 0.97, "真实原文 p_79（节选）", [
        "“乔家大院位于山西省祁县乔家堡村。……1755年建统楼院……”",
    ], BLUE, BLUE_L, size=12.5)
    label(slide, 4.84, 2.44, 8.02, "同一条金标关系 → 4 种输出结构（仅展示关系，实体列表略）", 13.5)
    examples = [
        (4.82, 2.95, "standard · 对象列表", '{"relations":[{"subject":"乔家大院",\n"description":"的所在地是",\n"object":"山西省祁县乔家堡村"}]}'),
        (8.94, 2.95, "triples · 三元组数组", '{"triples":[["乔家大院",\n"的所在地是",\n"山西省祁县乔家堡村"]]}'),
        (4.82, 4.15, "subject_groups · 按主语分组", '{"relation_groups":[{"subject":"乔家大院",\n"items":[{"description":"的所在地是",\n"object":"山西省祁县乔家堡村"}]}]}'),
        (8.94, 4.15, "object_groups · 按宾语分组", '{"object_relations":[{"object":"山西省祁县乔家堡村",\n"items":[{"subject":"乔家大院",\n"description":"的所在地是"}]}]}'),
    ]
    for x, y, title, content in examples:
        shape(slide, x, y, 3.93, 1.08, BG, None)
        label(slide, x + 0.12, y + 0.08, 3.69, title, 11.6, BLUE)
        label(slide, x + 0.12, y + 0.37, 3.69, content, 10.0, GREY, False, 0.65)
    label(slide, 4.84, 5.49, 8.02,
          "p_79 实际展开：4 条实体抽取 + 16 条联合 + 2 条判别 + 3 条修复 = 25 条", 13, NAVY, True, 0.50)
    label(slide, 4.84, 6.13, 8.02,
          "判别样例：乔家大院 → keep=true；艺术价值 → keep=false\n修复样例：删掉“祁县乔家”等噪声，补回被删的“1755年 / 新院”。", 12.2, GREY, False, 0.70)
    notes(slide,
          "这里先纠正一个容易误讲的数字：不是 200 篇文本展开为 2,429 条，而是官方 200 条里属于 Task1 的 100 篇。"
          "按真实 JSONL 计数，实体抽取 405 条，其中全文 100 条，片段 305 条。"
          "四视角联合任务每个视角 381 条，等于 100 全文加 281 个有关系片段；总计 1,524 条。"
          "并不是所有实体片段都有两端均在段内的关系，因此 305 和 281 不相等。"
          "判别每篇两组共 200；修复每篇三组共 300；相加精确等于 2,429。"
          "用 p_79 乔家大院串起来：它有 3 个保留片段，加全文共 4 个抽取输入；每个输入有关系，"
          "因此联合抽取 4 乘 4 等于 16，加 2 组判别和 3 组修复等于 25。"
          "四视角只改变序列化组织，表达的关系方向保持不变。页面只节选一条关系，完整训练输出还含 entities。"
          "judge_0 中乔家大院标为 true，艺术价值标为 false；repair_0 的噪声候选含祁县乔家，"
          "同时缺少 1755年、1921年、新院，训练目标恢复完整金标。"
          "这些任务混合训练同一个 Qwen3.6-27B LoRA，并非四个独立模型。"
          "启动脚本默认 r=32、alpha=64、lr=2e-5、2 epochs，模板 lora_target=all、cutoff_len=2048。"
          "推理四视角各采样 7 次，提供实体与粗关系候选，再交给后续关系专家。",
          ["tianchi/travel/test_b/data/task1/task1_v6_entity_sft_train.jsonl",
           "p_79__full__joint_standard / joint_triples / joint_subject_groups / joint_object_groups",
           "p_79__full__entity_judge_0 / entity_repair_0 / seg_0 / seg_1 / seg_2",
           "tianchi/travel/test_b/src/build_task1_v6_entity_sft.py:make_entity_records",
           "tianchi/travel/test_b/src/task1_mve_common.py:standard_to_view_payload",
           "tianchi/travel/test_b/run_train_task1_full_lora.sh"])
    return slide


def make_pairs(prs):
    slide = page(prs, "05", "32B 关系专家：实体对如何整理，难负例如何构造？",
                 "正例读金标三元组；负例围绕易混淆端点构造；页面所列正负对均能在 p_79 的实际 SFT 文件中找到")
    box(slide, 0.45, 1.32, 12.43, 0.64,
        [("原文依据：“乔家大院位于山西省祁县乔家堡村。……1755年建统楼院……增修眺阁、更楼……”", 13.2, NAVY, True)], BLUE_L, None)
    panel(slide, 0.45, 2.15, 3.51, 3.85, "01  训练：把关系变为有向实体对", [
        "输入 = 全文 + subject + object",
        "        + 局部证据 + 候选实体列表",
        "",
        "正例：金标关系直接展开。",
        "负例：排除全部 gold_pairs，",
        "再去掉自环与重复实体对。",
        "",
        "2,192 正例 + 6,576 负例",
        "= 8,768 条，正负比 1 : 3",
        "目标配比：难负约 70%，随机约 30%。",
    ], size=11.9)
    label(slide, 4.23, 2.15, 8.42, "02  真实样例：同一篇文章构造不同监督", 16)
    items = [
        ("金标正例", "乔家大院 → 统楼院", 'true；description = “在1755年建造了”', BLUE, BLUE_L),
        ("反向难负", "统楼院 → 乔家大院", 'false；description = ""（方向倒置）', ORANGE, ORANGE_L),
        ("共享端点难负", "乔家大院 → 1871年", 'false；description = ""（保留主语，换宾语）', ORANGE, ORANGE_L),
        ("同句共现难负", "眺阁 → 更楼", 'false；description = ""（共现不等于标注关系）', ORANGE, ORANGE_L),
    ]
    for index, (kind, pair, target, color, fill) in enumerate(items):
        y = 2.72 + index * 0.77
        shape(slide, 4.22, y, 8.65, 0.66, fill, None)
        label(slide, 4.36, y + 0.09, 1.68, kind, 12, color)
        label(slide, 6.15, y + 0.08, 6.48, pair, 13.2, NAVY)
        label(slide, 6.15, y + 0.37, 6.48, target, 11.4, GREY, False, 0.25)
    label(slide, 4.25, 5.92, 8.58,
          "负例口径：该有向对未被金标标注；false 不等同于现实世界中绝无联系。", 11.6, MUTED, False, 0.52)
    box(slide, 0.45, 6.53, 12.43, 0.45,
        [("推理接入：27B 粗关系端点及反向对 → 同句 / 触发词候选 → 端点校验、去重、每篇 ≤100 对 → 32B 复核", 12.1, WHITE, True)], NAVY, None)
    notes(slide,
          "这一页要把实体判别负例和关系实体对负例区分清楚。上一页是某个词是不是有效实体；"
          "这一页是在两个已给定实体之间判断是否存在标注的有向关系。"
          "训练正例从每条金标三元组取 subject 和 object，description 保持金标原文。"
          "p_79 的 pos_0001 是乔家大院到统楼院，描述是在1755年建造了。"
          "实际 neg_0019 把它反向成统楼院到乔家大院；neg_0013 保留乔家大院但把宾语换为1871年；"
          "neg_0016 是同句出现的眺阁和更楼。它们都在存量训练 JSONL 中标记 false。"
          "生成器依次构建反向、共享单端点、同句共现的 hard 池，再构建随机 easy 池，"
          "按目标 0.7 难负比例交错；取前缀时每篇负例最多为正例数三倍，池耗尽时实际比例可偏离 70%。"
          "已生成文件合计 2,192 正例、6,576 负例。"
          "注意 false 的含义是未在该数据的 gold_pairs 中标注，不证明这两个实体在事实层面完全无关；"
          "不完整标注可能引入假负例，这是该策略的实际边界。"
          "证据函数优先找双端点同句，否则取单端点句，再兜底截全文，最多 220 字；全文仍会输入专家。"
          "例如乔家大院与统楼院不在同一句，存量正例的局部证据会回退到第一句，不能把该证据称为完整关系证据。"
          "训练和推理来源不同：推理阶段无金标，先取 27B 的粗关系端点与反向对，再补充同句共现候选，"
          "触发词命中时补反向；端点必须在候选实体集中，去重并限制每篇100对。专家再进行5次采样复核。",
          ["tianchi/travel/test_b/src/build_task1_relation_desc_sft.py:build_negative_pairs / interleave_by_ratio",
           "tianchi/travel/test_b/data/task1_relation_desc/task1_v6_relation_desc_train.jsonl",
           "p_79__pos_0001 / p_79__neg_0019 / p_79__neg_0013 / p_79__neg_0016",
           "tianchi/travel/test_b/src/build_task1_relation_candidates.py:build_candidates",
           "tianchi/travel/src/task1_v3_utils.py:find_evidence"])
    return slide


def make_vlm(prs):
    slide = page(prs, "06", "VLM 属性抽取：一张唐三彩图，怎样变成结构化属性？",
                 "真实样例 t2_008 · artifacts；训练目标取官方金标，右侧结果取本地训练集预测节选")
    box(slide, 0.45, 1.31, 12.43, 0.56,
        [("训练：100 图训练 base LoRA → 从 base 分别续训 3 个类型专家：建筑 39 / 文物 45 / 自然景观 16", 13.6, NAVY, True)], TEAL_L, None)
    shape(slide, 0.45, 2.08, 3.12, 3.49, BG, None)
    picture_contain(slide, TRAVEL / "data/media_cache/t2_008.png", 0.59, 2.22, 2.84, 2.58)
    label(slide, 0.61, 4.99, 2.81, "t2_008.png  ·  type=artifacts", 11.5, NAVY)
    label(slide, 0.61, 5.30, 2.81, "user：<image> + 文物字段结构", 10.8, GREY, False)
    arrow(slide, 3.61, 3.52, 3.99, 3.52, TEAL, 2)
    panel(slide, 4.05, 2.08, 3.56, 1.04, "视觉编码与跨模态投影", [
        "Vision Tower + Projector：冻结",
    ], BLUE, BLUE_L, size=12.4)
    arrow(slide, 5.83, 3.14, 5.83, 3.38, TEAL, 2)
    panel(slide, 4.05, 3.44, 3.56, 1.11, "Qwen3.6-27B · 文物专家 LoRA", [
        "语言侧学习：看图 → 属性 JSON",
    ], TEAL, TEAL_L, size=11.6)
    panel(slide, 4.05, 4.77, 3.56, 0.94, "官方训练目标（节选）", [
        "陶瓷器 / 唐三彩；颜色主调 / 唐三彩多色",
    ], ORANGE, ORANGE_L, size=10.9)
    arrow(slide, 7.65, 3.77, 8.02, 3.77, TEAL, 2)
    panel(slide, 8.08, 2.08, 4.79, 3.63, "本地真实预测（节选，非独立测试）", [
        '"artifacts_type": {',
        '  "type_name": "陶瓷器",',
        '  "sub_type": "唐三彩"',
        '}',
        "visual_features（逐对输出）：",
        "颜色主调 → 唐三彩多色",
        "造型轮廓 → 仿生形（动物）",
        "表面工艺 → 圆雕",
    ], TEAL, TEAL_L, size=13)
    label(slide, 0.48, 5.91, 12.35,
          "推理：type 路由专家 → 10 次采样 → JSON 解析 → 词表归一 + 组合过滤 → 按属性对投票", 14.2, NAVY)
    box(slide, 0.45, 6.42, 12.43, 0.57,
        [("词表在后处理使用；已知 name 的不合法 sub 组合会被过滤。grid_opt 文物阈值：单选 ≥7 票，多选 ≥5 票。", 12.0, GREY, False)], BG, None)
    notes(slide,
          "用官方 t2_008 的唐三彩马说明跨模态链路。输入由图片、已知 type=artifacts 和输出字段结构组成。"
          "系统要求只根据可见信息输出合法 JSON。最终 task2_sft_common 的 prompt 不注入候选词表，"
          "而是让模型从 SFT 学习标签分布；不要把早期候选枚举提示方式讲成最终实现。"
          "训练数据是 ShareGPT：system、含 image 占位符的 user、包含官方 target_attrs 的 assistant，以及 images 路径。"
          "先用100张图训练 base，再分别以建筑39、文物45、自然景观16条续训类型专家，"
          "专家的100条是对同一批图按类型复用，不是新增100张官方图。视觉塔和投影层冻结，训练语言侧 LoRA。"
          "图片中多色釉面、动物造型等视觉特征，通过语言侧映射到固定 JSON 字段与标准标签。"
          "右侧是真实本地训练集预测的节选，类型为陶瓷器/唐三彩，三组展示的视觉特征也与金标相同。"
          "但完整金标有7组视觉特征，该存量预测只有5组，漏掉工艺技法/模铸和表面工艺/堆塑。"
          "因此不能将这条展示说成全部属性正确，也不能把训练集回测当独立测试成绩。"
          "推理按type加载专家，采样10次；每次先解析、归一和过滤，再对(name,sub)整对统计票数。"
          "snap_to_vocab 做空白/全半角归一、精确匹配和包含关系回退，不是任意语义相似度纠错。"
          "组合过滤只在name已知而sub不在该name金标组合中时删除；未见name保留，是保守过滤。"
          "仓库 grid_opt 配置对文物单选设7票、多选设5票。这里展示实际阈值，不编造这张图片的10次采样票数。",
          ["tianchi/travel/train.jsonl:id=t2_008",
           "tianchi/travel/data/media_cache/t2_008.png",
           "tianchi/travel/test_b/outputs/train/pred_task2_train_v6_train_f1.jsonl:id=t2_008",
           "tianchi/travel/src/task2_sft_common.py",
           "tianchi/travel/test_b/src/build_task2_full_sft_data.py",
           "tianchi/travel/test_b/run_train_task2_full_lora.sh",
           "tianchi/travel/test_b/configs/qwen3.6-27b_task2_base_full_sft_template.yaml",
           "tianchi/travel/src/task2_postprocess.py",
           "tianchi/travel/test_b/configs/task2_type_vote_grid_opt.json"])
    return slide


def main():
    official = read_rows(TRAVEL / "train.jsonl")
    entity_rows = read_rows(TRAVEL / "test_b/data/task1/task1_v6_entity_sft_train.jsonl")
    relation_rows = read_rows(TRAVEL / "test_b/data/task1_relation_desc/task1_v6_relation_desc_train.jsonl")
    counts = Counter(row["task"] for row in entity_rows)
    assert len(official) == 200 and sum("passage" in row for row in official) == 100
    assert len(entity_rows) == 2429 and len({row["source_id"] for row in entity_rows}) == 100
    assert counts["task1_v6_entity_extract"] == 405
    assert counts["task1_v6_entity_judge"] == 200 and counts["task1_v6_entity_repair"] == 300
    assert all(counts[f"task1_v6_joint_{view}"] == 381 for view in ("standard", "triples", "subject_groups", "object_groups"))
    assert Counter(json.loads(row["output"])["has_relation"] for row in relation_rows) == {True: 2192, False: 6576}
    sample_rows = [row for row in entity_rows if row["source_id"] == "p_79"]
    assert len(sample_rows) == 25
    relation_map = {row["id"]: row for row in relation_rows}
    for suffix, subject, obj, expected in [
        ("pos_0001", "乔家大院", "统楼院", True),
        ("neg_0019", "统楼院", "乔家大院", False),
        ("neg_0013", "乔家大院", "1871年", False),
        ("neg_0016", "眺阁", "更楼", False),
    ]:
        sample = relation_map[f"p_79__{suffix}"]
        assert f"subject：{subject}\n" in sample["input"] and f"object：{obj}\n" in sample["input"]
        assert json.loads(sample["output"])["has_relation"] is expected
    image_row = next(row for row in official if row["id"] == "t2_008")
    predictions = read_rows(TRAVEL / "test_b/outputs/train/pred_task2_train_v6_train_f1.jsonl")
    image_prediction = next(row for row in predictions if row["id"] == image_row["id"])
    assert image_row["target_attrs"]["artifacts_type"] == image_prediction["target_attrs"]["artifacts_type"]
    for name, feature in [("颜色主调", "唐三彩多色"), ("造型轮廓", "仿生形（动物）"), ("表面工艺", "圆雕")]:
        assert {"visual_elements": name, "specific_feature": feature} in image_prediction["target_attrs"]["visual_features"]
    prs = Presentation(SOURCE)
    original = list(prs.slides)
    if not original[0].shapes:
        cover = original.pop(0)
    else:
        cover = prs.slides.add_slide(prs.slide_layouts[6])
    assert len(original) == 3
    make_cover(cover)
    preprocessing = make_preprocessing(prs)
    extractor = make_extractor(prs)
    pairs = make_pairs(prs)
    vlm = make_vlm(prs)
    ordered = [cover, original[0], preprocessing, original[1], extractor, pairs, vlm, original[2]]
    identifiers = {entry.rId: entry for entry in prs.slides._sldIdLst}
    for entry in list(prs.slides._sldIdLst):
        prs.slides._sldIdLst.remove(entry)
    for slide in ordered:
        prs.slides._sldIdLst.append(identifiers[next(key for key, rel in prs.part.rels.items() if rel.target_part is slide.part)])
    replacements = {
        "数据生成工程：200 条金标 → 1.1 万条多任务 SFT 数据": "数据生成工程：200 条金标 → 11,397 条 SFT 训练记录",
        "passage 清洗 / 去重\n实体与关系归一\n按 source_id 切分防泄漏\n图片下载 → media_cache":
        "passage 清洗 / 匹配归一\n保留金标实体与关系写法\nv6 最终训练使用全部金标\n图片缓存 → media_cache",
    }
    for slide in original:
        for item in slide.shapes:
            if not item.has_text_frame:
                continue
            for paragraph in item.text_frame.paragraphs:
                for run in paragraph.runs:
                    if run.text in replacements:
                        run.text = replacements[run.text]
            if "按 source_id 切分防泄漏" in item.text:
                for paragraph in item.text_frame.paragraphs:
                    for run in paragraph.runs:
                        run.text = run.text.replace("按 source_id 切分防泄漏", "v6 最终训练使用全部金标")
                        run.text = run.text.replace("passage 清洗 / 去重", "passage 清洗 / 匹配归一")
                        run.text = run.text.replace("实体与关系归一", "保留金标实体与关系写法")
    for slide, number in [(original[0], "01"), (original[1], "03"), (original[2], "07")]:
        for item in slide.shapes:
            if item.has_text_frame and re.fullmatch(r"0[123]", item.text.strip()):
                item.text_frame.paragraphs[0].runs[0].text = number
    notes(original[0], "先介绍任务：Task1从文本抽实体和描述关系，Task2从图片补充属性，两者共同组成文旅知识图谱。"
          "官方200条训练记录分别为100篇文本和100张图。现有页面的杀猪菜与文物示例用于展示业务输入输出；"
          "后续新增页切换到真实训练样例p_79与t2_008解释数据构造。",
          ["原始PPT业务页", "tianchi/travel/train.jsonl"])
    notes(original[1], "这是数据总账。27B抽取器2429条，32B关系专家8768条，VLM base100条、类型专家合计100条，"
          "训练记录合计11397。VLM专家复用同一批100张官方图片，不代表新增独立图像数据。"
          "后面三页分别展开每一条泳道的真实构造过程。当前最终v6全量训练，不能将按source_id留出验证的原则"
          "误说成这批全量训练文件还包含独立dev。",
          ["tianchi/travel/test_b/data/task1/", "tianchi/travel/test_b/data/task1_relation_desc/",
           "tianchi/travel/test_b/data/task2_base/", "tianchi/travel/test_b/data/task2/"])
    notes(original[2], "回到整体架构。训练三个分支：27B联合抽取、32B关系描述专家、27B VLM base和类型专家。"
          "Task1推理四视角各7次得到候选，整理每篇最多100个有向实体对，交32B专家5次采样，最后做投票和端点约束。"
          "Task2按type路由专家并进行10次采样，词表归一、组合过滤和按属性对投票。最后合并两任务提交。"
          "采样次数、阈值和最终分数沿用原架构页与本地运行脚本；新增页面解释它们的数据来源与工作机制。",
          ["原始PPT模型页", "tianchi/travel/test_b/src/build_task1_relation_candidates.py",
           "tianchi/travel/test_b/configs/task2_type_vote_grid_opt.json"])
    for index, slide in enumerate(ordered, start=1):
        found = False
        for item in slide.shapes:
            if item.has_text_frame and re.fullmatch(r"\d / 3", item.text.strip()):
                item.text_frame.paragraphs[0].runs[0].text = f"{index} / 8"
                found = True
        if not found and index != 1:
            label(slide, 11.99, 7.20, 0.88, f"{index} / 8", 9, MUTED, False, 0.23)
            label(slide, 0.45, 7.20, 10.8, "CCKS2026 · 跨模态文旅知识图谱构建  |  数据与样例依据已写入演讲者备注", 9, MUTED, False, 0.23)
    prs.core_properties.title = "CCKS2026 跨模态文旅知识图谱构建"
    prs.core_properties.subject = "整体算法架构、预处理与真实数据样例"
    prs.save(OUTPUT)
    guide = OUTPUT.with_name("CCKS2026_训推架构_扩展版讲解备注.md")
    guide.write_text("# CCKS2026 跨模态文旅知识图谱构建\n\n" + "\n\n".join(
        f"## 第 {index} 页\n\n{slide.notes_slide.notes_text_frame.text}"
        for index, slide in enumerate(ordered, 1)
    ) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT} ({len(prs.slides)} slides)")
    print(f"Saved {guide}")


if __name__ == "__main__":
    main()
