# -*- coding: utf-8 -*-
"""CCKS 2026 文旅知识图谱：3 页训推架构 PPT（业务 / 数据生成工程 / 模型算法架构）。

所有图形均为 PowerPoint 原生形状，可直接在 PPT 中编辑。
用法：python make_arch_ppt.py [output.pptx]
"""
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

# ── palette ──────────────────────────────────────────────────────────
NAVY = RGBColor(0x0F, 0x2A, 0x4A)
BLUE = RGBColor(0x1F, 0x6F, 0xB2)
TEAL = RGBColor(0x13, 0x8D, 0x8A)
ORANGE = RGBColor(0xD9, 0x7A, 0x1E)
RED = RGBColor(0xC8, 0x4B, 0x31)
GREY = RGBColor(0x3E, 0x45, 0x4D)
MUTED = RGBColor(0x7A, 0x84, 0x8F)
LINE = RGBColor(0xC9, 0xD3, 0xDD)
BG = RGBColor(0xF5, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE_L = RGBColor(0xE6, 0xF0, 0xFA)
TEAL_L = RGBColor(0xE3, 0xF4, 0xF3)
ORANGE_L = RGBColor(0xFC, 0xF0, 0xE2)
RED_L = RGBColor(0xFA, 0xE8, 0xE4)
FONT = "Microsoft YaHei"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW = 13.333


def I(v):
    return Inches(v)


# ── primitives ───────────────────────────────────────────────────────
def shape(slide, x, y, w, h, fill=None, line=None, lw=1.0, kind=MSO_SHAPE.ROUNDED_RECTANGLE,
          radius=0.08, dash=False):
    s = slide.shapes.add_shape(kind, I(x), I(y), I(w), I(h))
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill is not None:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    else:
        s.fill.background()
    if line is not None:
        s.line.color.rgb = line
        s.line.width = Pt(lw)
        if dash:
            ln = s.line._get_or_add_ln()
            d = etree.SubElement(ln, qn("a:prstDash"))
            d.set("val", "dash")
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = I(0.06)
    tf.margin_top = tf.margin_bottom = I(0.03)
    tf.word_wrap = True
    return s


def write(tf, lines, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0):
    """lines: list of (text, size, color, bold) or str. A line may also be a list of runs."""
    tf.vertical_anchor = anchor
    first = True
    for ln in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.line_spacing = spacing
        runs = ln if isinstance(ln, list) else [ln]
        for r in runs:
            if isinstance(r, str):
                r = (r, 11, GREY, False)
            text, size, color, bold = r
            run = p.add_run()
            run.text = text
            run.font.size = Pt(size)
            run.font.color.rgb = color
            run.font.bold = bold
            run.font.name = FONT
            rpr = run._r.get_or_add_rPr()
            ea = rpr.find(qn("a:ea"))
            if ea is None:
                ea = etree.SubElement(rpr, qn("a:ea"))
            ea.set("typeface", FONT)


def box(slide, x, y, w, h, lines, fill=WHITE, line=LINE, lw=1.0, align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE, kind=MSO_SHAPE.ROUNDED_RECTANGLE, dash=False, spacing=1.0):
    s = shape(slide, x, y, w, h, fill, line, lw, kind, dash=dash)
    write(s.text_frame, lines, align, anchor, spacing)
    return s


def text(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.0):
    t = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
    tf = t.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    write(tf, lines, align, anchor, spacing)
    return t


def arrow(slide, x1, y1, x2, y2, color=MUTED, lw=1.5, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
    c.line.color.rgb = color
    c.line.width = Pt(lw)
    ln = c.line._get_or_add_ln()
    if dash:
        d = etree.SubElement(ln, qn("a:prstDash"))
        d.set("val", "dash")
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("h", "med")
    return c


def elbow(slide, pts, color=MUTED, lw=1.5, dash=False):
    """Polyline made of straight segments; arrowhead on the last one."""
    for i in range(len(pts) - 1):
        (x1, y1), (x2, y2) = pts[i], pts[i + 1]
        if i == len(pts) - 2:
            arrow(slide, x1, y1, x2, y2, color, lw, dash)
        else:
            c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
            c.line.color.rgb = color
            c.line.width = Pt(lw)
            if dash:
                ln = c.line._get_or_add_ln()
                d = etree.SubElement(ln, qn("a:prstDash"))
                d.set("val", "dash")


def pill(slide, x, y, w, h, label, fill, size=10, color=WHITE):
    s = shape(slide, x, y, w, h, fill, None, kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    s.text_frame.margin_left = s.text_frame.margin_right = I(0.02)
    write(s.text_frame, [(label, size, color, True)])
    return s


def header(slide, num, title, sub):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    shape(slide, 0, 0, SW, 0.95, NAVY, None, kind=MSO_SHAPE.RECTANGLE)
    shape(slide, 0, 0.95, SW, 0.05, BLUE, None, kind=MSO_SHAPE.RECTANGLE)
    text(slide, 0.45, 0.17, 0.9, 0.62, [(num, 30, RGBColor(0x7F, 0xB3, 0xE6), True)])
    text(slide, 1.25, 0.16, 9.5, 0.45, [(title, 24, WHITE, True)])
    text(slide, 1.27, 0.6, 11.5, 0.3, [(sub, 11.5, RGBColor(0xBF, 0xD4, 0xEA), False)])
    text(slide, 9.6, 0.36, 3.3, 0.3,
         [("CCKS 2026 · 跨模态文旅知识图谱构建", 10, RGBColor(0x9F, 0xBC, 0xDA), False)],
         align=PP_ALIGN.RIGHT)


def section_title(slide, x, y, label, color=NAVY, w=4.0):
    shape(slide, x, y + 0.04, 0.07, 0.24, color, None, kind=MSO_SHAPE.RECTANGLE)
    text(slide, x + 0.15, y, w, 0.32, [(label, 13.5, color, True)])


def footer(slide, page):
    text(slide, 0.45, 7.17, 8, 0.25,
         [("基于 LLaMA-Factory 的 LoRA SFT + vLLM 推理 ｜ B 榜 0.4946 · 三等奖", 9, MUTED, False)])
    text(slide, 12.2, 7.17, 0.7, 0.25, [(f"{page} / 3", 9, MUTED, False)], align=PP_ALIGN.RIGHT)


# ═════════════════════════════════════════════════════════════════════
# Slide 1 — 业务内容说明
# ═════════════════════════════════════════════════════════════════════
def slide_business():
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "01", "业务内容：从文旅文本与图片自动构建知识图谱",
           "两个子任务共同补全图谱：Task1 抽取实体与关系（文本侧），Task2 补充视觉属性（图像侧）")

    # ── 业务链路 ──
    section_title(s, 0.45, 1.18, "业务链路")
    y, h = 1.62, 1.08
    items = [
        (0.45, 2.55, [("多源文旅数据", 13, NAVY, True),
                      ("游记 / 百科 / 介绍文本", 10.5, GREY, False),
                      ("景点 · 文物 · 景观图片", 10.5, GREY, False)], BG, LINE),
        (3.55, 3.55, [("知识图谱构建系统（本项目）", 13, WHITE, True),
                      ("Task1 文本知识抽取  ·  Task2 跨模态属性扩充", 10.5, WHITE, False),
                      ("Qwen3.6-27B / Qwen3-32B  LoRA 微调", 10.5, RGBColor(0xCF, 0xE2, 0xF5), False)],
         BLUE, None),
        (7.65, 2.55, [("结构化文旅知识", 13, NAVY, True),
                      ("实体 · 三元组关系", 10.5, GREY, False),
                      ("类型 / 风格 / 视觉特征", 10.5, GREY, False)], BG, LINE),
        (10.75, 2.13, [("下游应用", 13, NAVY, True),
                       ("智能导览 · 旅游问答", 10.5, GREY, False),
                       ("线路推荐 · 文化溯源", 10.5, GREY, False)], BG, LINE),
    ]
    for x, w, lines, fill, line in items:
        box(s, x, y, w, h, lines, fill=fill, line=line)
    for x1, x2 in [(3.0, 3.55), (7.1, 7.65), (10.2, 10.75)]:
        arrow(s, x1 + 0.02, y + h / 2, x2 - 0.04, y + h / 2, BLUE, 2)

    # ── 两个子任务卡片 ──
    cy, ch = 2.98, 2.95
    cards = [
        (0.45, "Task1  文本知识抽取", "权重 0.6", BLUE, BLUE_L),
        (6.79, "Task2  跨模态属性扩充", "权重 0.4", TEAL, TEAL_L),
    ]
    for x, title, weight, c, cl in cards:
        shape(s, x, cy, 6.09, ch, WHITE, c, 1.25, radius=0.04)
        shape(s, x, cy, 6.09, 0.46, c, None, kind=MSO_SHAPE.RECTANGLE)
        text(s, x + 0.2, cy + 0.08, 4, 0.32, [(title, 14, WHITE, True)])
        pill(s, x + 4.95, cy + 0.1, 0.95, 0.27, weight, WHITE, 10, c)

    # Task1 内容
    x0 = 0.65
    box(s, x0, 3.6, 2.35, 1.2,
        [("输入：文旅文本", 10.5, BLUE, True),
         ("“杀生鱼是赫哲族人逢年过节必不可少的下酒菜，被黑龙江沿岸的人们誉为天下第一菜……”",
          9.5, GREY, False)],
        fill=BLUE_L, line=None, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
    arrow(s, 3.05, 4.2, 3.4, 4.2, BLUE, 1.75)
    box(s, 3.45, 3.6, 2.89, 1.2,
        [("输出：实体 + 三元组", 10.5, BLUE, True),
         ("实体：杀生鱼、赫哲族、天下第一菜…", 9.5, GREY, False),
         ("(杀生鱼, 被…誉为, 天下第一菜)", 9.5, GREY, False),
         ("(全鱼宴, 最令人叫绝的菜品是, 杀生鱼)", 9.5, GREY, False)],
        fill=BLUE_L, line=None, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
    text(s, x0, 4.98, 5.75, 0.95, [
        [("评分  ", 10, BLUE, True), ("实体 F1 × 0.6 + 关系 F1 × 0.4（三元组三字段逐字精确匹配）", 10, GREY, False)],
        [("难点  ", 10, BLUE, True), ("细粒度实体 vs 泛化词过滤（“传统美食”不算实体）；别名消歧", 10, GREY, False)],
        [("关键  ", 10, BLUE, True), ("描述为原文锚定短语，92% 金标描述唯一，自由生成几乎必然失配", 10, GREY, False)],
    ], spacing=1.15)

    # Task2 内容
    x1 = 6.99
    box(s, x1, 3.6, 2.0, 1.2,
        [("输入：图片 + 类型", 10.5, TEAL, True),
         ("t2_038.png", 9.5, GREY, False),
         ("type = artifacts", 9.5, GREY, False),
         ("（另有建筑景点 / 自然景观）", 9, MUTED, False)],
        fill=TEAL_L, line=None, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
    arrow(s, 9.04, 4.2, 9.39, 4.2, TEAL, 1.75)
    box(s, 9.44, 3.6, 3.24, 1.2,
        [("输出：结构化属性 target_attrs", 10.5, TEAL, True),
         ("类型：金银器 / 鎏金铜器", 9.5, GREY, False),
         ("表面工艺：鎏金   纹饰主题：缠枝纹", 9.5, GREY, False),
         ("造型轮廓：碗盘形   破损：鎏金脱落", 9.5, GREY, False)],
        fill=TEAL_L, line=None, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
    text(s, x1, 4.98, 5.75, 0.95, [
        [("评分  ", 10, TEAL, True), ("属性抽取 Micro-F1（精确匹配优先，归一化模糊匹配补充）", 10, GREY, False)],
        [("难点  ", 10, TEAL, True), ("取值须落在赛方词表内；(视觉要素, 具体特征) 组合受限", 10, GREY, False)],
        [("关键  ", 10, TEAL, True), ("视觉特征高密度多选（建筑景点均 15.6 项），三类属性维度各异", 10, GREY, False)],
    ], spacing=1.15)

    # ── 约束与结果 ──
    by = 6.15
    stats = [
        ("200 条", ("金标训练集", "Task1 / Task2 各 100"), NAVY),
        ("精确匹配", ("Micro-F1 评分", "T1×0.6 + T2×0.4"), NAVY),
        ("≤70B 开源", ("禁止闭源 API", "禁止外部知识与额外标注"), NAVY),
        ("0.4946", ("B 榜 402 条测试", "获三等奖"), RED),
    ]
    w = 3.0
    for i, (big, (a, b), c) in enumerate(stats):
        x = 0.45 + i * (w + 0.143)
        shape(s, x, by, w, 0.8, BG, None, radius=0.12)
        text(s, x + 0.18, by + 0.12, 1.4, 0.56, [(big, 17, c, True)], anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 1.55, by + 0.12, w - 1.6, 0.56, [(a, 10, NAVY, True), (b, 9, GREY, False)],
             anchor=MSO_ANCHOR.MIDDLE)
    footer(s, 1)


# ═════════════════════════════════════════════════════════════════════
# Slide 2 — 数据生成工程
# ═════════════════════════════════════════════════════════════════════
def slide_data():
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "02", "数据生成工程：200 条金标 → 1.1 万条多任务 SFT 数据",
           "按任务拆解 + 难负例挖掘 + 片段增强 + 多视角序列化，统一注册为 LLaMA-Factory 数据集")

    # 列标题
    cols = [(0.45, 2.05, "原始数据与预处理"), (2.95, 6.65, "训练数据构造（每条金标展开为多类任务样本）"),
            (10.0, 2.88, "产出与推理数据")]
    for x, w, label in cols:
        text(s, x, 1.15, w, 0.3, [(label, 12, NAVY, True)])
        shape(s, x, 1.47, w, 0.025, LINE, None, kind=MSO_SHAPE.RECTANGLE)

    # ── 源数据 ──
    box(s, 0.45, 1.7, 2.05, 1.05,
        [("train.jsonl", 13, NAVY, True), ("200 条金标", 10.5, GREY, False),
         ("Task1 100 篇 · Task2 100 张", 9.5, MUTED, False)], fill=BG, line=LINE)
    arrow(s, 1.475, 2.77, 1.475, 3.0, MUTED, 1.5)
    box(s, 0.45, 3.02, 2.05, 1.62,
        [("预处理", 12, NAVY, True),
         ("passage 清洗 / 去噪", 9.5, GREY, False),
         ("实体与描述归一化", 9.5, GREY, False),
         ("按 source_id 切分防泄漏", 9.5, GREY, False),
         ("图片下载 → media_cache", 9.5, GREY, False)], fill=BG, line=LINE)
    arrow(s, 1.475, 4.66, 1.475, 4.89, MUTED, 1.5)
    box(s, 0.45, 4.91, 2.05, 1.38,
        [("标注准则 guideline", 12, NAVY, True),
         ("应抽 / 应过滤实体清单", 9.5, GREY, False),
         ("来自失分模式分析", 9.5, GREY, False),
         ("写入每条 system prompt", 9.5, GREY, False)], fill=BG, line=LINE)

    # ── 三条构造泳道 ──
    lanes = [
        (1.62, 1.45, BLUE, BLUE_L, "Task1 · 27B 联合抽取器", "build_task1_v6_entity_sft.py",
         [("实体抽取", "405", "全文 + 3~5 句滑窗\n片段实体 ≥3 才保留"),
          ("联合抽取 × 4 视角", "1,524", "同一金标 4 种结构\nstandard / triples / 分组"),
          ("实体判别", "200", "金标 + 难负例混合\n逐个判 keep / 规范名"),
          ("实体修复", "300", "注入模拟错误：\n长短语 · 泛化词 · 漏抽")],
         "2,429 条"),
        (3.22, 1.45, ORANGE, ORANGE_L, "Task1 · 32B 关系/描述专家", "build_task1_relation_desc_sft.py",
         [("正例实体对", "2,192", "金标三元组 + 证据句\n→ 关系判断 + 描述"),
          ("难负例", "约 70%", "反向对 · 共享单端点\n同句共现但无关系"),
          ("随机负例", "约 30%", "文中实体随机配对\n扩大判别覆盖面"),
          ("负例合计", "6,576", "正负比 1 : 3\n输出带 evidence 约束")],
         "8,768 条"),
        (4.82, 1.45, TEAL, TEAL_L, "Task2 · 27B VLM 属性抽取", "build_task2_*_sft_data.py",
         [("base 全量", "100", "图片 + 类型 → 属性\nsharegpt 多模态格式"),
          ("建筑景点", "39", "基于 base 续训\n类型专家 LoRA"),
          ("文物", "45", "基于 base 续训\n类型专家 LoRA"),
          ("自然景观", "16", "基于 base 续训\n类型专家 LoRA")],
         "200 条"),
    ]
    lx, lw = 2.95, 6.65
    for y, h, c, cl, title, script, cells, total in lanes:
        shape(s, lx, y, lw, h, cl, None, radius=0.05)
        shape(s, lx, y, 0.07, h, c, None, kind=MSO_SHAPE.RECTANGLE)
        text(s, lx + 0.2, y + 0.08, 4.0, 0.28, [(title, 11.5, c, True)])
        text(s, lx + 3.0, y + 0.11, 2.45, 0.25, [(script, 8.5, MUTED, False)], align=PP_ALIGN.RIGHT)
        pill(s, lx + 5.55, y + 0.08, 1.0, 0.27, total, c, 9.5)
        cw = (lw - 0.3 - 3 * 0.1) / 4
        cyy = y + 0.44
        chh = h - 0.54
        for i, (name, n, desc) in enumerate(cells):
            cx = lx + 0.18 + i * (cw + 0.1)
            lines = [(name, 10, c, True), (n, 12, NAVY, True)]
            for dl in desc.split("\n"):
                lines.append((dl, 8.5, GREY, False))
            box(s, cx, cyy, cw, chh, lines, fill=WHITE, line=None,
                align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE, spacing=0.95)

    # 预处理 → 三条泳道
    for ly, lh in [(1.62, 1.45), (3.22, 1.45), (4.82, 1.45)]:
        elbow(s, [(2.5, 3.83), (2.72, 3.83), (2.72, ly + lh / 2), (2.93, ly + lh / 2)], MUTED, 1.25)

    # 技术要点条
    ty = 6.42
    shape(s, 0.45, ty, 9.15, 0.66, BG, None, radius=0.12)
    tips = [("难负例挖掘", "n-gram 片段 / 泛化词 / 描述短语"),
            ("片段增强", "长文滑窗，扩充低资源样本"),
            ("多视角序列化", "同一金标 4 种输出结构"),
            ("词表约束", "Task2 按视觉要素分组候选")]
    for i, (a, b) in enumerate(tips):
        x = 0.65 + i * 2.27
        text(s, x, ty + 0.1, 2.2, 0.5, [[(a, 10, NAVY, True)], [(b, 8.5, GREY, False)]],
             anchor=MSO_ANCHOR.MIDDLE)

    # ── 右侧产出 ──
    rx, rw = 10.0, 2.88
    box(s, rx, 1.7, rw, 1.35,
        [("训练集（SFT）", 12, NAVY, True),
         [("27B 抽取器  ", 9.5, GREY, False), ("2,429", 9.5, BLUE, True)],
         [("32B 关系专家  ", 9.5, GREY, False), ("8,768", 9.5, ORANGE, True)],
         [("VLM base / 专家  ", 9.5, GREY, False), ("100 / 100", 9.5, TEAL, True)]],
        fill=WHITE, line=NAVY, lw=1.25)
    for ly, lh in [(1.62, 1.45), (3.22, 1.45), (4.82, 1.45)]:
        elbow(s, [(9.6, ly + lh / 2), (9.8, ly + lh / 2), (9.8, 2.375), (9.98, 2.375)], MUTED, 1.25)

    arrow(s, rx + rw / 2, 3.07, rx + rw / 2, 3.32, MUTED, 1.5)
    box(s, rx, 3.34, rw, 1.0,
        [("dataset_info.json 注册", 11.5, NAVY, True),
         ("alpaca（文本）/ sharegpt（图文）", 9.5, GREY, False),
         ("→ LLaMA-Factory LoRA SFT", 9.5, GREY, False)], fill=BG, line=LINE)

    box(s, rx, 4.55, rw, 1.25,
        [("推理数据（test_b）", 12, NAVY, True),
         ("Task1：200 篇 × 4 视角 prompt", 9.5, GREY, False),
         ("Task2：202 张，按类型分组 + 索引", 9.5, GREY, False),
         ("与回测共用同一套构造脚本", 9.5, MUTED, False)], fill=WHITE, line=LINE)

    box(s, rx, 6.0, rw, 1.08,
        [("质量诊断闭环", 11.5, RED, True),
         ("JSON 合法率 · P/R 分解", 9.5, GREY, False),
         ("预测/金标数量比 → 回灌准则与负例", 9.5, GREY, False)],
        fill=RED_L, line=None)
    footer(s, 2)


# ═════════════════════════════════════════════════════════════════════
# Slide 3 — 模型算法架构（训练 + 推理）
# ═════════════════════════════════════════════════════════════════════
def slide_model():
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "03", "模型算法架构：LoRA 多模型训练 + 多视角多采样投票推理",
           "训练：LLaMA-Factory LoRA SFT 三组适配器 ｜ 推理：Task1 MvE 四阶段（vLLM）+ Task2 类型专家投票（HF predict）")

    # ── 训练层 ──
    ty, th = 1.17, 1.9
    shape(s, 0.45, ty, 12.43, th, BG, None, radius=0.05)
    pill(s, 0.6, ty + 0.13, 1.05, 0.3, "训练 Train", NAVY, 10.5)
    text(s, 1.8, ty + 0.15, 11, 0.3,
         [("LLaMA-Factory · stage=sft · LoRA r32 / α64 / target=all · bf16 + Gradient Checkpointing + FlashAttention-2 · "
           "只训 response · 关闭 thinking", 9.5, GREY, False)])
    models = [
        (0.65, BLUE, "Qwen3.6-27B  +  LoRA", "MvE 多视角联合抽取器",
         "抽取器 SFT 数据 2,429 条\n实体抽取 / 4 视角联合 / 判别 / 修复"),
        (4.77, ORANGE, "Qwen3-32B  +  LoRA", "关系 / 描述专家",
         "关系专家 SFT 数据 8,768 条\n实体对 → has_relation + description"),
        (8.89, TEAL, "Qwen3.6-27B VLM  +  LoRA", "base → 3 个类型专家",
         "冻结 Vision Tower 与 Projector\nbase 适配器上续训类型专家"),
    ]
    for x, c, name, role, desc in models:
        shape(s, x, ty + 0.55, 3.95, 1.2, WHITE, c, 1.5, radius=0.06)
        shape(s, x, ty + 0.55, 0.08, 1.2, c, None, kind=MSO_SHAPE.RECTANGLE)
        text(s, x + 0.22, ty + 0.63, 3.6, 0.3, [[(name, 12, c, True)]])
        text(s, x + 0.22, ty + 0.92, 3.6, 0.25, [(role, 10, NAVY, True)])
        dl = desc.split("\n")
        text(s, x + 0.22, ty + 1.2, 3.65, 0.5, [(dl[0], 9, GREY, False), (dl[1], 9, GREY, False)])

    # ── 推理层 ──
    iy = 3.27
    pill(s, 0.45, iy, 1.25, 0.3, "推理 Inference", NAVY, 10.5)
    text(s, 7.6, iy + 0.03, 5.28, 0.3, [("27B bf16 权重 54GB · 单卡 A800 80GB · vLLM TP=1",
                                       9.5, MUTED, False)], align=PP_ALIGN.RIGHT)

    # Task1 lane
    l1y, l1h = 3.7, 1.72
    shape(s, 0.45, l1y, 12.43, l1h, BLUE_L, None, radius=0.05)
    text(s, 0.62, l1y + 0.1, 3, 0.3, [("Task1  MvE 文本抽取", 11.5, BLUE, True)])
    stages = [
        (0.62, 2.55, BLUE, "Stage 1  多视角抽取", ["27B 抽取器，4 视角 × 7 采样", "T=0.35，共 28 路候选", "高召回实体 + 粗关系"]),
        (3.42, 2.2, BLUE, "Stage 2  候选实体对", ["实体投票合并", "构造实体对 ≤100 对/篇", "过滤非文内实体"]),
        (5.87, 2.4, ORANGE, "Stage 3  专家复核", ["32B 专家，5 采样 T=0.3", "判断 has_relation", "生成 description"]),
        (8.52, 2.6, RED, "Stage 4  MvE 融合", ["关系投票 ≥2 票", "端点约束 + 描述约束 + 去重", "≤8 字短描述增强"]),
    ]
    sy, sh = l1y + 0.45, 1.12
    for x, w, c, title, lines in stages:
        box(s, x, sy, w, sh, [(title, 10.5, c, True)] + [(t, 9, GREY, False) for t in lines],
            fill=WHITE, line=c, lw=1.25, spacing=1.0)
    for x1, x2 in [(3.17, 3.42), (5.62, 5.87), (8.27, 8.52)]:
        arrow(s, x1 + 0.01, sy + sh / 2, x2 - 0.03, sy + sh / 2, BLUE, 1.75)
    box(s, 11.37, sy + 0.16, 1.36, 0.8, [("Task1 结果", 10, WHITE, True), ("200 篇", 9, WHITE, False)],
        fill=BLUE, line=None)
    arrow(s, 11.13, sy + sh / 2, 11.35, sy + sh / 2, BLUE, 1.75)

    # Task2 lane
    l2y, l2h = 5.55, 1.27
    shape(s, 0.45, l2y, 12.43, l2h, TEAL_L, None, radius=0.05)
    text(s, 0.62, l2y + 0.08, 3, 0.3, [("Task2  跨模态属性抽取", 11.5, TEAL, True)])
    t2 = [
        (0.62, 1.95, "类型路由", "按 type 选择专家 LoRA"),
        (2.77, 2.1, "多采样生成", "10 采样 T=0.35 top_p 0.85"),
        (5.07, 1.95, "词表吸附", "snap_to_vocab 对齐取值"),
        (7.22, 1.95, "组合过滤", "剔除未见 (要素, 特征) 对"),
        (9.37, 1.76, "阈值投票", "类型内投票，阈值网格搜索"),
    ]
    sy2, sh2 = l2y + 0.4, 0.75
    for x, w, a, b in t2:
        box(s, x, sy2, w, sh2, [(a, 10.5, TEAL, True), (b, 8.5, GREY, False)], fill=WHITE, line=TEAL, lw=1.25)
    for x1, x2 in [(2.57, 2.77), (4.87, 5.07), (7.02, 7.22), (9.17, 9.37)]:
        arrow(s, x1 + 0.01, sy2 + sh2 / 2, x2 - 0.03, sy2 + sh2 / 2, TEAL, 1.75)
    box(s, 11.37, sy2 - 0.02, 1.36, 0.79, [("Task2 结果", 10, WHITE, True), ("202 张", 9, WHITE, False)],
        fill=TEAL, line=None)
    arrow(s, 11.13, sy2 + sh2 / 2, 11.35, sy2 + sh2 / 2, TEAL, 1.75)

    # 训练层 → 推理层（适配器加载）
    arrow(s, 3.05, ty + 1.75, 3.05, sy - 0.02, BLUE, 1.25, dash=True)
    arrow(s, 7.05, ty + 1.75, 7.05, sy - 0.02, ORANGE, 1.25, dash=True)
    text(s, 3.15, 3.3, 2.0, 0.25, [("加载抽取器 LoRA", 8.5, BLUE, False)])
    text(s, 7.15, 3.3, 2.0, 0.25, [("加载专家 LoRA", 8.5, ORANGE, False)])
    text(s, 8.52, l1y + 0.12, 4.21, 0.3, [("vLLM 推理 · 可选 JSON 结构化约束解码", 9, MUTED, False)],
         align=PP_ALIGN.RIGHT)
    text(s, 5.0, l2y + 0.1, 7.73, 0.3,
         [("加载 VLM base + 类型专家 LoRA（来自训练层）· LLaMA-Factory HF predict", 9, MUTED, False)],
         align=PP_ALIGN.RIGHT)

    # 合并提交
    my = 6.92
    text(s, 0.45, my, 12.43, 0.24, [
        [("合并提交  ", 10, NAVY, True),
         ("Task1 + Task2 → submit.jsonl 402 行 → check_submission_package 一致性校验 → ", 9.5, GREY, False),
         ("B 榜 0.4946 · 三等奖", 10, RED, True)]])
    text(s, 0.45, my + 0.26, 12.43, 0.22, [
        [("方案演进  ", 9, MUTED, True),
         ("v1 Prompt 基线 → v2 Guideline 多任务 SFT → v3 关系对判别 + GRPO 探索 → v6/v7 MvE 双模型多视角投票（最终）",
          9, MUTED, False)]])


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("CCKS2026_训推架构_3页.pptx")
    slide_business()
    slide_data()
    slide_model()
    prs.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
