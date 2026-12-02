# -*- coding: utf-8 -*-
"""Generate the CCKS 2026 Travel project interview PPT (STAR framework)."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

# ── palette ───────────────────────────────────────────────────────────
NAVY = RGBColor(0x0F, 0x1E, 0x3D)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
CYAN = RGBColor(0x06, 0x9C, 0xB8)
ORANGE = RGBColor(0xE8, 0x7A, 0x1E)
GREEN = RGBColor(0x18, 0x8A, 0x5E)
RED = RGBColor(0xC2, 0x36, 0x2E)
GREY = RGBColor(0x5B, 0x66, 0x77)
LGREY = RGBColor(0xF1, 0xF4, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x1A, 0x1F, 0x2B)

CN = "微软雅黑"
MONO = "Consolas"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
W = 13.333


def blank():
    return prs.slides.add_slide(prs.slide_layouts[6])


def box(slide, l, t, w, h, fill=None, line=None, lw=1.0):
    from pptx.enum.shapes import MSO_SHAPE
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                               Inches(l), Inches(t), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = line
        s.line.width = Pt(lw)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def txt(slide, l, t, w, h, size=14, bold=False, color=DARK, font=CN,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, wrap=True):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = font
    return tf, r


def set_text(tf, lines, size=13, color=DARK, font=CN, bold=False,
             space=6, bullet=None, lh=None):
    """lines: list of str | (str, dict) with keys size/color/bold/font/indent."""
    tf.clear()
    for i, item in enumerate(lines):
        s, opt = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(opt.get("space", space))
        if opt.get("indent"):
            p.level = opt["indent"]
        if lh:
            p.line_spacing = lh
        r = p.add_run()
        pre = opt.get("bullet", bullet)
        r.text = (pre + " " + s) if pre else s
        r.font.size = Pt(opt.get("size", size))
        r.font.bold = opt.get("bold", bold)
        r.font.color.rgb = opt.get("color", color)
        r.font.name = opt.get("font", font)
    return tf


def header(slide, tag, title, sub=None):
    """Top bar: STAR tag chip + title."""
    box(slide, 0, 0, W, 0.06, fill=BLUE)
    if tag:
        c = box(slide, 0.55, 0.42, 1.5, 0.42, fill=BLUE)
        tf = c.text_frame
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = tag
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = WHITE
        r.font.name = CN
        tl = 2.25
    else:
        tl = 0.55
    txt(slide, tl, 0.40, 10.4, 0.5, size=25, bold=True, color=NAVY)[1].text = title
    if sub:
        txt(slide, tl + 0.03, 0.95, 10.4, 0.34, size=12.5, color=GREY)[1].text = sub


def code(slide, l, t, w, h, lines, size=10.5, fill=RGBColor(0x1B, 0x22, 0x33)):
    box(slide, l, t, w, h, fill=fill)
    tb = slide.shapes.add_textbox(Inches(l + 0.14), Inches(t + 0.1),
                                  Inches(w - 0.28), Inches(h - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(lines):
        s, col = (item, RGBColor(0xD8, 0xE2, 0xF0)) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(1.5)
        r = p.add_run()
        r.text = s
        r.font.size = Pt(size)
        r.font.name = MONO
        r.font.color.rgb = col
    return tf


def table(slide, l, t, w, rows, colw, fs=11.5, hfill=NAVY, rh=0.34):
    """rows[0] = header."""
    nr, nc = len(rows), len(rows[0])
    sh = slide.shapes.add_table(nr, nc, Inches(l), Inches(t), Inches(w),
                                Inches(rh * nr))
    tb = sh.table
    tb.first_row = True
    for j, cw in enumerate(colw):
        tb.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tb.rows[i].height = Inches(rh)
        for j, cell in enumerate(row):
            c = tb.cell(i, j)
            c.text = ""
            c.margin_left = Inches(0.09)
            c.margin_right = Inches(0.06)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = hfill if i == 0 else (
                WHITE if i % 2 else LGREY)
            p = c.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = str(cell)
            r.font.size = Pt(fs)
            r.font.name = CN
            r.font.bold = (i == 0)
            r.font.color.rgb = WHITE if i == 0 else DARK
    return tb


def chip(slide, l, t, w, h, text, fill, size=11.5, color=WHITE, bold=True):
    s = box(slide, l, t, w, h, fill=fill)
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = CN
    return s


def arrow(slide, l, t, w=0.34, h=0.3, color=BLUE):
    from pptx.enum.shapes import MSO_SHAPE
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(l), Inches(t),
                               Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def footer(slide, n):
    txt(slide, W - 1.0, 7.05, 0.6, 0.28, size=10, color=GREY,
        align=PP_ALIGN.RIGHT)[1].text = str(n)


# ═════════════════════════════════════════════════════════════════════
# 1 · COVER
# ═════════════════════════════════════════════════════════════════════
s = blank()
box(s, 0, 0, W, 7.5, fill=NAVY)
box(s, 0, 0, 0.16, 7.5, fill=BLUE)
txt(s, 1.0, 1.5, 11, 0.4, size=14, color=CYAN)[1].text = \
    "CCKS 2026 · 阿里天池评测 · 新华智云"
txt(s, 1.0, 2.05, 11.3, 1.0, size=40, bold=True, color=WHITE)[1].text = \
    "生成式信息抽取:跨模态文旅知识图谱构建"
tf, _ = txt(s, 1.0, 3.25, 11, 0.5, size=17, color=RGBColor(0xB9, 0xC7, 0xDE))
tf.paragraphs[0].runs[0].text = "实体抽取消歧 · 关系三元组抽取 · 跨模态属性抽取"

box(s, 1.0, 4.15, 4.6, 0.9, fill=RGBColor(0x1B, 0x2F, 0x55))
txt(s, 1.25, 4.34, 4.2, 0.6, size=15, bold=True, color=ORANGE)[1].text = \
    "排行榜第 3 名 · 综合 F1 0.4946"

items = [("角色", "核心算法与训练负责人"), ("周期", "2026.05 – 2026.07"),
         ("技术栈", "LLaMA-Factory · LoRA SFT · vLLM · Qwen3.6-27B / Qwen3-32B")]
y = 5.35
for k, v in items:
    txt(s, 1.0, y, 1.1, 0.3, size=12.5, bold=True, color=CYAN)[1].text = k
    txt(s, 2.1, y, 9.5, 0.3, size=12.5,
        color=RGBColor(0xD5, 0xDE, 0xEC))[1].text = v
    y += 0.42

# ═════════════════════════════════════════════════════════════════════
# 2 · STAR 总览
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, None, "项目全景 · STAR 概览", "一页看懂:什么场景 → 什么挑战 → 我做了什么 → 拿到什么结果")

cards = [
    ("S", "Situation 场景", BLUE,
     ["CCKS 2026 天池评测,文旅领域",
      "知识图谱构建",
      "双子任务:文本抽取 (0.6)",
      "+ 跨模态属性 (0.4)",
      "约束:≤70B 开源模型、禁 API、",
      "禁联网、禁外部标注"]),
    ("T", "Task 挑战", RED,
     ["① 标注仅 100 条/任务,",
      "   大模型直接微调必过拟合",
      "② 关系三元组三字段全匹配,",
      "   单模型 relation F1 仅 0.108",
      "③ 跨模态三类属性字段异构,",
      "   混训互相干扰"]),
    ("A", "Action 方法", CYAN,
     ["① MvE 双模型管线:",
      "   27B 多视角抽取 + 32B 关系专家",
      "② 微调数据工程:多形态扩增",
      "   + 三类难负样本 (70%)",
      "③ 两阶段投票 + 约束融合",
      "④ Task2 base+三型专家 LoRA"]),
    ("R", "Result 成果", GREEN,
     ["综合 F1 0.4946 · 排行榜第 3",
      "关系 F1 0.108 → 0.40 (训练回测)",
      "实体 F1 稳定 0.92",
      "100 条标注 → 2429 + 8768 条",
      "SFT 样本",
      "验证小样本下 SFT+LoRA 的上限"]),
]
x = 0.55
for tag, title, col, lines in cards:
    box(s, x, 1.5, 2.98, 4.9, fill=WHITE, line=RGBColor(0xD5, 0xDD, 0xE8))
    box(s, x, 1.5, 2.98, 0.07, fill=col)
    chip(s, x + 0.16, 1.72, 0.42, 0.42, tag, col, size=15)
    txt(s, x + 0.68, 1.80, 2.2, 0.3, size=13.5, bold=True, color=NAVY)[1].text = title
    tf = slide_tf = slide = None
    tb = prs.slides[-1].shapes.add_textbox(Inches(x + 0.16), Inches(2.35),
                                           Inches(2.68), Inches(3.9))
    tb.text_frame.word_wrap = True
    set_text(tb.text_frame, lines, size=11, space=3.5, lh=1.15)
    x += 3.08
footer(prs.slides[-1], 2)

# ═════════════════════════════════════════════════════════════════════
# 3 · S: 赛题与评分
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "S 场景", "赛题定义与评分机制",
       "两个子任务加权;Task1 权重更高,是主战场")

box(s, 0.55, 1.55, 5.9, 2.5, fill=WHITE, line=RGBColor(0xD5, 0xDD, 0xE8))
box(s, 0.55, 1.55, 5.9, 0.07, fill=BLUE)
txt(s, 0.78, 1.78, 5.4, 0.3, size=14.5, bold=True, color=BLUE)[1].text = \
    "Task1 · 文本信息抽取   权重 0.6"
tb = s.shapes.add_textbox(Inches(0.78), Inches(2.2), Inches(5.45), Inches(1.7))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "输入:一大段文旅文本",
    "① 实体抽取 + 消歧规范化 — 抽细粒度有效实体,过滤泛化词",
    "② 关系抽取 — 输出 (subject, description, object) 三元组",
    ("评分 = 实体 F1 × 0.6 + 关系 F1 × 0.4", {"bold": True, "color": BLUE}),
], size=11.5, space=5, bullet=None)

box(s, 6.85, 1.55, 5.9, 2.5, fill=WHITE, line=RGBColor(0xD5, 0xDD, 0xE8))
box(s, 6.85, 1.55, 5.9, 0.07, fill=CYAN)
txt(s, 7.08, 1.78, 5.4, 0.3, size=14.5, bold=True, color=CYAN)[1].text = \
    "Task2 · 跨模态属性抽取   权重 0.4"
tb = s.shapes.add_textbox(Inches(7.08), Inches(2.2), Inches(5.45), Inches(1.7))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "输入:文旅实体 + 关联图片",
    "按实体类型抽结构化属性,三类字段各不相同",
    "建筑 / 文物 / 自然景观 → type · style · visual_features",
    ("评分 = 属性精确匹配 Micro-F1", {"bold": True, "color": CYAN}),
], size=11.5, space=5)

chip(s, 0.55, 4.35, 12.2, 0.62,
     "综合得分 = Task1 F1 × 0.6  +  Task2 F1 × 0.4       "
     "→  最终 0.4946,排行榜第 3", NAVY, size=15)

txt(s, 0.55, 5.3, 3.0, 0.3, size=13.5, bold=True, color=NAVY)[1].text = "数据规模"
table(s, 0.55, 5.68, 5.9,
      [["数据集", "总量", "Task1", "Task2"],
       ["训练集", "200", "100", "100"],
       ["测试集 B", "402", "200", "202"]],
      [1.9, 1.3, 1.35, 1.35], fs=11, rh=0.32)

txt(s, 6.85, 5.3, 5.9, 0.3, size=13.5, bold=True, color=NAVY)[1].text = "竞赛硬约束"
tb = s.shapes.add_textbox(Inches(6.85), Inches(5.68), Inches(5.9), Inches(1.2))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "✓ 仅可用 ≤70B 开源模型,可做保留语义的数据增强",
    "✗ 禁止调用闭源模型 API / 商业大模型服务",
    "✗ 禁止互联网搜索、禁止引入外部知识与标注",
], size=11, space=4)
footer(s, 3)

# ═════════════════════════════════════════════════════════════════════
# 4 · T: 三大挑战
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "T 挑战", "三大核心挑战", "先把问题定义清楚,方法才有靶子")

data = [
    ("01", "小样本 × 大模型 → 必然过拟合", RED,
     "每个任务仅 100 条标注,而基座是 27B / 32B。参数量与数据量严重失衡,"
     "直接微调会把 100 条背下来,测试集即崩。",
     "关键矛盾:数据量不可增加(禁外部标注),只能从有限标注里榨信号"),
    ("02", "关系三元组三字段全匹配 → F1 仅 0.108", ORANGE,
     "一条关系需 (subject, description, object) 三字段同时命中。"
     "description 是自然语言,方向抽反或用词偏移即归零。",
     "实体 F1 已达 0.92,关系是唯一的主要失分点 → 优化重心"),
    ("03", "跨模态三类属性字段异构 → 混训串味", CYAN,
     "建筑有 architectural_style、景观是 landscape_style、文物又不同。"
     "字段体系不一致,单模型混训会互相干扰。",
     "需要分治,而非一个模型通吃"),
]
y = 1.55
for no, title, col, desc, insight in data:
    box(s, 0.55, y, 12.2, 1.62, fill=WHITE, line=RGBColor(0xD5, 0xDD, 0xE8))
    box(s, 0.55, y, 0.09, 1.62, fill=col)
    chip(s, 0.85, y + 0.28, 0.6, 0.6, no, col, size=17)
    txt(s, 1.66, y + 0.22, 10.7, 0.3, size=15, bold=True, color=NAVY)[1].text = title
    tb = s.shapes.add_textbox(Inches(1.66), Inches(y + 0.6), Inches(10.7), Inches(0.5))
    tb.text_frame.word_wrap = True
    set_text(tb.text_frame, [desc], size=11.5, color=GREY, space=2)
    box(s, 1.66, y + 1.14, 10.5, 0.34, fill=LGREY)
    txt(s, 1.82, y + 1.21, 10.2, 0.24, size=11, bold=True, color=col)[1].text = \
        "→ " + insight
    y += 1.78
footer(s, 4)

# ═════════════════════════════════════════════════════════════════════
# 5 · A: 总体方案
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "A 方法", "总体方案:全链路 SFT + LoRA,重心押在数据工程与多模型协同",
       "不上强化学习 —— 小样本下 SFT 的确定性更高,把预算花在数据构造与集成上")

box(s, 0.55, 1.6, 12.2, 2.05, fill=RGBColor(0xEC, 0xF2, 0xFC),
    line=RGBColor(0xC3, 0xD4, 0xF0))
txt(s, 0.78, 1.76, 11, 0.3, size=14, bold=True, color=BLUE)[1].text = \
    "Task1 · MvE 双模型流水线 (Multi-view Ensemble)"
stages = [
    ("Stage 1", "27B 多视角抽取", "4 视角 × 7 采样\n→ 28 份候选", BLUE),
    ("Stage 2", "候选实体对构建", "端点约束\n两两组合", GREY),
    ("Stage 3", "32B 关系专家复核", "has_relation + desc\n5 采样 T=0.3", CYAN),
    ("Stage 4", "投票 + 约束融合", "阈值≥2 · 端点\n描述约束", GREEN),
]
x = 0.85
for tag, name, det, col in stages:
    box(s, x, 2.16, 2.5, 1.32, fill=WHITE, line=col)
    chip(s, x + 0.12, 2.28, 0.95, 0.3, tag, col, size=10)
    txt(s, x + 0.12, 2.66, 2.3, 0.26, size=12, bold=True, color=NAVY)[1].text = name
    tb = s.shapes.add_textbox(Inches(x + 0.12), Inches(2.96), Inches(2.28), Inches(0.5))
    tb.text_frame.word_wrap = True
    set_text(tb.text_frame, det.split("\n"), size=10, color=GREY, space=1)
    if x < 10:
        arrow(s, x + 2.58, 2.68, 0.24, 0.26, col)
    x += 2.92

box(s, 0.55, 3.8, 12.2, 1.35, fill=RGBColor(0xEA, 0xF7, 0xF9),
    line=RGBColor(0xB8, 0xE0, 0xE7))
txt(s, 0.78, 3.95, 11, 0.3, size=14, bold=True, color=CYAN)[1].text = \
    "Task2 · 分型专家 LoRA + 词表吸附投票"
t2 = [("base LoRA", "全量数据打底", CYAN),
      ("三型专家 LoRA", "建筑 / 文物 / 景观分治", CYAN),
      ("snap_to_vocab", "生成值吸附合法词表", ORANGE),
      ("类型内投票", "10 采样 · 分类型调阈值", GREEN)]
x = 0.85
for name, det, col in t2:
    box(s, x, 4.35, 2.5, 0.66, fill=WHITE, line=col)
    txt(s, x + 0.14, 4.45, 2.3, 0.24, size=11.5, bold=True, color=NAVY)[1].text = name
    txt(s, x + 0.14, 4.71, 2.3, 0.22, size=9.5, color=GREY)[1].text = det
    if x < 10:
        arrow(s, x + 2.58, 4.53, 0.24, 0.26, col)
    x += 2.92

txt(s, 0.55, 5.42, 12, 0.3, size=13.5, bold=True, color=NAVY)[1].text = \
    "三大挑战 → 三个对策的映射关系"
table(s, 0.55, 5.8, 12.2,
      [["挑战", "对策", "机制"],
       ["① 小样本过拟合", "微调数据工程", "1 条 gold → 多形态扩增 + 70% 难负样本"],
       ["② 关系 F1 极低", "MvE 双模型 + 投票", "多视角治漏召回 · 专家治假关系 · 投票治方差"],
       ["③ 属性字段异构", "分型专家 LoRA", "base 打底 + 三类各训专家,词表吸附保精确匹配"]],
      [2.6, 2.9, 6.7], fs=11, rh=0.33)
footer(s, 5)

# ═════════════════════════════════════════════════════════════════════
# 6 · A: 四视角 instruction 讲解
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "A 方法", "核心设计一:四视角 Instruction (Multi-view)",
       "同一份标注 · 四种输出结构 → 激活模型不同的抽取路径,A 视角漏的 B 视角补回")

box(s, 0.55, 1.5, 12.2, 0.78, fill=LGREY, line=RGBColor(0xD5, 0xDD, 0xE8))
txt(s, 0.75, 1.60, 2.2, 0.24, size=11.5, bold=True, color=NAVY)[1].text = \
    "共享标注准则(四视角一致)"
tb = s.shapes.add_textbox(Inches(0.75), Inches(1.86), Inches(11.8), Inches(0.36))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "抽:景区景点/历史事件/非遗技艺/建筑文物…   "
    "过滤:泛化类别词(传统美食)、>20字描述句、主观抽象词(文化底蕴)   "
    "限:实体≤25字、关系须有文本依据、description 为简洁谓词短语"],
    size=10, color=GREY, space=0)

views = [
    ("① standard", BLUE, "基准视角:关系平铺为数组",
     '同时抽取细粒度有效实体和实体关系三元组',
     '{"entities":[...],"relations":[{"subject","description","object"}]}',
     "最直白的问法,作为基准召回"),
    ("② triples", GREY, "去键名:靠位置定角色",
     '三元组数组每项严格按 [subject, description, object] 顺序输出',
     '{"entities":[...],"triples":[["subject","description","object"]]}',
     "去掉字段名提示,逼模型用位置锁定主宾方向"),
    ("③ subject_groups", CYAN, "按主语聚合:一主多关系",
     '按 subject 对关系分组,每个 subject 下列出 description 与 object',
     '{"entities":[...],"relation_groups":[{"subject","items":[...]}]}',
     "治「一个实体挂多条关系时漏抽」"),
    ("④ object_groups", ORANGE, "按宾语反向:多主一宾",
     '按 object 反向组织关系,每个 object 下列出对应 subject 与 description',
     '{"entities":[...],"object_relations":[{"object","items":[...]}]}',
     "治「多个主语指向同一宾语时漏抽」"),
]
y = 2.42
for name, col, role, ins, fmt, why in views:
    box(s, 0.55, y, 12.2, 1.06, fill=WHITE, line=RGBColor(0xD9, 0xE0, 0xEA))
    box(s, 0.55, y, 0.08, 1.06, fill=col)
    txt(s, 0.78, y + 0.11, 2.3, 0.26, size=12.5, bold=True, color=col)[1].text = name
    txt(s, 0.78, y + 0.4, 2.3, 0.24, size=10, color=GREY)[1].text = role
    txt(s, 0.78, y + 0.68, 2.4, 0.26, size=9.5, bold=True, color=GREEN)[1].text = why
    txt(s, 3.3, y + 0.1, 9.2, 0.24, size=9.5, bold=True, color=NAVY)[1].text = \
        "instruction 任务说明"
    tb = s.shapes.add_textbox(Inches(3.3), Inches(y + 0.32), Inches(9.25), Inches(0.26))
    tb.text_frame.word_wrap = True
    set_text(tb.text_frame, ["「" + ins + "」"], size=10, color=DARK, space=0)
    code(s, 3.3, y + 0.62, 9.25, 0.34, [fmt], size=8.5)
    y += 1.16
footer(s, 6)

# ═════════════════════════════════════════════════════════════════════
# 7 · A: 四视角实例(金叶子)
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "A 方法", "四视角实例:同一份标注的四种表达",
       "训练样本 p_99「南宋金叶子」· 语义完全等价,组织方式不同")

box(s, 0.55, 1.48, 12.2, 1.16, fill=LGREY, line=RGBColor(0xD5, 0xDD, 0xE8))
txt(s, 0.75, 1.57, 11.8, 0.24, size=11, bold=True, color=NAVY)[1].text = \
    "原文(节选)"
tb = s.shapes.add_textbox(Inches(0.75), Inches(1.79), Inches(11.8), Inches(0.3))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "「…此器物上铁线巷是南宋时杭州一巷名,为金银交引铺所在地名…"
    "金叶子和金铤、金牌一样,是南宋黄金货币家族中的一员…当时京城临安有一百多家金银铺…」"],
    size=10.5, color=DARK, space=0)
txt(s, 0.75, 2.16, 11.8, 0.24, size=10, bold=True, color=RED)[1].text = \
    "难点:① 铁线巷 一主挂两条关系   ② 金叶子/金铤/金牌 三主指向同一宾语(强干扰)   " \
    "③ 杭州↔临安 同指消歧   ④ description 须字面一致"

gold = [
    "铁线巷 → 是南宋时期杭州的一处巷名 → 杭州",
    "铁线巷 → 是南宋时期金银交引铺的所在地 → 金银交引铺",
    "金叶子 / 金铤 / 金牌 → 是南宋黄金货币的种类之一 → 南宋黄金货币",
]
box(s, 0.55, 2.76, 12.2, 0.62, fill=RGBColor(0xE7, 0xF5, 0xEE),
    line=RGBColor(0xB4, 0xDF, 0xC9))
txt(s, 0.75, 2.84, 1.5, 0.22, size=10, bold=True, color=GREEN)[1].text = "gold 关系"
tb = s.shapes.add_textbox(Inches(2.0), Inches(2.83), Inches(10.5), Inches(0.5))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, gold, size=9.5, color=DARK, space=0.5)

ex = [
    ("① standard", BLUE, [
        '"relations":[',
        '  {"subject":"铁线巷","description":"是南宋时期杭州的一处巷名",',
        '   "object":"杭州"},',
        '  {"subject":"金叶子","description":"是…种类之一",',
        '   "object":"南宋黄金货币"}, …]'],
     "逐条平铺,列到第 2 条易停 → 漏召回"),
    ("② triples", GREY, [
        '"triples":[',
        '  ["铁线巷","是南宋时期杭州的一处巷名","杭州"],',
        '  ["金叶子","是…种类之一","南宋黄金货币"],',
        '  ["金铤","是…种类之一","南宋黄金货币"], …]'],
     "位置即角色,强化主宾方向约束"),
    ("③ subject_groups", CYAN, [
        '"relation_groups":[{"subject":"铁线巷","items":[',
        '   {"description":"是…巷名","object":"杭州"},',
        '   {"description":"是…所在地","object":"金银交引铺"}]},',
        ' {"subject":"金叶子","items":[…]} ]'],
     "★ 锁定铁线巷 → 两条关系一次列全"),
    ("④ object_groups", ORANGE, [
        '"object_relations":[{"object":"南宋黄金货币","items":[',
        '   {"subject":"金叶子","description":"是…种类之一"},',
        '   {"subject":"金铤",  "description":"是…种类之一"},',
        '   {"subject":"金牌",  "description":"是…种类之一"}]} ]'],
     "★ 锁定宾语反查 → 三条同构关系一次全召回"),
]
x, y = 0.55, 3.56
for i, (name, col, lines, note) in enumerate(ex):
    cx = x + (i % 2) * 6.15
    cy = y + (i // 2) * 1.78
    box(s, cx, cy, 6.05, 1.68, fill=WHITE, line=col)
    chip(s, cx + 0.12, cy + 0.1, 1.75, 0.3, name, col, size=10.5)
    code(s, cx + 0.12, cy + 0.46, 5.8, 0.78, lines, size=8)
    txt(s, cx + 0.12, cy + 1.32, 5.8, 0.26, size=10, bold=True,
        color=GREEN if "★" in note else GREY)[1].text = note
footer(s, 7)

# ═════════════════════════════════════════════════════════════════════
# 8 · A: 数据工程总览 100 → 2429 / 8768
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "A 方法", "核心设计二:微调数据工程 —— 从 100 条标注榨出 11197 条训练信号",
       "对抗小样本过拟合的关键:不堆数据,而是把每条 gold 重构成多种任务形态")

chip(s, 0.55, 1.5, 2.5, 0.8, "100 条\n原始 gold 标注", GREY, size=13)
arrow(s, 3.25, 1.75, 0.4, 0.3, BLUE)
box(s, 3.85, 1.5, 4.3, 0.8, fill=WHITE, line=BLUE)
txt(s, 4.05, 1.62, 4.0, 0.26, size=13, bold=True, color=BLUE)[1].text = \
    "27B 抽取器 SFT"
txt(s, 4.05, 1.92, 4.0, 0.3, size=17, bold=True, color=NAVY)[1].text = \
    "2429 条  (≈24×)"
box(s, 8.45, 1.5, 4.3, 0.8, fill=WHITE, line=CYAN)
txt(s, 8.65, 1.62, 4.0, 0.26, size=13, bold=True, color=CYAN)[1].text = \
    "32B 关系专家 SFT"
txt(s, 8.65, 1.92, 4.0, 0.3, size=17, bold=True, color=NAVY)[1].text = \
    "8768 条  (≈60×)"

txt(s, 0.55, 2.52, 6, 0.3, size=14, bold=True, color=BLUE)[1].text = \
    "① 27B 抽取器:一条 gold → 5 类任务形态 ≈ 24 条"
rows = [["任务形态", "条数", "作用"],
        ["纯实体抽取", "1", "基础 NER 能力"],
        ["多视角联合抽取", "4", "四视角各一条,学会 4 种组织方式"],
        ["实体判别 judge", "2", "gold 掺入泛化词负例,学「该留/该扔」"],
        ["实体修复 repair", "3", "给随机删+掺噪的脏列表,学纠错"],
        ["段落切分增强", "~14", "长文按句切段,局部再造抽取+四视角样本"]]
table(s, 0.55, 2.9, 6.05, rows, [2.0, 0.72, 3.33], fs=10, rh=0.315)

txt(s, 7.0, 2.52, 6, 0.3, size=14, bold=True, color=CYAN)[1].text = \
    "② 32B 关系专家:把「抽关系」重构成「逐对判断题」"
box(s, 7.0, 2.9, 5.75, 1.9, fill=WHITE, line=RGBColor(0xD5, 0xDD, 0xE8))
tb = s.shapes.add_textbox(Inches(7.2), Inches(3.0), Inches(5.4), Inches(1.75))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    ("输入:文本 + 一个候选实体对", {"bold": True, "size": 11}),
    ("输出:has_relation(真/假) + description + evidence", {"bold": True, "size": 11}),
    ("", {"size": 4}),
    ("正样本:每条 gold 关系 → 1 条  (15 条/篇)", {"size": 10.5, "color": GREEN}),
    ("负样本:neg_per_positive = 3  → 约 45 条/篇", {"size": 10.5, "color": RED}),
    ("其中 hard_neg_ratio = 0.7,即七成为难负样本", {"size": 10.5, "color": RED, "bold": True}),
    ("", {"size": 4}),
    ("→ 一条 gold ≈ 15 正 + 45 负 = 60 条判别样本", {"size": 11, "bold": True, "color": NAVY}),
], size=11, space=3)

box(s, 0.55, 4.95, 12.2, 1.05, fill=RGBColor(0xFD, 0xF1, 0xE6),
    line=RGBColor(0xF0, 0xC9, 0x9C))
txt(s, 0.78, 5.06, 11.8, 0.26, size=12.5, bold=True, color=ORANGE)[1].text = \
    "为什么这是对抗过拟合的关键"
tb = s.shapes.add_textbox(Inches(0.78), Inches(5.34), Inches(11.8), Inches(0.6))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "同一份知识被从「抽取 / 判别 / 纠错 / 局部」多个角度反复学 → 模型学到的是任务能力,而非记住这 100 条;",
    "关系任务从「生成」降维成「判别 + 生成描述」→ 监督信号更密集、更可学,且难负样本迫使模型学判断逻辑。"],
    size=10.5, color=DARK, space=2)

txt(s, 0.55, 6.18, 12, 0.28, size=11.5, bold=True, color=NAVY)[1].text = \
    "训练 / 验证划分"
tb = s.shapes.add_textbox(Inches(0.55), Inches(6.46), Inches(12.2), Inches(0.5))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "val_size = 0,eval_strategy = no —— 100 条标注不再切验证集(切出去训练更不够);"
    "改用「训练集全量回测 + 线上榜单」双轨评估,回测用于开发期判断管线方向,线上榜单作为唯一泛化依据。"],
    size=10.5, color=GREY, space=0)
footer(s, 8)

# ═════════════════════════════════════════════════════════════════════
# 9 · A: 难负样本挖掘(核心亮点)
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "A 方法", "核心设计三:难负样本挖掘 (hard_neg_ratio = 0.7)",
       "随机负样本模型闭眼可判 → 学不到东西;必须构造「看起来极像真关系」的干扰对")

box(s, 0.55, 1.5, 12.2, 0.66, fill=RGBColor(0xE7, 0xF5, 0xEE),
    line=RGBColor(0xB4, 0xDF, 0xC9))
txt(s, 0.75, 1.58, 2.0, 0.24, size=11, bold=True, color=GREEN)[1].text = \
    "正样本 (gold)"
code(s, 2.55, 1.58, 9.95, 0.5, [
    ('实体对:(铁线巷, 杭州)   →   {"has_relation": true, '
     '"description":"是南宋时期杭州的一处巷名"}', RGBColor(0x9E, 0xE8, 0xC0))],
    size=9.5, fill=RGBColor(0x14, 0x2B, 0x22))

negs = [
    ("难负 ①  反向 gold", RED,
     "(杭州, 铁线巷)  →  has_relation: false",
     "把正确关系的主宾颠倒作为负例",
     "★ 学会方向性 —— 直接治「主宾抽反」这一类失分"),
    ("难负 ②  端点共享干扰", ORANGE,
     "(金银交引铺, 南宋黄金货币)  →  false",
     "保留一个真端点,另一端换成文中其它真实体",
     "★ 学会分辨 —— 治「张冠李戴」,两者字面极像"),
    ("难负 ③  同句共现", RGBColor(0xB8, 0x6A, 0x0F),
     "(陈二郎, 临安)  →  has_relation: false",
     "同一句/段共同出现但实际无关系的实体对",
     "★ 打破「共现 = 有关系」的错误先验"),
    ("易负 ④  随机跨对 (30%)", GREY,
     "(金牌, 足金)  →  has_relation: false",
     "随机组合的实体对,保留少量作为基础负例",
     "提供基础判别信号,占比刻意压低到三成"),
]
y = 2.32
for name, col, pair, how, why in negs:
    box(s, 0.55, y, 12.2, 0.95, fill=WHITE, line=RGBColor(0xD9, 0xE0, 0xEA))
    box(s, 0.55, y, 0.08, 0.95, fill=col)
    txt(s, 0.78, y + 0.14, 2.75, 0.26, size=12.5, bold=True, color=col)[1].text = name
    txt(s, 0.78, y + 0.46, 2.85, 0.36, size=9.5, color=GREY)[1].text = how
    code(s, 3.62, y + 0.16, 4.3, 0.32, [pair], size=8.5)
    txt(s, 8.15, y + 0.2, 4.4, 0.5, size=10.5, bold=True,
        color=GREEN if "★" in why else GREY)[1].text = why
    y += 1.03

box(s, 0.55, 6.5, 12.2, 0.68, fill=RGBColor(0xEC, 0xF2, 0xFC),
    line=RGBColor(0xC3, 0xD4, 0xF0))
tb = s.shapes.add_textbox(Inches(0.78), Inches(6.6), Inches(11.8), Inches(0.5))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    ("设计动机:", {"bold": True, "size": 11, "color": BLUE}),
], size=11, space=0)
txt(s, 2.0, 6.6, 10.6, 0.5, size=10.5, color=DARK)[1].text = \
    "三类难负样本分别对应关系抽取的三种典型错误(方向错、端点错、共现误判)。" \
    "按 7:3 与随机负例交错注入,让模型学「判断逻辑」而非记忆答案 —— 这是 relation F1 提升最大的单一来源。"
footer(s, 9)

# ═════════════════════════════════════════════════════════════════════
# 10 · A: 关系专家 instruction 实例
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "A 方法", "Instruction Prompt 实例:32B 关系专家(判别 + 生成)",
       "把开放式「生成关系」降维为「给定实体对做判断」→ 监督更密集、输出更可控")

txt(s, 0.55, 1.48, 6, 0.28, size=13.5, bold=True, color=GREEN)[1].text = \
    "正样本训练示例"
code(s, 0.55, 1.8, 6.05, 2.45, [
    ("### instruction", CYAN),
    "判断给定实体对在文本中是否存在关系。",
    "若存在,输出简洁谓词短语作为 description,",
    "并给出文本依据 evidence;不存在则 description 为空。",
    "",
    ("### input", CYAN),
    "文本:…此器物上铁线巷是南宋时杭州一巷名,",
    "      为金银交引铺所在地名…",
    "实体对:subject=铁线巷  object=杭州",
    "",
    ("### output", ORANGE),
    ('{"has_relation": true,', RGBColor(0x9E, 0xE8, 0xC0)),
    (' "description": "是南宋时期杭州的一处巷名",', RGBColor(0x9E, 0xE8, 0xC0)),
    (' "evidence": "铁线巷是南宋时杭州一巷名"}', RGBColor(0x9E, 0xE8, 0xC0)),
], size=9.5)

txt(s, 7.0, 1.48, 6, 0.28, size=13.5, bold=True, color=RED)[1].text = \
    "难负样本训练示例(反向 gold)"
code(s, 7.0, 1.8, 5.75, 2.45, [
    ("### instruction", CYAN),
    "(同上,instruction 完全一致)",
    "",
    ("### input", CYAN),
    "文本:…此器物上铁线巷是南宋时杭州一巷名…",
    "实体对:subject=杭州  object=铁线巷",
    ("        ↑ 方向被刻意颠倒", RGBColor(0xFF, 0xA8, 0x9E)),
    "",
    ("### output", ORANGE),
    ('{"has_relation": false,', RGBColor(0xFF, 0xA8, 0x9E)),
    (' "description": "",', RGBColor(0xFF, 0xA8, 0x9E)),
    (' "evidence": "铁线巷是南宋时杭州一巷名"}', RGBColor(0xFF, 0xA8, 0x9E)),
], size=9.5)

txt(s, 0.55, 4.45, 12, 0.28, size=13.5, bold=True, color=NAVY)[1].text = \
    "27B 抽取器 instruction 结构(三段式拼接)"
seg = [("① 任务说明", "视角特有", BLUE, "请从给定文本中同时抽取细粒度有效实体和实体关系三元组"),
       ("② 标注准则", "四视角共享", GREY, "抽景点/事件/非遗… · 过滤泛化词与>20字描述句 · 实体≤25字"),
       ("③ 输出格式", "视角特有", ORANGE, '{"entities":[...],"relations":[{"subject","description","object"}]}')]
y = 4.8
for a, b, col, c in seg:
    box(s, 0.55, y, 12.2, 0.5, fill=WHITE, line=RGBColor(0xD9, 0xE0, 0xEA))
    chip(s, 0.65, y + 0.08, 1.35, 0.34, a, col, size=10)
    txt(s, 2.12, y + 0.14, 1.3, 0.24, size=9.5, bold=True, color=col)[1].text = b
    txt(s, 3.5, y + 0.13, 9.1, 0.26, size=10, color=DARK,
        font=MONO if a.startswith("③") else CN)[1].text = c
    y += 0.58

box(s, 0.55, 6.6, 12.2, 0.56, fill=LGREY)
txt(s, 0.78, 6.72, 11.8, 0.3, size=10.5, bold=True, color=NAVY)[1].text = \
    "关键工程细节:build_view_instruction() 被 SFT 数据构造与 vLLM 推理共同调用 " \
    "→ 训练与推理 instruction 严格一致,杜绝 train/infer 不对齐"
footer(s, 10)

# ═════════════════════════════════════════════════════════════════════
# 11 · A: 两阶段投票
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "A 方法", "核心设计四:两阶段投票 —— 先广召回,后严过滤",
       "所有统计先做 normalize(去空格 / 全角转半角),投票统计语义而非字面噪声")

box(s, 0.55, 1.5, 6.05, 2.55, fill=WHITE, line=BLUE)
box(s, 0.55, 1.5, 6.05, 0.07, fill=BLUE)
chip(s, 0.72, 1.68, 1.5, 0.32, "阶段一", BLUE, size=10.5)
txt(s, 2.35, 1.72, 4.1, 0.26, size=13, bold=True, color=NAVY)[1].text = \
    "27B 四视角投票 · 重召回"
code(s, 0.72, 2.1, 5.7, 0.96, [
    "# 实体:阈值 = ceil(视角数 / 2) = 2",
    "entity_threshold = ceil(n_views / 2)",
    "entities = [e for e, c in ent_votes.items()",
    "            if c >= entity_threshold]",
    "# 关系:rel_threshold = 1 (先放宽,重召回)",
], size=8.5)
tb = s.shapes.add_textbox(Inches(0.72), Inches(3.18), Inches(5.7), Inches(0.8))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    ('例:"金叶子" 4 视角全命中(票=4)→ 保留', {"color": GREEN}),
    ('    幻觉实体 "金库" 仅 1 视角(票=1)→ 淘汰', {"color": RED}),
    "关系层先低阈值捞全候选,严格过滤交给阶段二",
], size=10, space=3)

box(s, 6.9, 1.5, 5.85, 2.55, fill=WHITE, line=CYAN)
box(s, 6.9, 1.5, 5.85, 0.07, fill=CYAN)
chip(s, 7.07, 1.68, 1.5, 0.32, "阶段二", CYAN, size=10.5)
txt(s, 8.7, 1.72, 4.0, 0.26, size=13, bold=True, color=NAVY)[1].text = \
    "32B 专家多采样投票 · 重精度"
code(s, 7.07, 2.1, 5.5, 0.96, [
    "for run in 5_samples:            # REL_SAMPLES=5",
    "  if not parsed['has_relation']: continue",
    "  if is_bad_description(desc):   continue",
    "  rel_votes[doc][(subj,obj)][desc] += 1",
    "# 仅「判真 + 描述合格」才计票",
], size=8.5)
tb = s.shapes.add_textbox(Inches(7.07), Inches(3.18), Inches(5.5), Inches(0.8))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    ("例:(铁线巷, 杭州) 5 次采样 → 3 票同一描述", {"color": GREEN}),
    ("    反向 (杭州, 铁线巷) 专家多判 false → 票不足", {"color": RED}),
    "难负样本训出的判别力在此处生效",
], size=10, space=3)

txt(s, 0.55, 4.22, 12, 0.28, size=13.5, bold=True, color=NAVY)[1].text = \
    "阶段二定稿:三重过滤 (task1_mve_final_vote.py)"
flt = [("① 端点约束", "subject / object 必须都在最终实体集合内",
        "drop_endpoint_not_in_entities", GREEN),
       ("② 描述择优", "同一实体对多描述并存 → 取票数最高;平票取更短者",
        "sorted(key=(-count, len(desc)))", ORANGE),
       ("③ 投票阈值", "最高票必须 ≥ RELATION_VOTE_THRESHOLD = 2",
        "drop_below_threshold", BLUE)]
y = 4.58
for a, b, c, col in flt:
    box(s, 0.55, y, 12.2, 0.52, fill=WHITE, line=RGBColor(0xD9, 0xE0, 0xEA))
    box(s, 0.55, y, 0.08, 0.52, fill=col)
    txt(s, 0.78, y + 0.14, 1.6, 0.26, size=11.5, bold=True, color=col)[1].text = a
    txt(s, 2.5, y + 0.14, 6.0, 0.26, size=10.5, color=DARK)[1].text = b
    txt(s, 8.7, y + 0.15, 3.9, 0.24, size=9.5, color=GREY, font=MONO)[1].text = c
    y += 0.6

box(s, 0.55, 6.42, 12.2, 0.72, fill=RGBColor(0xFD, 0xF1, 0xE6),
    line=RGBColor(0xF0, 0xC9, 0x9C))
txt(s, 0.78, 6.52, 11.8, 0.26, size=11.5, bold=True, color=ORANGE)[1].text = \
    "补充:短描述增强 + 结构化受限解码"
tb = s.shapes.add_textbox(Inches(0.78), Inches(6.78), Inches(11.8), Inches(0.3))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "① 额外提取长度 ≤8 字的短关系描述补入结果 —— 短谓词更易与 gold 精确匹配,B 榜迁移更稳;"
    "② vLLM guided_json 按视角 schema 受限解码,杜绝 JSON 半途损坏导致整条丢分。"],
    size=10, color=DARK, space=0)
footer(s, 11)

# ═════════════════════════════════════════════════════════════════════
# 12 · A: Task2 跨模态
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "A 方法", "Task2 跨模态属性抽取:分型专家 LoRA + 词表吸附投票",
       "Qwen3.6-27B (VLM) LoRA · 三类字段异构 → 分治;精确匹配 → 词表吸附")

txt(s, 0.55, 1.45, 12, 0.26, size=12.5, bold=True, color=NAVY)[1].text = \
    "① 分型训练:base 打底 + 三类专家(解决字段异构)"
chip(s, 0.55, 1.78, 2.6, 0.62, "base LoRA\n全量 Task2 数据", CYAN, size=10.5)
arrow(s, 3.3, 1.95, 0.3, 0.28, CYAN)
for i, (t, f) in enumerate([("architectural_spot", "type+style+visual"),
                            ("artifacts", "type+visual"),
                            ("landscape", "type+style+visual")]):
    bx = 3.75 + i * 3.05
    box(s, bx, 1.78, 2.9, 0.62, fill=WHITE, line=CYAN)
    txt(s, bx + 0.12, 1.86, 2.7, 0.24, size=10.5, bold=True, color=NAVY)[1].text = t
    txt(s, bx + 0.12, 2.12, 2.7, 0.22, size=9, color=GREY, font=MONO)[1].text = f

txt(s, 0.55, 2.56, 6, 0.26, size=12.5, bold=True, color=ORANGE)[1].text = \
    "② snap_to_vocab 词表吸附(解决精确匹配)"
code(s, 0.55, 2.88, 6.05, 1.28, [
    "1. 归一化后完全命中 → 用词表规范写法",
    "2. 未命中 → 包含匹配(互为子串),",
    "   在命中项中选长度最接近输入的那个",
    "3. 全不匹配 → 丢弃(宁缺勿错)",
    "",
    ('例:"江南私家园林" ⊃ "私家园林" → 吸附成 "私家园林"',
     RGBColor(0xF5, 0xC2, 0x7A)),
], size=9)
txt(s, 0.55, 4.24, 6.05, 0.5, size=10, color=GREY)[1].text = \
    "词表由训练集统计得到(task2_label_vocab.json),按实体类型组织。" \
    "救回「语义对但字面偏」的输出,直接提升精确匹配率。"

txt(s, 7.0, 2.56, 6, 0.26, size=12.5, bold=True, color=GREEN)[1].text = \
    "③ 类型内投票:单选 / 多选分别处理"
code(s, 7.0, 2.88, 5.75, 1.28, [
    "# 每实体每类采样 10 次,先 snap 再投票",
    "if 单选字段 (type / style):",
    "    对整个 (name, sub) 元组做多数投票",
    "else 多选字段 (visual_features):",
    "    每个 (name,sub) 独立计票,",
    "    count >= threshold 的全部保留",
], size=9)
txt(s, 7.0, 4.24, 5.75, 0.5, size=10, color=GREY)[1].text = \
    "单选取多数(如 {园林建筑,私家园林} 6/10 胜出);" \
    "多选可同时输出攒尖顶、砖墙等多个视觉特征。"

txt(s, 0.55, 4.85, 12, 0.28, size=12.5, bold=True, color=NAVY)[1].text = \
    "④ 投票阈值 grid 搜索(分类型单独调优)"
table(s, 0.55, 5.18, 6.05,
      [["类型", "最优阈值", "说明"],
       ["architectural_spot", "2", "视觉特征丰富,低阈值保召回"],
       ["artifacts", "5", "需高共识,严格过滤"],
       ["landscape", "2", "同建筑,低阈值保召回"]],
      [2.35, 1.2, 2.5], fs=10, rh=0.32)

box(s, 7.0, 5.18, 5.75, 1.28, fill=RGBColor(0xEA, 0xF7, 0xF9),
    line=RGBColor(0xB8, 0xE0, 0xE7))
txt(s, 7.2, 5.28, 5.4, 0.26, size=11.5, bold=True, color=CYAN)[1].text = \
    "工程细节"
tb = s.shapes.add_textbox(Inches(7.2), Inches(5.55), Inches(5.4), Inches(0.85))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "· 图片本地 media_cache(302 张),避免复现时重下载导致结果漂移",
    "· 推理走 LLaMA-Factory HF predict,与 Task1 的 vLLM 环境隔离",
    "· Task2 最终稳定在 F1 ≈ 0.55",
], size=9.5, space=2)

box(s, 0.55, 6.6, 12.2, 0.56, fill=LGREY)
txt(s, 0.78, 6.72, 11.8, 0.3, size=10, color=GREY)[1].text = \
    "主动取舍说明:词表源自训练集统计,属封闭词表策略 —— 用「牺牲未见新值」换「精确匹配率」," \
    "在本赛题评分口径下是正收益,但确实是泛化上的已知取舍。"
footer(s, 12)

# ═════════════════════════════════════════════════════════════════════
# 13 · 技术栈 + 训练参数
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "A 方法", "技术栈与训练参数", "全部为真实提交配置,可直接复现")

txt(s, 0.55, 1.45, 6, 0.28, size=13, bold=True, color=NAVY)[1].text = "技术栈"
stack = [["层次", "选型"],
         ["基座模型", "Qwen3.6-27B (VLM) · Qwen3-32B  (均 <70B,合规)"],
         ["微调框架", "LLaMA-Factory,LoRA SFT only(拒绝非 sft 配置)"],
         ["微调方式", "LoRA(冻结基座,仅训低秩增量)"],
         ["Task1 推理", "vLLM + guided_json 结构化受限解码"],
         ["Task2 推理", "LLaMA-Factory HF predict"],
         ["硬件", "2 × NVIDIA A800 80GB"],
         ["环境隔离", "train py3.11.14 / infer py3.12.13 双环境"]]
table(s, 0.55, 1.78, 6.05, stack, [1.5, 4.55], fs=10, rh=0.315)

txt(s, 7.0, 1.45, 6, 0.28, size=13, bold=True, color=NAVY)[1].text = \
    "LoRA SFT 超参(Task1 双模型)"
hp = [["参数", "27B 抽取器", "32B 关系专家"],
      ["finetuning_type", "lora", "lora"],
      ["lora_target", "all(全线性层)", "all"],
      ["lora_rank / alpha", "32 / 64", "32 / 64"],
      ["lora_dropout", "0.05", "0.05"],
      ["num_train_epochs", "2.0", "2.0"],
      ["batch × grad_accum", "1 × 8", "1 × 8"],
      ["lr_scheduler", "cosine, warmup 0.05", "同"],
      ["cutoff_len", "2048", "按需配置"],
      ["template", "qwen3_5_nothink", "qwen3_nothink"],
      ["enable_thinking", "false", "false"],
      ["精度 / 显存", "bf16 + grad_checkpointing", "同"],
      ["val_size / eval", "0 / no", "0 / no"]]
table(s, 7.0, 1.78, 5.75, hp, [1.85, 2.1, 1.8], fs=9, rh=0.29)

txt(s, 0.55, 4.5, 6, 0.28, size=13, bold=True, color=NAVY)[1].text = \
    "推理超参(B 榜最终配置)"
inf = [["参数", "值", "含义"],
       ["STAGE1_SAMPLES", "7", "27B 每视角采样次数(×4 视角=28)"],
       ["REL_SAMPLES", "5", "32B 关系专家采样次数"],
       ["REL_TEMPERATURE", "0.3", "专家采样温度,低温保稳定"],
       ["RELATION_VOTE_THRESHOLD", "2", "关系最终投票阈值"],
       ["RESTRICT_DECODE", "1", "启用 guided_json 受限解码"],
       ["Task2 采样 / 阈值", "10 / grid", "arch=2 · art=5 · land=2"]]
table(s, 0.55, 4.83, 6.05, inf, [2.15, 0.85, 3.05], fs=9, rh=0.3)

box(s, 7.0, 4.83, 5.75, 2.1, fill=RGBColor(0xEC, 0xF2, 0xFC),
    line=RGBColor(0xC3, 0xD4, 0xF0))
txt(s, 7.22, 4.95, 5.4, 0.26, size=12, bold=True, color=BLUE)[1].text = \
    "关键参数选择理由"
tb = s.shapes.add_textbox(Inches(7.22), Inches(5.25), Inches(5.4), Inches(1.6))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    ("只训 LoRA 不训全参:", {"bold": True, "size": 10}),
    "100 条数据全参微调必过拟合;LoRA 仅更新 rank=32 低秩增量,参数量小、天然正则。",
    ("alpha = 2 × rank:", {"bold": True, "size": 10}),
    "缩放比 64/32,LoRA 常用稳定配置。",
    ("关思维链 (enable_thinking=false):", {"bold": True, "size": 10}),
    "抽取任务要稳定结构化输出,不需长推理,关掉更可控且省 token。",
    ("epochs = 2:", {"bold": True, "size": 10}),
    "小数据下多轮易记忆,2 轮在拟合与泛化间取平衡。",
], size=9.5, space=1.5)
footer(s, 13)

# ═════════════════════════════════════════════════════════════════════
# 14 · R: 如何评测
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "R 成果", "如何验证结果:双轨评估体系",
       "自建评测脚本与官方口径对齐;训练回测作开发信号,线上榜单作唯一泛化依据")

box(s, 0.55, 1.5, 6.05, 2.75, fill=WHITE, line=BLUE)
box(s, 0.55, 1.5, 6.05, 0.07, fill=BLUE)
chip(s, 0.72, 1.68, 1.9, 0.32, "轨道一 · 本地", BLUE, size=10)
txt(s, 2.78, 1.72, 3.7, 0.26, size=12.5, bold=True, color=NAVY)[1].text = \
    "训练集全量回测"
tb = s.shapes.add_textbox(Inches(0.72), Inches(2.1), Inches(5.7), Inches(2.05))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "在 100 条 train 上跑完整 MvE 管线,与 gold 对比",
    ("自建 eval_task1_f1.py,与官方口径对齐:", {"bold": True, "color": BLUE}),
    "· normalize:strip + 全角转半角 + 去空格",
    "· 实体:归一化后集合 Micro-F1",
    "· 关系:(subject, description, object) 三字段全匹配 Micro-F1",
    "· Task1 = entity_F1 × 0.6 + relation_F1 × 0.4",
    ("用途:开发期快速判断管线方向是否正确", {"bold": True, "color": GREY}),
], size=10, space=3.5)

box(s, 6.9, 1.5, 5.85, 2.75, fill=WHITE, line=GREEN)
box(s, 6.9, 1.5, 5.85, 0.07, fill=GREEN)
chip(s, 7.07, 1.68, 1.9, 0.32, "轨道二 · 线上", GREEN, size=10)
txt(s, 9.13, 1.72, 3.5, 0.26, size=12.5, bold=True, color=NAVY)[1].text = \
    "天池榜单提交"
tb = s.shapes.add_textbox(Inches(7.07), Inches(2.1), Inches(5.5), Inches(2.05))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "测试集 B 共 402 条(Task1 200 + Task2 202)",
    "提交至天池,由官方评分,决定最终排名",
    ("这是唯一可信的泛化指标", {"bold": True, "color": GREEN}),
    "",
    ("提交自检 check_submission_package.py:", {"bold": True, "color": GREY}),
    "· 行数 / ID 完整性 / 输出 schema 校验",
    "· 中间结果全缓存,支持不重跑模型重建提交",
], size=10, space=3.5)

box(s, 0.55, 4.45, 12.2, 1.5, fill=RGBColor(0xFD, 0xF1, 0xE6),
    line=RGBColor(0xF0, 0xC9, 0x9C))
txt(s, 0.78, 4.58, 11.8, 0.28, size=13, bold=True, color=ORANGE)[1].text = \
    "关于 train / online gap 的说明(主动澄清,避免误读)"
tb = s.shapes.add_textbox(Inches(0.78), Inches(4.9), Inches(11.8), Inches(1.0))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "训练集回测中模型见过这批数据,因此 relation F1 0.40 不是干净的泛化估计,"
    "而是「管线是否有效」的开发信号 —— 它证明了多视角 + 难负样本的设计方向正确。",
    "线上 relation 因仅 100 条标注存在泛化天花板,数值低于回测。"
    "这个 gap 本身也是我判断「推理侧已到极限、下一步只能靠训练数据增强」的依据。",
], size=10.5, color=DARK, space=3)

box(s, 0.55, 6.15, 12.2, 1.0, fill=LGREY, line=RGBColor(0xD5, 0xDD, 0xE8))
txt(s, 0.78, 6.26, 11.8, 0.26, size=12, bold=True, color=NAVY)[1].text = \
    "超参调优在哪里做的"
tb = s.shapes.add_textbox(Inches(0.78), Inches(6.54), Inches(11.8), Inches(0.5))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "采样数与投票阈值主要依据训练集回测的 F1 曲线确定,再以少量榜单提交做最终确认;"
    "Task2 的分类型阈值(arch=2/art=5/land=2)通过本地 grid 搜索(task2_vote_grid_eval.py)得到,而非反复刷榜试探。"],
    size=10, color=DARK, space=0)
footer(s, 14)

# ═════════════════════════════════════════════════════════════════════
# 15 · R: 成果
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "R 成果", "最终成果", "线上综合 F1 0.4946 · 排行榜第 3 名")

kpi = [("0.4946", "线上综合 F1", "Task1×0.6 + Task2×0.4", GREEN),
       ("第 3 名", "天池排行榜", "CCKS 2026 评测", ORANGE),
       ("0.108 → 0.40", "关系 F1(训练回测)", "MvE + 难负样本贡献", BLUE),
       ("0.92", "实体 F1(训练回测)", "全程稳定", CYAN)]
x = 0.55
for v, k, d, col in kpi:
    box(s, x, 1.5, 2.98, 1.32, fill=WHITE, line=RGBColor(0xD5, 0xDD, 0xE8))
    box(s, x, 1.5, 2.98, 0.07, fill=col)
    txt(s, x + 0.18, 1.7, 2.6, 0.42, size=23, bold=True, color=col)[1].text = v
    txt(s, x + 0.18, 2.2, 2.6, 0.26, size=11.5, bold=True, color=NAVY)[1].text = k
    txt(s, x + 0.18, 2.48, 2.6, 0.24, size=9.5, color=GREY)[1].text = d
    x += 3.08

txt(s, 0.55, 3.0, 6, 0.28, size=13, bold=True, color=NAVY)[1].text = \
    "线上分数演进路径(B 榜)"
evo = [["版本", "方案要点", "B 榜得分"],
       ["单模型基线", "27B 单模型直接抽实体+关系", "≈ 0.46"],
       ["v6 MvE 双模型", "27B 多视角 + 32B 关系专家", "0.4909"],
       ["+ 多采样投票", "STAGE1=3 / REL=3 / 阈值 2 + guided_json", "0.4918"],
       ["+ Task2 阈值 grid", "arch=2 / art=5 / land=2", "0.4927"],
       ["v7 最终提交", "STAGE1=7 / REL=5 + 短描述增强", "0.4946"]]
table(s, 0.55, 3.34, 6.05, evo, [1.75, 3.05, 1.25], fs=9.5, rh=0.315)

txt(s, 7.0, 3.0, 6, 0.28, size=13, bold=True, color=NAVY)[1].text = \
    "分项拆解与关键增益"
box(s, 7.0, 3.34, 5.75, 1.9, fill=WHITE, line=RGBColor(0xD5, 0xDD, 0xE8))
tb = s.shapes.add_textbox(Inches(7.2), Inches(3.46), Inches(5.4), Inches(1.7))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    ("Task1(权重 0.6)", {"bold": True, "size": 11, "color": BLUE}),
    "双模型改造后单任务分从 ≈0.40 提升到 0.45(+0.05)",
    ("Task2(权重 0.4)", {"bold": True, "size": 11, "color": CYAN}),
    "分型专家 LoRA + 词表吸附 + grid 阈值 → ≈0.55",
    ("训练回测关键效果", {"bold": True, "size": 11, "color": GREEN}),
    "relation F1:0.108 → 0.4016(≈3.7×);entity F1 稳定 0.92",
], size=10, space=3)

box(s, 0.55, 5.4, 12.2, 1.72, fill=RGBColor(0xEC, 0xF2, 0xFC),
    line=RGBColor(0xC3, 0xD4, 0xF0))
txt(s, 0.78, 5.52, 11.8, 0.28, size=13, bold=True, color=BLUE)[1].text = \
    "工程交付质量(可复现性)"
items = [
    "提交包含完整训练/推理链路:6 个 LoRA adapter(3.7GB)+ SFT 数据 + 配置模板 + 13 个 run 脚本",
    "中间结果全缓存(Task1 28 份视角采样 + 32B 5 份专家采样 + Task2 30 份原始采样),支持三级复现粒度",
    "check_submission_package.py 自动校验行数 / ID / schema / 缓存完整性;图片本地缓存避免下载漂移",
    "训练与 vLLM 推理双环境隔离,requirements 分离,防依赖互相覆盖",
]
tb = s.shapes.add_textbox(Inches(0.78), Inches(5.84), Inches(11.85), Inches(1.2))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, items, size=10.5, color=DARK, space=3.5, bullet="·")
footer(s, 15)

# ═════════════════════════════════════════════════════════════════════
# 16 · R: 消融与失效实验
# ═════════════════════════════════════════════════════════════════════
s = blank()
header(s, "R 成果", "有效与失效实验:知道什么有效,更知道什么无效",
       "完整记录负结果 —— 这些「无效尝试」是判断优化边界的依据")

txt(s, 0.55, 1.5, 6, 0.28, size=13, bold=True, color=GREEN)[1].text = \
    "✓ 有效抓手(按增益排序)"
ok = [["改动", "效果"],
      ["32B 关系专家 + 难负样本 0.7", "relation F1 0.108→0.40(最大增益)"],
      ["四视角 schema 轮询", "补回单视角漏召回,提升关系召回"],
      ["多采样投票(7+5)", "压小数据方差,+0.001~0.002"],
      ["guided_json 受限解码", "杜绝 JSON 损坏丢分"],
      ["Task2 分类型阈值 grid", "0.4918 → 0.4927"],
      ["短描述增强(≤8 字)", "0.4927 → 0.4946(收官提升)"]]
table(s, 0.55, 1.84, 6.05, ok, [3.1, 2.95], fs=9.5, rh=0.315)

txt(s, 7.0, 1.5, 6, 0.28, size=13, bold=True, color=RED)[1].text = \
    "✗ 失效尝试(已验证无收益)"
bad = [["尝试", "结果"],
       ["降低 entity 保留阈值(E6/E8)", "召回涨但精度跌,总分下降"],
       ["Task2 提到 20 采样", "管线不兼容,跌至 0.4678"],
       ["description 短截断(T4/T6)", "破坏语义完整性,跌分"],
       ["单纯增大采样数", "边际收益趋零,推理侧已饱和"]]
table(s, 7.0, 1.84, 5.75, bad, [3.3, 2.45], fs=9.5, rh=0.315)

box(s, 0.55, 4.1, 12.2, 1.25, fill=RGBColor(0xFD, 0xF1, 0xE6),
    line=RGBColor(0xF0, 0xC9, 0x9C))
txt(s, 0.78, 4.22, 11.8, 0.28, size=13, bold=True, color=ORANGE)[1].text = \
    "由失效实验得出的结论:推理侧已到天花板"
tb = s.shapes.add_textbox(Inches(0.78), Inches(4.54), Inches(11.8), Inches(0.75))
tb.text_frame.word_wrap = True
set_text(tb.text_frame, [
    "多个方向(阈值调整、加大采样、描述截断)均无收益,说明「在既有训练数据下,通过推理侧集成能榨取的增益已耗尽」。",
    "剩余唯一杠杆是训练侧:32B description 训练数据的短化增强 —— 目标 0.50,当时差 +0.0054,受赛程截止未完成。",
], size=10.5, color=DARK, space=3)

txt(s, 0.55, 5.55, 12, 0.28, size=13, bold=True, color=NAVY)[1].text = \
    "复盘:如果重做,我会改什么"
rethink = [
    ("训练侧优先", "更早把预算从推理集成转向训练数据构造 —— 后者天花板明显更高", BLUE),
    ("description 归一化", "对 gold 描述做谓词模板归一,降低三字段精确匹配的字面难度", CYAN),
    ("尝试 RL/DPO", "已备 GRPO 代码但受赛程未上线;精确匹配奖励天然适合做 RL 信号", GREY),
]
y = 5.9
for a, b, col in rethink:
    box(s, 0.55, y, 12.2, 0.42, fill=WHITE, line=RGBColor(0xD9, 0xE0, 0xEA))
    box(s, 0.55, y, 0.07, 0.42, fill=col)
    txt(s, 0.78, y + 0.09, 2.3, 0.24, size=11, bold=True, color=col)[1].text = a
    txt(s, 3.2, y + 0.09, 9.4, 0.24, size=10.5, color=DARK)[1].text = b
    y += 0.5
footer(s, 16)

# ═════════════════════════════════════════════════════════════════════
# 17 · 总结
# ═════════════════════════════════════════════════════════════════════
s = blank()
box(s, 0, 0, W, 7.5, fill=NAVY)
box(s, 0, 0, 0.16, 7.5, fill=BLUE)
txt(s, 1.0, 0.85, 11, 0.5, size=30, bold=True, color=WHITE)[1].text = \
    "一页总结:我解决了什么,怎么解决的"

pairs = [
    ("小样本 × 大模型\n必然过拟合", "微调数据工程",
     "100 条 gold → 2429 + 8768 条\n多形态扩增 + 70% 难负样本", BLUE),
    ("关系三字段全匹配\nF1 仅 0.108", "MvE 双模型 + 两阶段投票",
     "四视角治漏召回 · 专家治假关系\n投票治高方差 → 回测 0.40", CYAN),
    ("跨模态字段异构\n混训串味", "分型专家 LoRA + 词表吸附",
     "base 打底 + 三类专家分治\nsnap_to_vocab 保精确匹配", ORANGE),
]
y = 1.75
for prob, meth, det, col in pairs:
    box(s, 1.0, y, 3.3, 1.28, fill=RGBColor(0x2A, 0x1A, 0x22), line=RED)
    tb = s.shapes.add_textbox(Inches(1.18), Inches(y + 0.28), Inches(2.95), Inches(0.8))
    tb.text_frame.word_wrap = True
    set_text(tb.text_frame, prob.split("\n"), size=12.5, bold=True,
             color=RGBColor(0xFF, 0xB4, 0xAC), space=2)
    arrow(s, 4.45, y + 0.5, 0.42, 0.3, col)
    box(s, 5.05, y, 7.25, 1.28, fill=RGBColor(0x14, 0x28, 0x48), line=col)
    txt(s, 5.28, y + 0.16, 6.8, 0.3, size=14, bold=True, color=col)[1].text = meth
    tb = s.shapes.add_textbox(Inches(5.28), Inches(y + 0.55), Inches(6.8), Inches(0.65))
    tb.text_frame.word_wrap = True
    set_text(tb.text_frame, det.split("\n"), size=11,
             color=RGBColor(0xD5, 0xDE, 0xEC), space=2)
    y += 1.4

box(s, 1.0, 6.05, 11.3, 0.95, fill=RGBColor(0x0E, 0x33, 0x26), line=GREEN)
txt(s, 1.3, 6.18, 10.7, 0.3, size=15, bold=True, color=RGBColor(0x7C, 0xE0, 0xAE))[1].text = \
    "结果:线上综合 F1 0.4946 · 天池排行榜第 3 名"
txt(s, 1.3, 6.55, 10.7, 0.3, size=11.5,
    color=RGBColor(0xB9, 0xC7, 0xDE))[1].text = \
    "核心收获:在小样本 + 高精度匹配的真实约束下,验证了 SFT + LoRA 通过数据构造与多模型协同能达到的上限,并清晰界定了纯 SFT 的边界。"

prs.save("CCKS2026_文旅知识图谱_面试讲稿.pptx")
print("saved: CCKS2026_文旅知识图谱_面试讲稿.pptx")
print("slides:", len(prs.slides._sldIdLst))
