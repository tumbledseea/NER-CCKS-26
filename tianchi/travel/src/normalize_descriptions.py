from __future__ import annotations

import argparse
import re
from pathlib import Path

from io_utils import read_jsonl, write_jsonl

# ─── Anchored normalization ───────────────────────────────────────────
# Only high-confidence, unambiguous predicates are normalized to a short
# canonical form. Anything that does not match a strict anchor is LEFT
# UNCHANGED (return the original description). This avoids the false
# positives that loose `.*` patterns produce (e.g. "在中国共产党..." being
# mis-read as a "位于" locative).
#
# Each rule = (canonical_form, [anchored_regex...]). Anchors are deliberately
# strict: they require the predicate to sit at a sentence boundary or be the
# dominant verb, not merely appear as a substring.

RULES: list[tuple[str, list[str]]] = [
    # 别名类 — 描述以"又称/别名/俗称"等开头
    ("又称", [
        r"^又称", r"^又名", r"^别称", r"^别名", r"^俗称",
        r"^也称", r"^也叫", r"^世称", r"^古称", r"^旧称", r"^亦名",
        r"^又称为", r"^别名为", r"^别称为", r"^原名为",
    ]),
    ("原名", [r"^原名(?:是|为)?$", r"^原名(?:是|为)?[一-鿿]{0,6}$", r"^本名(?:是|为)?"]),
    ("简称", [r"^简称(?:是|为)?", r"^缩写(?:是|为)?"]),
    # 位置类 — 以"位于/坐落于"等明确位置动词开头
    ("位于", [
        r"^位于", r"^坐落于", r"^坐落在", r"^地处", r"^位置在",
        r"^地址(?:是|在|为)", r"^所在地(?:是|为)",
    ]),
    # 时间类 — 以"发生于/始建于"等明确时间动词开头, 或以"是...时间"结尾
    ("发生时间", [
        r"^发生(?:于|在)", r"^爆发(?:于|在)",
        r"的发生时间$", r"的举办时间$", r"的召开时间$", r"的举行时间$",
        r"是.{1,12}的(?:发生|举办|召开|举行|开幕)时间$",
    ]),
    ("始建于", [r"^始建于", r"^建于", r"^创建于", r"^兴建于", r"^落成于"]),
    # 归属类 — 以"属于"开头
    ("属于", [r"^属于", r"^归属于", r"^隶属于"]),
    # 职务类 — 以"担任/曾任"开头
    ("担任", [r"^担任", r"^曾任", r"^出任", r"^就任", r"^历任", r"^官至"]),
    # 创作类 — 以"创作/撰写"开头
    ("创作", [r"^创作了?$", r"^撰写了?$", r"^著有$", r"^写有$"]),
    ("作者为", [r"^作者(?:是|为)", r"的作者(?:是|为)?$", r"^由[一-鿿]{1,8}所?(?:著|撰|作)$"]),
    # 出身类
    ("出生于", [r"^出生于", r"^生于", r"^出生(?:地|年份)(?:是|为)"]),
    ("逝世于", [r"^逝世于", r"^去世于", r"^卒于", r"^死于"]),
    # 隶属/包含类
    ("包含", [r"^包含$", r"^包括$", r"^内含$", r"^含有$"]),
    ("组成", [r"^由.{1,10}组成$", r"^组成包含$"]),
    # 别名/字号
    ("字", [r"^字(?:是|为)?$", r"^字(?:是|为)?[一-鿿]{1,4}$", r"^表字(?:是|为)?"]),
    ("号", [r"^号(?:是|为)?$", r"^号(?:是|为)?[一-鿿]{1,4}$", r"^自号"]),
    ("谥号", [r"^谥(?:号)?(?:是|为)?", r"^追谥(?:为)?"]),
]

# Pre-compile
COMPILED = [(canon, [re.compile(p) for p in pats]) for canon, pats in RULES]


def normalize_description(desc: str) -> str:
    """Return a canonical short form if a strict anchor matches; else the
    original description, unchanged."""
    d = desc.strip()
    for canon, patterns in COMPILED:
        for pat in patterns:
            if pat.search(d):
                return canon
    return desc  # unchanged — do not force-truncate


def main() -> None:
    parser = argparse.ArgumentParser(description="Anchored normalization of relation descriptions.")
    parser.add_argument("--input_file", default="tianchi/travel/train.jsonl")
    parser.add_argument("--output_file", default="tianchi/travel/train.jsonl")
    parser.add_argument("--no_backup", action="store_true", default=False)
    args = parser.parse_args()

    rows = list(read_jsonl(args.input_file))
    changed = total = 0
    for row in rows:
        for rel in row.get("relations", []):
            old = rel.get("description", "")
            new = normalize_description(old)
            rel["description"] = new
            total += 1
            changed += int(old != new)

    input_path = Path(args.input_file).resolve()
    output_path = Path(args.output_file).resolve()
    if not args.no_backup and input_path == output_path and input_path.exists():
        backup = input_path.with_suffix(".jsonl.bak")
        input_path.rename(backup)
        print(f"Backed up original to {backup}")

    write_jsonl(args.output_file, rows)
    print(f"Normalized {changed}/{total} descriptions ({changed/total*100:.0f}% changed, rest kept as-is)")
    print(f"Written to {args.output_file}")


if __name__ == "__main__":
    main()
