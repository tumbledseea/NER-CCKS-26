from __future__ import annotations

"""Snap raw VLM output to the Task2 controlled vocabulary.

The model may return values that are slightly off (extra spaces, near matches)
or invalid. We coerce every value to the closest legal vocab option and drop
unrecoverable ones. Optionally, a gold co-occurrence map (task2_feature_groups)
prunes (name, sub) pairs that never appear together in gold -- this cuts the
cross-category mis-pairings that hurt exact-match Micro-F1, while staying
conservative: a pair is only dropped when its name is KNOWN in gold but the sub
is not among that name's gold subs (unknown names are kept, since 100 train rows
cannot cover every legal combo).
"""

import re
from typing import Any

from task2_schema import TYPE_SCHEMAS


def _norm(text: Any) -> str:
    s = str(text).strip().translate({0x3000: 0x20})
    s = "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in s)
    return re.sub(r"\s+", "", s)


def _match(value: Any, options: list[str]) -> str | None:
    """Return the legal option matching value, or None."""
    nv = _norm(value)
    if not nv:
        return None
    norm_map = {_norm(o): o for o in options}
    if nv in norm_map:
        return norm_map[nv]
    # containment fallback: model wrote a superset/subset of a legal label.
    # Among all containment hits, pick the one whose length is CLOSEST to the
    # input -- avoids arbitrarily snapping a short token (e.g. "景") to whichever
    # long option happens to come first in dict order.
    hits = [original for no, original in norm_map.items() if nv in no or no in nv]
    if hits:
        return min(hits, key=lambda o: (abs(len(_norm(o)) - len(nv)), len(_norm(o))))
    return None


def _vocab_options(vocab: dict, entity_type: str, dotted_key: str) -> list[str]:
    return list(vocab["types"][entity_type][dotted_key])


def _coerce_pair(pair: Any, field: dict, vocab: dict, entity_type: str) -> dict | None:
    if not isinstance(pair, dict):
        return None
    name_key, sub_key = field["keys"]
    name_dotted, sub_dotted = field["vocab"]
    name = _match(pair.get(name_key, ""), _vocab_options(vocab, entity_type, name_dotted))
    sub = _match(pair.get(sub_key, ""), _vocab_options(vocab, entity_type, sub_dotted))
    if name is None and sub is None:
        return None
    out = {}
    if name is not None:
        out[name_key] = name
    if sub is not None:
        out[sub_key] = sub
    return out if len(out) == 2 else None


def _combo_ok(coerced: dict, field: dict, groups: dict, entity_type: str, json_key: str) -> bool:
    """Conservative gold-combo check. Keep when groups absent or name unseen."""
    if not groups:
        return True
    allowed = ((groups.get("types", {}) or {}).get(entity_type, {}) or {}).get(json_key, {}) or {}
    if not allowed:
        return True
    name_key, sub_key = field["keys"]
    name = coerced.get(name_key)
    sub = coerced.get(sub_key)
    if name is None or sub is None:
        return True
    allowed_subs = allowed.get(name)
    if allowed_subs is None:
        # name never seen in gold for this field -> cannot judge, keep it
        return True
    return sub in allowed_subs


def snap_to_vocab(raw: dict, entity_type: str, vocab: dict, groups: dict | None = None) -> dict:
    if entity_type not in TYPE_SCHEMAS:
        return {}
    schema = TYPE_SCHEMAS[entity_type]
    groups = groups or {}
    result: dict[str, Any] = {}

    for json_key, field in schema.items():
        raw_val = raw.get(json_key) if isinstance(raw, dict) else None
        if field["kind"] == "single_pair":
            coerced = _coerce_pair(raw_val, field, vocab, entity_type)
            # No default fallback: keep only what the model actually produced.
            if coerced and _combo_ok(coerced, field, groups, entity_type, json_key):
                result[json_key] = coerced
        else:  # multi_pair
            items = raw_val if isinstance(raw_val, list) else []
            seen: set[tuple] = set()
            kept: list[dict] = []
            for item in items:
                coerced = _coerce_pair(item, field, vocab, entity_type)
                if not coerced:
                    continue
                if not _combo_ok(coerced, field, groups, entity_type, json_key):
                    continue
                key = tuple(sorted(coerced.items()))
                if key in seen:
                    continue
                seen.add(key)
                kept.append(coerced)
            result[json_key] = kept
    return result
