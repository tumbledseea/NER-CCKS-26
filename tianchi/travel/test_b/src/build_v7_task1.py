"""Regenerate v7 Task1 submission from raw v6_mve_beam intermediate samples.

Requires:
  test_b/outputs/test_b/task1_mve_stage1/v6_mve_beam/  (28 raw stage1 samples)
  test_b/outputs/test_b/task1_relation_desc/v6_mve_beam/ (5 raw 32B relations)
  test_b/outputs/test_b/submit_task1_test_b_v6_mve_beam.jsonl (32B voted output)
  test_b.jsonl (test set)

Produces:
  test_b/outputs/test_b/variants/submit_task1_test_b_v7.jsonl
"""
import json, sys
from pathlib import Path
from collections import Counter

TRAVEL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAVEL / "src"))
sys.path.insert(0, str(TRAVEL / "test_b" / "src"))

from io_utils import read_jsonl, write_jsonl
from predict_to_submission import try_parse_json
from task1_v3_utils import normalize_text
from task1_mve_common import parse_view_payload

BASE = TRAVEL / "test_b" / "outputs" / "test_b"
S1 = BASE / "task1_mve_stage1" / "v6_mve_beam"
NEW_MVE = BASE / "submit_task1_test_b_v6_mve_beam.jsonl"
OUT = BASE / "variants"
OUT.mkdir(parents=True, exist_ok=True)
views = ["standard", "triples", "subject_groups", "object_groups"]

def main():
    prompts = [r for r in read_jsonl(str(TRAVEL / "test_b.jsonl")) if "passage" in r]
    new_mve = {str(r["id"]): r for r in read_jsonl(str(NEW_MVE))}

    all_short = {}
    for i, pt in enumerate(prompts):
        rid = str(pt["id"]); rels = {}
        for v in views:
            for k in range(1, 8):
                p = S1 / f"{v}_sample_{k}.jsonl"
                if not p.exists(): continue
                run = read_jsonl(str(p))
                if i >= len(run): continue
                obj = try_parse_json(run[i].get("predict", "")) or {}
                parsed = parse_view_payload(v, obj)
                for r in parsed["relations"]:
                    d = str(r.get("description", "")).strip()
                    if d and len(d) <= 8:
                        kk = (normalize_text(r["subject"]), normalize_text(r["object"]))
                        rels.setdefault(kk, d)
        all_short[rid] = rels

    rows = []
    for i, pt in enumerate(prompts):
        rid = str(pt["id"])
        mv = new_mve.get(rid, {"entities": [], "relations": []})
        entities = [str(e).strip() for e in mv.get("entities", []) if str(e).strip()]
        en = {normalize_text(e): e for e in entities}
        rels = []; seen = set()
        for rel in mv.get("relations", []):
            s, d, o = rel["subject"], rel["description"], rel["object"]
            sk, ok = normalize_text(s), normalize_text(o)
            if sk in en and ok in en:
                k = (sk, normalize_text(d), ok)
                if k not in seen:
                    seen.add(k)
                    rels.append({"subject": en[sk], "description": d, "object": en[ok]})
        for (sk, ok), d in all_short.get(rid, {}).items():
            if sk in en and ok in en:
                k = (sk, normalize_text(d), ok)
                if k not in seen:
                    seen.add(k)
                    rels.append({"subject": en[sk], "description": d, "object": en[ok]})
        rows.append({"id": rid, "entities": entities, "relations": rels})

    fp = OUT / "submit_task1_test_b_v7.jsonl"
    write_jsonl(str(fp), rows)
    print(f"v7 regenerated: {len(rows)} rows, "
          f"ents={sum(len(r['entities']) for r in rows)}, "
          f"rels={sum(len(r['relations']) for r in rows)}")
    print(f"written: {fp}")

if __name__ == "__main__":
    main()
