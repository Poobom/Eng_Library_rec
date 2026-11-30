"""골드셋 대비 태깅 품질 평가. 모델 여러 개를 나란히 비교할 수 있다.

    python eval/eval_tags.py                                   # config의 TAG_MODEL
    python eval/eval_tags.py --models claude-haiku-5-5 qwen2.5vl:3b

- 단일 선택 차원: 정확도
- 다중 선택 차원: micro precision / recall / F1
- art_style top-1: 예측 1순위 화풍이 골드 화풍 집합에 포함되는 비율
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, db  # noqa: E402
from app.config import PROMPT_VERSION  # noqa: E402
from app.schemas import MULTI_DIMS, SINGLE_DIMS  # noqa: E402

GOLD = Path(__file__).parent / "gold.jsonl"


def load_gold() -> dict[str, dict]:
    if not GOLD.exists():
        sys.exit("eval/gold.jsonl 이 없습니다. python -m app.tagger --export-gold 50 → 검수 → gold.jsonl 로 저장")
    out = {}
    with open(GOLD, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") == "fewshot":  # 프롬프트 예시로 쓴 책은 평가에서 제외
                continue
            tags = dict(r["tags"])
            tags["_skip"] = set(r.get("skip", []))  # 검수자가 '판단 불가'로 둔 항목
            out[r["work_id"]] = tags
    return out


def _values(tags: dict, dim: str) -> set[str]:
    return {t["value"] for t in tags.get(dim, [])}


def score(pred: dict[str, dict], gold: dict[str, dict]) -> dict[str, str]:
    ids = [w for w in gold if w in pred]
    out: dict[str, str] = {"n": str(len(ids))}
    if not ids:
        return out
    for dim in SINGLE_DIMS:
        ok = [w for w in ids if dim not in gold[w]["_skip"] and gold[w].get(dim)]
        acc = sum(pred[w].get(dim) == gold[w].get(dim) for w in ok) / len(ok) if ok else 0.0
        out[dim] = f"acc {acc:.2f} (n={len(ok)})"
    for dim in MULTI_DIMS:
        tp = fp = fn = 0
        for w in ids:
            if dim in gold[w]["_skip"]:
                continue
            p, g = _values(pred[w], dim), _values(gold[w], dim)
            tp, fp, fn = tp + len(p & g), fp + len(p - g), fn + len(g - p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[dim] = f"P {prec:.2f} R {rec:.2f} F1 {f1:.2f}"
    hits = [bool(pred[w].get("art_style")) and pred[w]["art_style"][0]["value"] in _values(gold[w], "art_style")
            for w in ids if gold[w].get("art_style")]
    out["art_style_top1"] = f"{(sum(hits) / len(hits)) if hits else 0:.2f}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[config.TAG_MODEL])
    ap.add_argument("--prompt-version", default=PROMPT_VERSION)
    args = ap.parse_args()

    gold = load_gold()
    results = {m: score(db.get_tags(m, args.prompt_version), gold) for m in args.models}
    rows = ["n", *SINGLE_DIMS, *MULTI_DIMS, "art_style_top1"]
    width = max(len(r) for r in rows) + 2
    print("".ljust(width) + "".join(m[:28].ljust(30) for m in args.models))
    for r in rows:
        print(r.ljust(width) + "".join(results[m].get(r, "-").ljust(30) for m in args.models))


if __name__ == "__main__":
    main()
