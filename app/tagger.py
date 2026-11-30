"""태깅 하네스: 책 소개글 + 표지 이미지 → BookTags (taxonomy.yaml 기반).

    python -m app.tagger                         # 아직 태깅 안 된 책 전체 (config의 TAG 백엔드/모델)
    python -m app.tagger --limit 5 --retag       # 앞 5권 다시 태깅
    python -m app.tagger --backend ollama --model qwen2.5vl:3b   # 로컬 SLM으로 태깅 (Phase 2 비교)
    python -m app.tagger --export-gold 50        # 검수용 초안 eval/gold_draft.jsonl 생성

하네스 구성
1. 시스템 프롬프트에 taxonomy 정의를 그대로 주입 (enum + 정의)
2. 출력 스키마 강제 (Claude: structured outputs / Ollama: format=schema + 검증 재시도)
3. gold.jsonl 이 있으면 검수된 예시 2개를 few-shot 으로 첨부
4. 근거 없는 태그 제거, 저신뢰 태그가 있으면 needs_review 표시
5. (model, prompt_version) 단위로 저장 → 모델 간 비교 가능
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app import config, db
from app.config import PROMPT_VERSION, ROOT
from app.dataset import level_from_known
from app.llm import make_client
from app.schemas import MULTI_DIMS, BookTags, taxonomy

GOLD_PATH = ROOT / "eval" / "gold.jsonl"
REVIEW_THRESHOLD = 0.6


def _taxonomy_text() -> str:
    tx = taxonomy()
    lines = []
    for group, label in (("single", "Choose exactly ONE value"), ("multi", "Choose ALL that clearly apply (0-4), each with evidence")):
        for dim, values in tx[group].items():
            lines.append(f"\n## {dim}  ({label})")
            for vid, v in values.items():
                lines.append(f"- {vid}: {v['desc']}")
    return "\n".join(lines)


def system_prompt() -> str:
    return f"""You are a children's librarian who catalogs English picture books for Korean parents.
You receive a book's title, author, publication year, publisher description, and its cover image.
Tag the book using ONLY the taxonomy values below.

Rules:
- Base content tags (themes, protagonist, mood, language_features) on the description and your knowledge of the book.
  If you know this well-known title, you may use that knowledge, but never invent plot details.
- Base art_style and color_palette primarily on the cover image. If no image is provided, infer from knowledge and lower confidence.
- level_band and text_amount: estimate from the format, typical length, and vocabulary of this kind of book.
  If AR level, Lexile, or a curator-verified age band is given, treat it as ground truth.
- Curator notes are trusted context from a human librarian.
- evidence: a short quote or concrete observation (e.g. "cover shows torn-paper collage caterpillar"). No generic statements.
- confidence: 0.9+ only when clearly stated or visible; 0.5-0.7 when inferred.
- Prefer fewer, accurate tags over many weak tags.
- summary_ko: 2 natural Korean sentences a parent would find useful (story + why kids like it).

# Taxonomy
{_taxonomy_text()}
"""


def _few_shot() -> str:
    if not GOLD_PATH.exists():
        return ""
    # 'fewshot'으로 지정된 검수 예시만 프롬프트에 넣는다 (평가용 골드와 섞이면 정답을 보고 시험 보는 셈)
    examples = []
    with open(GOLD_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ex = json.loads(line)
                if ex.get("split") == "fewshot":
                    examples.append(ex)
            if len(examples) == 3:
                break
    if not examples:
        return ""
    parts = ["\n# Reviewed examples (for calibration; do not copy)"]
    for ex in examples:
        parts.append(f"Title: {ex['title']}\nTags: {json.dumps(ex['tags'], ensure_ascii=False)}")
    return "\n\n".join(parts)


def _media_type(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:3] == b"GIF":
        return "image/gif"
    return "image/jpeg"


def postprocess(tags: dict) -> tuple[dict, bool]:
    needs_review = False
    for dim in MULTI_DIMS:
        kept = []
        for item in tags.get(dim, []):
            if not item.get("evidence", "").strip():
                continue
            item["confidence"] = max(0.0, min(1.0, float(item.get("confidence", 0))))
            if item["confidence"] < REVIEW_THRESHOLD:
                needs_review = True
            kept.append(item)
        # 같은 값 중복 제거 (높은 confidence 유지)
        best: dict[str, dict] = {}
        for item in kept:
            if item["value"] not in best or item["confidence"] > best[item["value"]]["confidence"]:
                best[item["value"]] = item
        tags[dim] = sorted(best.values(), key=lambda x: -x["confidence"])
    return tags, needs_review


def tag_book(client, book, system: str) -> tuple[dict, bool]:
    image = None
    if book.cover_path and (ROOT / book.cover_path).exists():
        image = (ROOT / book.cover_path).read_bytes()
    known = []
    if book.series:
        known.append(f"Series: {book.series}")
    if book.ar_level is not None:
        known.append(f"AR level: {book.ar_level}")
    if book.lexile is not None:
        known.append(f"Lexile: {'BR' if book.lexile == 0 else f'{book.lexile}L'}")
    if book.age_override:
        known.append(f"Target age band (curator-verified): {book.age_override}")
    if book.notes:
        known.append(f"Curator notes: {book.notes}")
    user = (
        f"Title: {book.title}\nAuthor: {book.author}\nFirst published: {book.published_year or 'unknown'}\n"
        + "".join(f"{k}\n" for k in known)
        + f"Description: {book.description or '(none available)'}\n"
        f"Cover image: {'attached' if image else 'not available'}"
    )
    result = client.structured(system, user, BookTags, image=image,
                               image_media_type=_media_type(image) if image else "image/jpeg")
    tags, needs_review = postprocess(result.model_dump())
    apply_known(tags, book)
    if not book.description or not image:
        needs_review = True
    return tags, needs_review


def apply_known(tags: dict, book) -> None:
    """큐레이터가 입력한 값으로 LLM 추정을 덮어쓴다. 덮어쓴 항목은 _overrides 에 기록."""
    overrides = {}
    if book.age_override and tags.get("age_band") != book.age_override:
        overrides["age_band"] = tags.get("age_band")
        tags["age_band"] = book.age_override
    level = level_from_known(book.ar_level, book.lexile)
    if level and tags.get("level_band") != level:
        overrides["level_band"] = tags.get("level_band")
        tags["level_band"] = level
    if overrides:
        tags["_overrides"] = overrides  # LLM 원래 추정값 (프롬프트 개선 시 참고)


def sample_gold(n: int, seed: int = 42) -> list[str]:
    """형태(그림책/리더스/챕터북…) 비율대로, 각 형태 안에서는 검토필요 여부·소개글 유무가 섞이도록 뽑는다."""
    import random
    from collections import defaultdict
    books = {b.work_id: b for b in db.get_books()}
    tags = {w: t for w, t in (db.get_tags(config.TAG_MODEL, PROMPT_VERSION) or db.get_tags()).items() if w in books}
    groups: dict[str, list[str]] = defaultdict(list)
    for w, t in tags.items():
        groups[t.get("format", "?")].append(w)
    rng = random.Random(seed)
    total = len(tags)
    picked: list[str] = []
    for fmt, ws in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        quota = max(2, round(n * len(ws) / total)) if ws else 0  # 적은 형태도 최소 2권
        ws = sorted(ws)
        rng.shuffle(ws)
        # 같은 형태 안에서 (소개글 없음, 검토 필요) 조합이 고르게 섞이게 정렬
        ws.sort(key=lambda w: (bool(books[w].description), rng.random()))
        picked += ws[:quota]
    rng.shuffle(picked)
    return picked[:n]


def export_gold_draft(n: int) -> Path:
    books = {b.work_id: b for b in db.get_books()}
    tags = db.get_tags(config.TAG_MODEL, PROMPT_VERSION)
    out = ROOT / "eval" / "gold_draft.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for wid in sample_gold(n):
            f.write(json.dumps({"work_id": wid, "title": books[wid].title if wid in books else wid,
                                "tags": tags[wid]}, ensure_ascii=False) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=config.TAG_BACKEND)
    ap.add_argument("--model", default=config.TAG_MODEL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retag", action="store_true")
    ap.add_argument("--only", nargs="*", help="특정 work_id만 태깅")
    ap.add_argument("--only-file", help="태깅할 work_id 목록 파일 (한 줄에 하나)")
    ap.add_argument("--export-gold", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6, help="동시 태깅 권수")
    args = ap.parse_args()

    if args.export_gold:
        path = export_gold_draft(args.export_gold)
        print(f"검수 초안 저장: {path}\n→ 직접 고친 뒤 eval/gold.jsonl 로 저장하세요.")
        return

    client = make_client(args.backend, args.model)
    system = system_prompt() + _few_shot()
    done = set() if args.retag else db.tagged_ids(args.model, PROMPT_VERSION)
    books = [b for b in db.get_books() if b.work_id not in done]
    if args.only_file:
        args.only = (args.only or []) + Path(args.only_file).read_text(encoding="utf-8").split()
    if args.only:
        books = [b for b in books if b.work_id in set(args.only)]
    if args.limit:
        books = books[: args.limit]

    from concurrent.futures import ThreadPoolExecutor, as_completed

    review = ok = failed = streak = n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(tag_book, client, b, system): b for b in books}
        for f in as_completed(futs):
            book = futs[f]
            n += 1
            try:
                tags, needs_review = f.result()
            except Exception as e:  # noqa: BLE001 — 한 권 실패(LLMError, 네트워크 등)가 전체를 멈추지 않게
                print(f"[{n}/{len(books)}] ✗ {book.title}: {type(e).__name__}: {e}", flush=True)
                failed += 1
                streak += 1
                if streak >= 5:  # 크레딧 부족·인증 오류 등 공통 원인일 가능성 → 남은 작업 취소
                    print("연속 5회 실패로 중단합니다. 위 오류 메시지를 확인하세요.")
                    for g in futs:
                        g.cancel()
                    break
                continue
            streak = 0
            ok += 1
            db.save_tags(book.work_id, args.model, PROMPT_VERSION, tags, needs_review)  # DB 쓰기는 메인 스레드에서만
            review += needs_review
            themes = ", ".join(t["value"] for t in tags["themes"])
            styles = ", ".join(t["value"] for t in tags["art_style"])
            print(f"[{n}/{len(books)}] ✓ {book.title} | {tags['age_band']} L{tags['level_band']} | {themes} | {styles}"
                  + ("  (검수 필요)" if needs_review else ""), flush=True)
    usage = getattr(client, "usage", None)
    print(f"완료: 성공 {ok}권, 실패 {failed}권, 검수 필요 {review}권 (대상 {len(books)}권)"
          + (f" | 토큰 입력 {usage['input_tokens']:,} / 출력 {usage['output_tokens']:,}" if usage else ""))


if __name__ == "__main__":
    main()
