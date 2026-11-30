"""추천 엔진: 한국어 요청 → QueryIntent → 필터 → 점수(임베딩+태그) → 추천 이유.
데이터셋에 입력한 age / AR / Lexile 은 검색 시점에도 태그에 덮어써 적용된다.

    python -m app.recommend --build-index          # 태깅 후 임베딩 인덱스 생성
    python -m app.recommend "5살, 공룡, 잠자리용"     # CLI로 추천 테스트
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from pydantic import BaseModel

from app import config, db
from app.config import EMB_PATH

SNAPSHOT_PATH = EMB_PATH.parent / "emb_snapshot.json"
from app.holdings import Holding, provider
from app.llm import explain_client, intent_client
from app.schemas import MULTI_DIMS, BookRecord, QueryIntent, ko_label, taxonomy
from app.tagger import apply_known

W_EMBED, W_TAGS = 0.5, 0.5
TAG_DIMS_FOR_MATCH = ["themes", "protagonist", "mood", "language_features", "art_style"]


# ---------- 임베딩 ----------
@lru_cache
def _embedder():
    from sentence_transformers import SentenceTransformer  # 무거운 import는 필요할 때만
    return SentenceTransformer(config.EMBED_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    return np.asarray(_embedder().encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=len(texts) > 16))


def doc_text(book: BookRecord, tags: dict) -> str:
    labels = []
    for dim in MULTI_DIMS:
        labels += [ko_label(dim, t["value"]) + f"({t['value']})" for t in tags.get(dim, [])]
    series = f" Series: {book.series}." if book.series else ""
    return (f"{book.title} by {book.author}.{series} {tags.get('summary_ko', '')} "
            f"Tags: {', '.join(labels)}. Style: {tags.get('style_notes', '')} "
            f"{book.description[:1200]}")


def build_index() -> int:
    books = {b.work_id: b for b in db.get_books()}
    tags = db.get_tags()
    ids = [w for w in tags if w in books]
    if not ids:
        raise SystemExit("태깅된 책이 없습니다. 먼저 python -m app.tagger 를 실행하세요.")
    texts = {w: doc_text(books[w], tags[w]) for w in ids}
    hashes = {w: hashlib.sha1(t.encode()).hexdigest() for w, t in texts.items()}
    # 증분: 입력 문장이 그대로인 책은 기존 벡터를 재사용 (CPU에서 BGE-M3는 권당 ~1초)
    old: dict[str, tuple[str, np.ndarray]] = {}
    if EMB_PATH.exists():
        z = np.load(EMB_PATH)
        old_h = list(z["hashes"]) if "hashes" in z.files else []
        if not old_h and SNAPSHOT_PATH.exists():  # 해시 저장 이전에 만든 인덱스 → 당시 스냅샷 사용
            snap = json.loads(SNAPSHOT_PATH.read_text())
            old_h = [snap.get(w, "") for w in z["ids"]]
        old = {w: (h, v) for w, h, v in zip(z["ids"], old_h, z["vecs"]) if h}
    todo = [w for w in ids if old.get(w, ("",))[0] != hashes[w]]
    print(f"임베딩: 전체 {len(ids)}권 중 새로 계산 {len(todo)}권, 재사용 {len(ids) - len(todo)}권")
    new = dict(zip(todo, embed([texts[w] for w in todo]))) if todo else {}
    vecs = np.stack([new[w] if w in new else old[w][1] for w in ids])
    np.savez(EMB_PATH, ids=np.array(ids), vecs=vecs, hashes=np.array([hashes[w] for w in ids]))
    _load_index.cache_clear()
    return len(ids)


@lru_cache
def _load_index() -> tuple[list[str], np.ndarray]:
    if not EMB_PATH.exists():
        raise SystemExit("임베딩 인덱스가 없습니다. python -m app.recommend --build-index")
    z = np.load(EMB_PATH)
    return list(z["ids"]), z["vecs"]


# ---------- 질의 해석 ----------
def _intent_system() -> str:
    tx = taxonomy()
    lines = []
    for group in ("single", "multi"):
        for dim, values in tx[group].items():
            opts = ", ".join(f"{vid}={v['ko']}" for vid, v in values.items())
            lines.append(f"- {dim}: {opts}")
    return (
        "한국 부모가 자녀에게 읽어줄 영어 그림책을 찾고 있습니다. 요청을 아래 태그 체계로 구조화하세요.\n"
        "- 요청에 명시되었거나 강하게 암시된 것만 채우고, 나머지는 비우세요 (null 또는 빈 리스트).\n"
        "- 나이 → age_band: 0~3세=0-3, 4~6세=4-6, 7~9세=7-9 (한국 나이/만 나이 구분 없이 가까운 쪽).\n"
        "- '잠자리', '자기 전' → themes에 bedtime, mood에 calm 고려.\n"
        "- '영어 처음', '쉬운' → level_band 1 또는 2. '혼자 읽기' → reading_mode=independent.\n"
        "- free_text_en: 요청 전체 의미를 담은 짧은 영어 검색 문장.\n"
        "- 사는 곳이 서울 자치구로 언급되면 gu에 '강남구'처럼 구 이름만. 동 이름(예: 대치동)은 해당 구로 변환.\n"
        "- '남자아이/여자아이'만으로 주제(탈것, 공주 등)를 추측하지 마세요. 성별 고정관념으로 태그를 채우지 않습니다.\n"
        "- '알파벳은 다 배웠다', '영어 처음' → level_band 1. 반복 표현을 원하면 language_features에 repetition.\n"
        "- 그림책 추천 요청이 아니면 is_book_request=false.\n\n태그 체계:\n" + "\n".join(lines)
    )


def parse_intent(query: str):
    return intent_client().structured(_intent_system(), query, QueryIntent, max_tokens=2000)


# ---------- 검색/점수 ----------
@dataclass
class Rec:
    book: BookRecord
    tags: dict
    score: float
    matched: list[str] = field(default_factory=list)
    reason: str = ""
    synopsis: str = ""          # 태깅 때 만든 한국어 요약 (질문 시점 LLM 호출 없음)
    synopsis_source: str = ""
    original: str = ""          # 소개글 원문 그대로 ('원문 보기'로 접어서 표시)
    original_source: str = ""   # 도서관 정보나루 / Open Library / Google Books
    holdings: list[Holding] = field(default_factory=list)
    # 추천 근거 데이터 (화면의 '추천 근거' 패널용): 점수 구성, 감점 내역, 일치 태그의 근거
    detail: dict = field(default_factory=dict)


AGE_ORDER = ["0-3", "4-6", "7-9"]
SOFT_PENALTY = {"format": 0.04, "reading_mode": 0.05, "text_amount": 0.04, "color_palette": 0.03}


def _fit_detail(tags: dict, intent) -> list[tuple[str, float]] | None:
    """하드 조건은 연령(인접 구간까지)만. 나머지는 감점. None = 제외. 반환: [(감점 사유, 감점)]
    '그림책'이라는 말은 형식 지정이 아닌 경우가 많고, 수준 1↔2 차이로 주제가 딱 맞는 책을 버리지 않기 위함."""
    items: list[tuple[str, float]] = []
    if intent.age_band and tags.get("age_band") != intent.age_band:
        gap = abs(AGE_ORDER.index(tags.get("age_band", "4-6")) - AGE_ORDER.index(intent.age_band))
        if gap > 1:
            return None
        items.append((f"연령 다름 (요청 {intent.age_band}, 책 {tags.get('age_band')})", 0.12))
    if intent.level_band:
        diff = abs(int(tags.get("level_band", 3)) - int(intent.level_band))
        if diff > 2:
            return None
        if diff:
            items.append((f"수준 {diff}단계 차이 (요청 {intent.level_band}, 책 {tags.get('level_band')})", 0.07 * diff))
    for dim, w in SOFT_PENALTY.items():
        want = getattr(intent, dim)
        if want and tags.get(dim) != want:
            items.append((f"{ko_label(dim, want)} 요청과 다름 (책: {ko_label(dim, tags.get(dim, '')) or '-'})", w))
    return items


def _fit(tags: dict, intent) -> float | None:
    items = _fit_detail(tags, intent)
    return None if items is None else sum(v for _, v in items)


DIM_WEIGHT = {"themes": 2.0}  # 주제(공룡, 잠자리 등)는 부모 요청의 핵심이라 가중


def _tag_score(tags: dict, intent) -> tuple[float, list[str]]:
    wanted, got, matched = 0.0, 0.0, []
    for dim in TAG_DIMS_FOR_MATCH:
        want = set(getattr(intent, dim))
        if not want:
            continue
        w = DIM_WEIGHT.get(dim, 1.0)
        have = {t["value"] for t in tags.get(dim, [])}
        wanted += w * len(want)
        for v in want & have:
            got += w
            matched.append(ko_label(dim, v))
    for dim in ("color_palette", "text_amount", "reading_mode", "format"):
        want = getattr(intent, dim)
        if want and tags.get(dim) == want:
            matched.append(ko_label(dim, want))
    return (got / wanted if wanted else 0.0), matched


def search(intent, k: int = 5, gu: str | None = None, near: tuple[float, float] | None = None) -> list[Rec]:
    books = {b.work_id: b for b in db.get_books()}
    all_tags = db.get_tags()
    ids, vecs = _load_index()
    qv = embed([intent.free_text_en])[0]
    sims = dict(zip(ids, vecs @ qv))

    recs = []
    for wid in ids:
        if wid not in books or wid not in all_tags:
            continue
        tags = dict(all_tags[wid])
        apply_known(tags, books[wid])  # 데이터셋 수정사항을 재태깅 없이 반영
        pen_items = _fit_detail(tags, intent)
        if pen_items is None:
            continue
        ts, matched = _tag_score(tags, intent)
        sim = float(sims[wid])
        score = W_EMBED * sim + W_TAGS * ts - sum(v for _, v in pen_items)
        detail = {"similarity": sim, "tag_score": ts, "penalties": list(pen_items),
                  "weights": (W_EMBED, W_TAGS), "evidence": _matched_evidence(tags, intent)}
        recs.append(Rec(books[wid], tags, score, matched, detail=detail))

    # 소장 도서관 단계: 상위 후보에 가까운 소장 도서관을 붙이고, 근처에 없으면 감점
    recs.sort(key=lambda r: -r.score)
    for rank, r in enumerate(recs, 1):
        r.detail["rank_before_holdings"] = rank
    gu = gu or getattr(intent, "gu", None)
    hp = provider()
    for r in recs[: k * 3]:
        r.holdings = hp.holders(r.book.isbns, gu=gu, near=near)
        hold_pen = None
        if not r.holdings:
            hold_pen = ("서울 소장 도서관 없음", 0.15)  # 빌릴 수 없는 책은 뒤로
        elif gu and not any(h.gu == gu for h in r.holdings):
            hold_pen = (f"{gu}에 소장 도서관 없음", 0.05)
        elif near and r.holdings[0].distance_km is not None and r.holdings[0].distance_km > 5:
            hold_pen = ("가장 가까운 소장 도서관이 5km 넘게 떨어짐", 0.05)
        if hold_pen:
            r.score -= hold_pen[1]
            r.detail["penalties"].append(hold_pen)
    recs = sorted(recs[: k * 3], key=lambda r: -r.score)
    for r in recs:
        r.detail["final_score"] = r.score
        r.detail["candidates"] = len(sims)
    return recs[:k]


def _matched_evidence(tags: dict, intent) -> list[dict]:
    """요청과 일치한 태그마다 모델이 남긴 근거 문장과 확신도."""
    out = []
    for dim in TAG_DIMS_FOR_MATCH:
        want = set(getattr(intent, dim))
        for t in tags.get(dim, []):
            if t["value"] in want:
                out.append({"tag": ko_label(dim, t["value"]), "evidence": t.get("evidence", ""),
                            "confidence": t.get("confidence")})
    return out


# ---------- 추천 이유 ----------
class _Reason(BaseModel):
    work_id: str
    reason_ko: str


class _Reasons(BaseModel):
    items: list[_Reason]


EXPLAIN_SYSTEM = ("당신은 어린이 영어 그림책 큐레이터입니다. 부모의 요청과 각 책의 태그·근거를 보고, "
                  "왜 이 책이 요청에 맞는지 1~2문장 한국어로 설명하세요. 주어진 정보에 없는 내용은 지어내지 마세요. "
                  "요청과 다른 점이 있으면 솔직하게 짧게 언급하세요.")


def _book_block(r: Rec) -> str:
    t = r.tags
    ev = "; ".join(f"{ko_label(d, x['value'])}: {x['evidence']}" for d in TAG_DIMS_FOR_MATCH for x in t.get(d, [])[:2])
    return (f"[{r.book.work_id}] {r.book.title} / {r.book.author}\n요약: {t.get('summary_ko', '')}\n"
            f"연령 {t.get('age_band')}, 수준 {t.get('level_band')}, 글밥 {ko_label('text_amount', t.get('text_amount', ''))}\n"
            f"일치 태그: {', '.join(r.matched) or '없음'}\n근거: {ev}")


def _explain_one(client, query: str, r: Rec) -> str:
    user = f"부모 요청: {query}\n\n책 목록:\n\n{_book_block(r)}"
    try:
        res = client.structured(EXPLAIN_SYSTEM, user, _Reasons, max_tokens=1000)
        return next((i.reason_ko for i in res.items), "") or r.tags.get("summary_ko", "")
    except Exception:  # noqa: BLE001 — 설명 실패해도 추천은 보여준다
        return r.tags.get("summary_ko", "")


SYNOPSIS_SOURCE_KO = {"data4lib": "도서관 정보나루", "openlibrary": "Open Library", "google": "Google Books"}


def template_reason(r: Rec, intent=None) -> None:
    """LLM 없이 추천 이유를 채운다: 요청과 맞는 점 / 다른 점(감점 사유) + 소개글 원문."""
    t = r.tags
    facts = [ko_label("age_band", t.get("age_band", "")), ko_label("level_band", str(t.get("level_band", ""))),
             ko_label("text_amount", t.get("text_amount", ""))]
    parts = []
    if r.matched:
        parts.append("요청과 맞는 점: " + ", ".join(dict.fromkeys(r.matched)))
    parts.append(" · ".join(f for f in facts if f))
    diffs = [name for name, _ in r.detail.get("penalties", [])]
    if diffs:
        parts.append("참고: " + "; ".join(diffs))
    r.reason = "  \n".join(parts)
    # 한국어 요약(태깅 때 생성)을 먼저 보여주고, 소개글 원문은 '원문 보기'로 접어 둔다
    r.synopsis = t.get("summary_ko", "")
    r.synopsis_source = "AI 요약" if r.synopsis else ""
    r.original = (r.book.description or "").strip()
    r.original_source = SYNOPSIS_SOURCE_KO.get(r.book.desc_source or "", r.book.desc_source or "소개글") \
        if r.original else ""


def explain_iter(query: str, recs: list[Rec]):
    """책마다 추천 이유를 채우고 (순번, 이유)를 내준다.
    EXPLAIN_MODE=template(기본): LLM 호출 없이 즉시. llm: 책마다 동시에 생성 (병렬 ~3초, 2026-11-25 측정)."""
    if not recs:
        return
    for r in recs:
        template_reason(r)  # 줄거리·일치 태그는 llm 모드에서도 같이 보여준다
    if config.EXPLAIN_MODE != "llm":
        for i, r in enumerate(recs):
            yield i, r.reason
        return
    client = explain_client()
    with ThreadPoolExecutor(max_workers=len(recs)) as ex:
        futs = {ex.submit(_explain_one, client, query, r): i for i, r in enumerate(recs)}
        for f in as_completed(futs):
            i = futs[f]
            recs[i].reason = f.result()
            yield i, recs[i].reason


def explain(query: str, recs: list[Rec]) -> None:
    for _ in explain_iter(query, recs):
        pass


def recommend(query: str, k: int = 5, gu: str | None = None,
              near: tuple[float, float] | None = None, with_reasons: bool = True) -> tuple[object, list[Rec]]:
    """with_reasons=False면 추천 이유 없이 바로 반환 (화면에 책을 먼저 띄우고 explain_iter로 채울 때)."""
    intent = parse_intent(query)
    if not intent.is_book_request:
        return intent, []
    recs = search(intent, k, gu=gu, near=near)
    if with_reasons:
        explain(query, recs)
    return intent, recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--build-index", action="store_true")
    ap.add_argument("--gu", help="사용자 자치구 (예: 강남구)")
    ap.add_argument("--near", help="위도,경도 (예: 37.4979,127.0276)")
    args = ap.parse_args()
    if args.build_index:
        print(f"인덱스 생성: {build_index()}권")
        return
    if not args.query:
        ap.error("query 또는 --build-index 필요")
    near = tuple(float(x) for x in args.near.split(",")) if args.near else None
    intent, recs = recommend(args.query, gu=args.gu, near=near)
    print("의도:", intent.model_dump(exclude_defaults=True))
    for i, r in enumerate(recs, 1):
        print(f"\n{i}. {r.book.title} — {r.book.author}  (점수 {r.score:.3f})")
        print(f"   일치: {', '.join(r.matched) or '-'}")
        print(f"   {r.reason}")
        if r.synopsis:
            print(f"   📖 {r.synopsis}")
        if r.original:
            print(f"   원문({r.original_source}): {r.original[:200]}")
        for h in r.holdings:
            dist = f" {h.distance_km:.1f}km" if h.distance_km is not None else ""
            status = {True: "대출 가능", False: "대출 중"}.get(h.loan_available, "대출 여부는 도서관 사이트에서 확인")
            print(f"   📍 {h.name} ({h.gu}{dist}, {h.copies}권 소장) — {status}")
        if not r.holdings:
            print("   📍 서울 소장 정보 없음")


if __name__ == "__main__":
    main()
