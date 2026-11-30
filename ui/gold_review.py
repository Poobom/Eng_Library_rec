"""골드셋 검수 화면 — 사람이 정답 태그를 매긴다.

    .\.venv\Scripts\streamlit run ui/gold_review.py

- 표본은 eval/gold_sample.json 에 고정 (형태별 비율 + 소개글 유무가 섞이게 추출)
- 저장하면 eval/gold.jsonl 에 책 단위로 덮어쓴다 (중간에 꺼도 이어서 가능)
- 'AI 초안 보기'를 끄면 모델 답을 보지 않고 매긴다 (모델 답에 끌려가는 것 방지)
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import config, db  # noqa: E402
from app.schemas import MULTI_DIMS, SINGLE_DIMS, taxonomy  # noqa: E402
from app.tagger import sample_gold  # noqa: E402

GOLD = ROOT / "eval" / "gold.jsonl"
SAMPLE = ROOT / "eval" / "gold_sample.json"
UNKNOWN = "(판단 불가)"
DIM_KO = {
    "age_band": "연령", "reading_mode": "읽기 방식", "level_band": "수준", "text_amount": "글밥", "format": "형태",
    "color_palette": "색감", "themes": "주제", "protagonist": "주인공", "mood": "분위기",
    "language_features": "언어 특징", "art_style": "그림체",
}

st.set_page_config(page_title="골드셋 검수", page_icon="✅", layout="wide")
tx = taxonomy()


def load_gold() -> dict[str, dict]:
    if not GOLD.exists():
        return {}
    with open(GOLD, encoding="utf-8") as f:
        return {(r := json.loads(x))["work_id"]: r for x in f if x.strip()}


def save_gold(rec: dict) -> None:
    gold = load_gold()
    gold[rec["work_id"]] = rec
    with open(GOLD, "w", encoding="utf-8") as f:
        for r in gold.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_sample(n: int) -> list[str]:
    if SAMPLE.exists():
        return json.loads(SAMPLE.read_text(encoding="utf-8"))
    ids = sample_gold(n)
    SAMPLE.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    return ids


books = {b.work_id: b for b in db.get_books()}
ai_tags = db.get_tags(config.TAG_MODEL, config.PROMPT_VERSION) or db.get_tags()

with st.sidebar:
    st.header("골드셋 검수")
    n = st.number_input("표본 수", 20, 200, 60, step=10)
    ids = [w for w in load_sample(int(n)) if w in books]
    if st.button("표본 새로 뽑기 (기존 표본 버림)"):
        SAMPLE.unlink(missing_ok=True)
        st.rerun()
    gold = load_gold()
    done = [w for w in ids if w in gold]
    st.progress(len(done) / max(1, len(ids)), text=f"{len(done)} / {len(ids)}권 완료")
    show_ai = st.toggle("AI 초안 보기", value=True,
                        help="켜면 모델 답이 미리 채워져 빠르지만, 모델 답에 끌려갈 수 있습니다. 처음 10권은 꺼 보세요.")
    if "idx" not in st.session_state:
        st.session_state.idx = next((i for i, w in enumerate(ids) if w not in gold), 0)
    labels = [("✅ " if w in gold else "⬜ ") + books[w].title[:40] for w in ids]
    st.session_state.idx = st.selectbox("책 이동", range(len(ids)), index=st.session_state.idx,
                                        format_func=lambda i: f"{i + 1}. {labels[i]}")
    st.caption(f"태그 버전: {config.PROMPT_VERSION} · 저장 위치: eval/gold.jsonl")

if not ids:
    st.warning("태깅된 책이 없습니다. 먼저 python -m app.tagger 를 실행하세요.")
    st.stop()

wid = ids[st.session_state.idx]
b, ai = books[wid], ai_tags.get(wid, {})
prev = gold.get(wid)
if st.session_state.get("_shown") != wid:
    st.session_state._shown, st.session_state._t0 = wid, time.time()

# ---------- 책 정보 ----------
c1, c2 = st.columns([1, 2])
with c1:
    if b.cover_path and (ROOT / b.cover_path).exists():
        st.image(str(ROOT / b.cover_path), width="stretch")
    elif b.cover_url:
        st.image(b.cover_url, width="stretch")
with c2:
    st.subheader(b.title)
    st.caption(" · ".join(x for x in [b.author, b.series, str(b.published_year or "")] if x))
    q = urllib.parse.quote_plus(f"{b.title} {b.author}")
    st.markdown(f"내용 확인: [유튜브 낭독 영상](https://www.youtube.com/results?search_query={q}+read+aloud) · "
                f"[구글 책](https://www.google.com/search?tbm=bks&q={q}) · "
                f"[Open Library](https://openlibrary.org/search?q={q})")
    st.write(b.description or "_소개글 없음_")
    if b.notes:
        st.caption(f"메모: {b.notes}")
    if show_ai and ai.get("summary_ko"):
        st.info(f"AI 요약: {ai['summary_ko']}")

st.divider()


def _default_single(dim: str):
    if prev:
        v = prev["tags"].get(dim)
        return UNKNOWN if dim in prev.get("skip", []) or not v else v
    return ai.get(dim) if show_ai else None


def _default_multi(dim: str) -> list[str]:
    if prev:
        return [x["value"] for x in prev["tags"].get(dim, [])]
    return [x["value"] for x in ai.get(dim, [])] if show_ai else []


# ---------- 입력 ----------
with st.form(f"f-{wid}"):
    st.markdown("**한 가지만 고르는 항목**")
    cols = st.columns(3)
    single = {}
    for i, dim in enumerate(SINGLE_DIMS):
        opts = [UNKNOWN, *tx["single"][dim].keys()]
        d = _default_single(dim)
        single[dim] = cols[i % 3].selectbox(
            DIM_KO.get(dim, dim), opts, index=opts.index(d) if d in opts else None, placeholder="선택",
            format_func=lambda v, dim=dim: v if v == UNKNOWN else f"{tx['single'][dim][v]['ko']} ({v})", key=f"{wid}-{dim}")

    st.markdown("**해당하는 것을 모두 고르는 항목** (확실한 것만. 애매하면 빼거나 '판단 불가')")
    multi, skip = {}, []
    for dim in MULTI_DIMS:
        vals = list(tx["multi"][dim].keys())
        a, bcol = st.columns([5, 1])
        multi[dim] = a.multiselect(DIM_KO.get(dim, dim), vals, default=[v for v in _default_multi(dim) if v in vals],
                                   format_func=lambda v, dim=dim: tx["multi"][dim][v]["ko"], key=f"{wid}-{dim}")
        if bcol.checkbox("판단 불가", value=bool(prev and dim in prev.get("skip", [])), key=f"{wid}-{dim}-skip"):
            skip.append(dim)
        if show_ai and ai.get(dim):
            a.caption(" · ".join(f"{tx['multi'][dim].get(x['value'], {}).get('ko', x['value'])} {x['confidence']:.1f}: {x['evidence']}"
                                 for x in ai[dim]))

    split = st.radio("용도", ["eval", "fewshot"], horizontal=True,
                     index=1 if prev and prev.get("split") == "fewshot" else 0,
                     format_func=lambda s: "평가용 (기본)" if s == "eval" else "태깅 예시로 사용 (평가에서 제외, 2~3권만)")
    note = st.text_input("메모 (애매했던 점, 태그 체계에 없는 특징 등)", value=prev.get("note", "") if prev else "")
    saved = st.form_submit_button("저장하고 다음 책 →", type="primary")

if saved:
    missing = [DIM_KO[d] for d, v in single.items() if v is None]
    if missing:
        st.error("선택하지 않은 항목이 있어요: " + ", ".join(missing) + " (모르면 '판단 불가'를 고르세요)")
        st.stop()
    tags = {d: (None if v == UNKNOWN else v) for d, v in single.items()}
    tags.update({d: [{"value": v} for v in vs] for d, vs in multi.items()})
    rec = {"work_id": wid, "title": b.title, "tags": tags,
           "skip": skip + [d for d, v in single.items() if v == UNKNOWN],
           "split": split, "note": note, "ai_shown": show_ai,
           "seconds": round(time.time() - st.session_state._t0), "reviewed_at": time.strftime("%Y-%m-%d %H:%M")}
    save_gold(rec)
    gold = load_gold()
    nxt = next((i for i, w in enumerate(ids) if w not in gold), None)
    st.session_state.idx = nxt if nxt is not None else st.session_state.idx
    st.toast("저장했어요" if nxt is not None else "모든 표본을 검수했어요! 🎉")
    st.rerun()
