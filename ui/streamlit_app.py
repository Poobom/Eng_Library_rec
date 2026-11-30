"""영어 그림책 추천 MVP — Streamlit 채팅 UI.

    streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import db  # noqa: E402
from app import config  # noqa: E402
from app.recommend import explain_iter, recommend, template_reason  # noqa: E402
from app.schemas import ko_label  # noqa: E402

st.set_page_config(page_title="영어 그림책 추천", page_icon="📚", layout="wide")

with st.sidebar:
    st.header("설정")
    k = st.slider("추천 권수", 3, 8, 5)
    gus = sorted({lib["gu"] for lib in db.get_libraries()})
    gu = st.selectbox("사는 곳 (자치구)", gus, index=gus.index("강남구") if "강남구" in gus else 0)
    st.caption("시범 서비스: 강남구 도서관 장서 기준 · 대출 가능 여부는 책마다 버튼을 눌러 확인 (정보나루 전날 기준)")
    st.caption("예시: 5살 아들, 공룡 좋아해요. 잠자리에서 읽어줄 짧고 따뜻한 책, 수채화 그림이면 좋겠어요.")
    st.caption(f"데이터셋 도서 {len(db.get_books())}권")

st.title("📚 우리 아이 영어 그림책 찾기")

if "history" not in st.session_state:
    st.session_state.history = []  # [(query, intent, recs)]
    st.session_state.loan = {}     # work_id -> {lib_id: 상태 문구}
    st.session_state.co = {}       # work_id -> 함께 빌린 책 목록


def render_book(query: str, turn: int, idx: int, rec):
    """책 카드를 그리고, 추천 이유 자리(placeholder)를 돌려준다."""
    b, t = rec.book, rec.tags
    c1, c2 = st.columns([1, 3])
    with c1:
        if b.cover_path and (ROOT / b.cover_path).exists():
            st.image(str(ROOT / b.cover_path), width="stretch")
        elif b.cover_url:
            st.image(b.cover_url, width="stretch")
    with c2:
        st.subheader(f"{b.title}")
        meta = [b.author]
        if b.series:
            meta.append(b.series)
        if b.published_year:
            meta.append(str(b.published_year))
        if b.ar_level is not None:
            meta.append(f"AR {b.ar_level}")
        if b.lexile is not None:
            meta.append("Lexile BR" if b.lexile == 0 else f"Lexile {b.lexile}L")
        st.caption(" · ".join(meta))
        reason_slot = st.empty()
        if rec.reason:
            reason_slot.write(rec.reason)
        else:
            reason_slot.caption("✍️ 추천 이유를 쓰는 중...")
        render_synopsis(rec)
        chips = [ko_label("age_band", t["age_band"]), ko_label("level_band", t["level_band"]),
                 ko_label("text_amount", t["text_amount"]), ko_label("format", t["format"])]
        chips += [ko_label("art_style", x["value"]) for x in t.get("art_style", [])[:2]]
        chips += [ko_label("themes", x["value"]) for x in t.get("themes", [])[:3]]
        st.markdown(" ".join(f"`{c}`" for c in chips))
        if rec.matched:
            st.caption("요청과 일치: " + ", ".join(rec.matched))

        loan = st.session_state.loan.get(b.work_id, {})
        if rec.holdings:
            for h in rec.holdings:
                dist = f" · {h.distance_km:.1f}km" if h.distance_km is not None else ""
                link = f"[{h.name}]({h.homepage})" if h.homepage else h.name
                st.markdown(f"📍 {link} ({h.gu}{dist}, {h.copies}권 소장) — {loan.get(h.lib_id, '')}")
            if loan.get("_note"):
                st.caption(loan["_note"])
        else:
            st.caption("📍 시범 지역 도서관에 소장 정보가 없어요")

        key = f"{turn}-{idx}-{b.work_id}"
        c_loan, c_co, c_up, c_down = st.columns([3, 3, 1, 1])
        if rec.holdings and c_loan.button("📗 대출 가능 여부 확인", key=f"loan-{key}",
                                          help="정보나루에서 조회합니다 (전날 기준). 누를 때만 조회해 API 사용량을 아낍니다."):
            check_loans(b.work_id, rec.holdings)
            st.rerun()
        if c_co.button("👥 함께 빌린 책", key=f"co-{key}", help="이 책을 빌린 사람들이 함께 빌린 책 (전국 공공도서관 대출 데이터)"):
            load_co_loans(b.work_id, b.isbns)
            st.rerun()
        if c_up.button("👍", key=f"up-{key}"):
            db.add_feedback(query, b.work_id, 1)
            st.toast("고마워요! 반영할게요.")
        if c_down.button("👎", key=f"down-{key}"):
            db.add_feedback(query, b.work_id, -1)
            st.toast("다음 추천에 참고할게요.")

        co = st.session_state.co.get(b.work_id)
        if co is not None:
            render_co_loans(co)
        render_evidence(rec)
    st.divider()
    return reason_slot


def render_synopsis(rec) -> None:
    """한국어 요약을 먼저 보여주고, 소개글 원문은 고치지 않고 '원문 보기'에 접어 둔다."""
    if rec.synopsis:
        st.markdown(f"**📖 줄거리** <span style='color:gray;font-size:0.8em'>{rec.synopsis_source}</span>",
                    unsafe_allow_html=True)
        st.caption(rec.synopsis)
    if rec.original:
        if rec.synopsis:
            with st.expander(f"원문 보기 (출처: {rec.original_source})"):
                st.caption(rec.original)
        else:  # 요약이 없으면 원문을 바로 보여준다
            st.markdown(f"**📖 줄거리** <span style='color:gray;font-size:0.8em'>출처: {rec.original_source}</span>",
                        unsafe_allow_html=True)
            st.caption(rec.original)
    elif rec.synopsis:
        st.caption("※ 소개글이 없어 제목·표지 정보로 만든 요약이에요. 실제 내용과 다를 수 있어요.")


# ---------- 대출 가능 여부 / 함께 빌린 책 (버튼을 눌렀을 때만 정보나루 호출) ----------
def check_loans(work_id: str, holdings) -> None:
    from app.data4lib import Data4LibError, loan_status
    out: dict[str, str] = {}
    for h in holdings:
        if not h.lib_code:
            out[h.lib_id] = "도서관 코드 없음"
            continue
        try:
            s = loan_status(h.isbns, h.lib_code)
            out[h.lib_id] = ("✅ 대출 가능" if s["available"] else "⏳ 대출 중") if s["has_book"] else "❔ 정보나루에서 소장 확인 안 됨"
        except Data4LibError as e:
            out[h.lib_id] = "조회 실패"
            out["_note"] = f"⚠️ {e}"
            break
    out.setdefault("_note", "대출 가능 여부는 정보나루 전날 기준입니다. 정확한 상태는 도서관 홈페이지에서 확인하세요.")
    st.session_state.loan[work_id] = out


@st.cache_resource
def _isbn_to_book() -> dict:
    return {i: bk for bk in db.get_books() for i in bk.isbns}


def load_co_loans(work_id: str, isbns: list[str]) -> None:
    from app.data4lib import Data4LibError, co_loans
    try:
        st.session_state.co[work_id] = co_loans(isbns)
    except Data4LibError as e:
        st.session_state.co[work_id] = {"error": str(e)}


def render_co_loans(co) -> None:
    with st.container(border=True):
        st.markdown("**👥 이 책을 빌린 사람들이 함께 빌린 책**")
        if isinstance(co, dict):
            st.caption(f"⚠️ 불러오지 못했어요: {co['error']}")
            return
        if not co:
            st.caption("함께 대출된 책 정보가 없어요.")
            return
        ours = _isbn_to_book()
        for c in co:
            mine = ours.get(c["isbn13"])
            mark = " ⭐ 추천 목록에 있는 책" if mine else ""
            st.markdown(f"- {c['title']} / {c['author']}{mark}")
        st.caption("출처: 도서관 정보나루 대출 데이터 (전국 공공도서관). 한글책이 섞여 있을 수 있어요.")


def render_evidence(rec) -> None:
    d = rec.detail
    if not d:
        return
    with st.expander("🔎 추천 근거 데이터"):
        we, wt = d["weights"]
        rows = [("의미 유사도", f"{d['similarity']:.3f}", f"× {we} = +{we * d['similarity']:.3f}"),
                ("태그 일치 점수", f"{d['tag_score']:.2f}", f"× {wt} = +{wt * d['tag_score']:.3f}")]
        rows += [(f"감점: {name}", "", f"−{v:.2f}") for name, v in d["penalties"]]
        rows.append(("최종 점수", "", f"**{d.get('final_score', rec.score):.3f}**"))
        st.markdown("| 항목 | 값 | 점수 |\n|---|---|---|\n" + "\n".join(f"| {a} | {b_} | {c} |" for a, b_, c in rows))
        st.caption(f"후보 {d.get('candidates', '?')}권 중 소장 정보 반영 전 {d.get('rank_before_holdings', '?')}위")
        if d.get("evidence"):
            st.markdown("**요청과 일치한 태그의 근거** (태깅 모델이 남긴 근거 · 확신도)")
            for e in d["evidence"]:
                conf = f"{e['confidence']:.1f}" if isinstance(e.get("confidence"), (int, float)) else "-"
                st.markdown(f"- **{e['tag']}** — {e['evidence']} · 확신도 {conf}")
        b = rec.book
        loans = next((p.split(": ")[1] for p in (b.notes or "").split("; ") if p.startswith("loans: ")), "-")
        st.markdown(f"**책 데이터** · 소개글 {len(b.description)}자 (출처: {b.desc_source or '-'}) · "
                    f"태깅용 표지: {b.cover_source or '없음'} · 강남구 대출 {loans}회")


def render_intent(intent) -> None:
    if intent is None:
        return
    with st.expander("🧭 질문을 이렇게 이해했어요"):
        data = intent.model_dump(exclude_defaults=True)
        lines = []
        for k_, v in data.items():
            if k_ in ("is_book_request", "free_text_en"):
                continue
            vals = v if isinstance(v, list) else [v]
            lines.append(f"- **{k_}**: " + ", ".join(ko_label(k_, str(x)) or str(x) for x in vals))
        st.markdown("\n".join(lines) or "- (특별한 조건 없음)")
        st.caption(f"검색 문장: {getattr(intent, 'free_text_en', '')}")


for turn, (q, intent, recs) in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        if not recs:
            st.write("그림책 추천과 관련된 요청을 말씀해 주세요. (예: 아이 나이, 좋아하는 것, 원하는 분위기)")
        else:
            render_intent(intent)
        for i, r in enumerate(recs):
            render_book(q, turn, i, r)

query = st.chat_input("아이에 대해, 원하는 책에 대해 자유롭게 적어주세요")
if query:
    with st.chat_message("user"):
        st.write(query)
    with st.chat_message("assistant"):
        with st.spinner("책을 고르는 중..."):
            try:
                intent, recs = recommend(query, k, gu=gu, with_reasons=False)  # 책부터 빨리 보여준다
                for r in recs:
                    template_reason(r)  # LLM 없이 즉시: 일치 태그 + 줄거리
            except SystemExit as e:  # 인덱스 미생성 등
                st.error(str(e))
                st.stop()
        turn = len(st.session_state.history)
        if not recs:
            st.write("그림책 추천과 관련된 요청을 말씀해 주세요. (예: 아이 나이, 좋아하는 것, 원하는 분위기)")
        if recs:
            render_intent(intent)
        slots = [render_book(query, turn, i, r) for i, r in enumerate(recs)]
        if config.EXPLAIN_MODE == "llm":  # 선택: Sonnet 문장으로 바꿔 쓰기 (책마다 동시에, 끝나는 대로)
            for i, reason in explain_iter(query, recs):
                slots[i].write(reason)
    st.session_state.history.append((query, intent, recs))
    st.rerun()
