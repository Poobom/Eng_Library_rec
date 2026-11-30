"""추천 파이프라인 모델 조합 비교 실험.

같은 질문(eval/queries.yaml)을 조합별로 끝까지(질문 해석 → 검색 → 추천 이유) 돌리고,
첫 번째 조합(기준)과 나머지를 하나씩 블라인드로 채점한다.

조합 표기:  해석모델/이유모델   (하나만 쓰면 두 단계 모두 같은 모델)
  모델 뒤에 #effort, @backend 를 붙일 수 있다.  예) claude-haiku-5-5#high, qwen3:4b@ollama

    python -m eval.compare_models --configs claude-sonnet-5-5 claude-haiku-5-5
    python -m eval.compare_models --judge --configs \
        claude-sonnet-5-5 claude-sonnet-5-5/claude-haiku-5-5 claude-haiku-5-5/claude-sonnet-5-5
"""
from __future__ import annotations

import argparse
import html
import json
import random
import time
from pathlib import Path

import yaml
from pydantic import BaseModel

from app import recommend as R
from app.llm import ClaudeClient, make_client
from app.schemas import ko_label

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "results"

# 100만 토큰당 달러 (입력, 출력) — 2026-11 기준
PRICE = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.00, 20.00),
}
INTENT_FIELDS = ["age_band", "level_band", "reading_mode", "text_amount", "format", "color_palette",
                 "themes", "protagonist", "mood", "language_features", "art_style", "gu", "is_book_request"]


def client_for(spec: str):
    spec, _, backend = spec.partition("@")
    return make_client(backend or "claude", spec)


def _cost(c, before: dict) -> tuple[int, int, float | None]:
    u = getattr(c, "usage", None)
    if u is None:
        return 0, 0, None
    tin, tout = u["input_tokens"] - before.get("input_tokens", 0), u["output_tokens"] - before.get("output_tokens", 0)
    p = PRICE.get(c.model)
    return tin, tout, ((tin * p[0] + tout * p[1]) / 1e6 if p else None)


def run_one(config: str, query: str, k: int, gu: str) -> dict:
    i_spec, _, e_spec = config.partition("/")
    ic, ec = client_for(i_spec), client_for(e_spec or i_spec)
    R.intent_client, R.explain_client = (lambda: ic), (lambda: ec)
    t0 = time.perf_counter()
    try:
        intent, recs = R.recommend(query, k=k, gu=gu, with_reasons=False)
        t1 = time.perf_counter()
        R.explain(query, recs)
        err = None
    except Exception as e:  # noqa: BLE001
        intent, recs, err, t1 = None, [], f"{type(e).__name__}: {e}", time.perf_counter()
    t2 = time.perf_counter()
    ci, ce = _cost(ic, {}), _cost(ec, {})
    usd = None if ci[2] is None or ce[2] is None else round(ci[2] + ce[2], 5)
    return {
        "intent": intent.model_dump() if intent else None,
        "books": [{"work_id": r.book.work_id, "title": r.book.title, "author": r.book.author,
                   "matched": r.matched, "reason": r.reason, "score": round(r.score, 3)} for r in recs],
        "sec_books": round(t1 - t0, 1), "sec_total": round(t2 - t0, 1),
        "input_tokens": ci[0] + ce[0], "output_tokens": ci[1] + ce[1], "usd": usd, "error": err,
    }


def intent_agreement(a: dict | None, b: dict | None) -> float | None:
    if not a or not b:
        return None
    same = 0
    for f in INTENT_FIELDS:
        va, vb = a.get(f), b.get(f)
        if isinstance(va, list):
            va, vb = sorted(va or []), sorted(vb or [])
        same += va == vb
    return same / len(INTENT_FIELDS)


# ---------- 블라인드 채점 (LLM judge) ----------
class _Score(BaseModel):
    relevance_1to5: int        # 추천 책들이 요청에 얼마나 맞나
    reason_quality_1to5: int   # 추천 이유가 정확·구체·자연스러운 한국어인가
    unsupported_claims: int    # 주어진 정보에 없는 내용을 단정한 횟수
    likely_false_claims: int   # 그중 실제 책 내용과 다를 가능성이 높은 것
    comment_ko: str


class _Judge(BaseModel):
    A: _Score
    B: _Score
    better: str  # "A" | "B" | "tie"


JUDGE_SYS = ("어린이 영어 그림책 추천 품질 평가자입니다. 각 책에 대해 추천 시스템이 받은 정보(요약, 연령, 수준, 글밥, 일치 태그, 근거)를 "
             "함께 줍니다. A와 B 각각 요청 적합도(relevance), 추천 이유 품질(정확·구체·자연스러운 한국어, reason_quality)을 1~5로 채점하고, "
             "추천 이유가 주어진 정보에 없는 내용을 단정한 횟수(unsupported_claims)와 그중 실제 책 내용과 다를 가능성이 높은 것의 수"
             "(likely_false_claims, 당신의 지식 기준)를 세세요. 길이가 길다고 점수를 더 주지 마세요. better는 A, B, tie 중 하나.")


def _fmt(res: dict, tags: dict) -> str:
    if res["error"]:
        return f"(오류: {res['error']})"
    if not res["books"]:
        return "(추천 없음)"
    out = []
    for i, b in enumerate(res["books"], 1):
        t = tags.get(b["work_id"], {})
        ev = "; ".join(f"{ko_label(d, x['value'])}: {x['evidence']}" for d in R.TAG_DIMS_FOR_MATCH for x in t.get(d, [])[:2])
        out.append(f"{i}. {b['title']} / {b['author']}\n   요약: {t.get('summary_ko', '')}\n"
                   f"   연령 {t.get('age_band')}, 수준 {t.get('level_band')}, 글밥 {ko_label('text_amount', t.get('text_amount', ''))}\n"
                   f"   일치 태그: {', '.join(b['matched']) or '없음'}\n   근거: {ev}\n   ▶ 추천 이유: {b['reason']}")
    return "\n".join(out)


def judge(jclient, query: str, a: dict, b: dict, tags: dict) -> _Judge:
    user = f"부모 요청: {query}\n\n[A]\n{_fmt(a, tags)}\n\n[B]\n{_fmt(b, tags)}"
    return jclient.structured(JUDGE_SYS, user, _Judge, max_tokens=6000)


# ---------- 사람용 블라인드 HTML (기준 vs 각 조합) ----------
def write_html(path: Path, rows: list[dict], base: str, other: str, rng: random.Random) -> None:
    cards, key = [], []
    for i, row in enumerate(rows):
        order = [base, other]
        rng.shuffle(order)
        key.append(order)
        cols = []
        for label, m in zip("AB", order):
            res = row["results"][m]
            items = "".join(f"<li><b>{html.escape(b['title'])}</b> <span class=a>{html.escape(b['author'])}</span>"
                            f"<div class=r>{html.escape(b['reason'])}</div></li>" for b in res["books"]) \
                or f"<li>{html.escape(res['error'] or '추천 없음')}</li>"
            cols.append(f"<div class=col><h3>{label}</h3><ol>{items}</ol></div>")
        radios = "".join(f'<label><input type=radio name=q{i} value="{v}"> {t}</label>'
                         for v, t in (("A", "A가 낫다"), ("B", "B가 낫다"), ("tie", "비슷하다")))
        cards.append(f"<section><h2>Q{i + 1}. {html.escape(row['query'])}</h2><div class=cols>{''.join(cols)}</div>"
                     f"<div class=pick>{radios}</div></section>")
    path.write_text(f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>추천 품질 블라인드 비교</title>
<style>
body{{font-family:"Malgun Gothic",system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px 16px 80px;line-height:1.6;background:#f7f8f6;color:#1d2a2e}}
section{{background:#fff;border:1px solid #dde2de;border-radius:10px;padding:16px;margin:16px 0}}
h2{{font-size:17px;margin:0 0 10px}} h3{{margin:0 0 6px;font-size:15px}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} @media(max-width:700px){{.cols{{grid-template-columns:1fr}}}}
.col{{min-width:0;background:#f3f6f4;border-radius:8px;padding:10px 12px}} ol{{padding-left:18px;margin:0}} li{{margin:6px 0}}
.a{{color:#6b7774;font-size:13px}} .r{{font-size:14px}} .pick{{display:flex;gap:16px;margin-top:10px;flex-wrap:wrap}}
button{{font-size:15px;padding:8px 16px;border-radius:8px;border:1px solid #2f6b57;background:#2f6b57;color:#fff;cursor:pointer}}
#out{{white-space:pre-wrap;background:#fff;border:1px solid #dde2de;padding:12px;border-radius:8px}}
</style>
<h1>추천 품질 블라인드 비교</h1>
<p>각 질문에서 A와 B 중 더 좋은 추천을 고르세요. A/B가 어떤 설정인지는 질문마다 무작위로 섞여 있습니다. 다 고른 뒤 맨 아래 버튼을 누르면 결과가 나옵니다.</p>
{''.join(cards)}
<button id=go>결과 보기</button><pre id=out></pre>
<script>
const KEY={json.dumps(key)};
document.getElementById('go').onclick=()=>{{
  const win={{}}; let done=0;
  KEY.forEach((order,i)=>{{const c=document.querySelector('input[name=q'+i+']:checked'); if(!c) return; done++;
    const w=c.value==='tie'?'비슷함':order[c.value==='A'?0:1]; win[w]=(win[w]||0)+1;}});
  document.getElementById('out').textContent='응답 '+done+'/'+KEY.length+'\\n'+Object.entries(win).map(([k,v])=>k+': '+v).join('\\n');
}};
</script>""", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["claude-sonnet-5-5", "claude-haiku-5-5"],
                    help="첫 번째가 기준. 해석모델/이유모델 형식")
    ap.add_argument("--queries", default=str(ROOT / "eval" / "queries.yaml"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--gu", default="강남구")
    ap.add_argument("--judge", action="store_true", help="Opus 5.5로 기준 대비 블라인드 채점")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    queries = yaml.safe_load(Path(args.queries).read_text(encoding="utf-8"))
    if args.limit:
        queries = queries[: args.limit]
    base, others = args.configs[0], args.configs[1:]
    jclient = ClaudeClient("claude-opus-5-5") if args.judge else None
    tags = R.db.get_tags()
    rng = random.Random(args.seed)
    R.embed(["warm up"])  # 임베딩 모델 로딩 시간이 지연시간에 섞이지 않도록
    rows = []
    for i, q in enumerate(queries, 1):
        res = {c: run_one(c, q, args.k, args.gu) for c in args.configs}
        row = {"query": q, "results": res, "vs_base": {}}
        base_ids = {x["work_id"] for x in res[base]["books"]}
        for o in others:
            cmp = {"intent_agreement": intent_agreement(res[base]["intent"], res[o]["intent"]),
                   "top_overlap": len(base_ids & {x["work_id"] for x in res[o]["books"]})}
            if jclient:
                order = [base, o]
                rng.shuffle(order)
                try:
                    j = judge(jclient, q, res[order[0]], res[order[1]], tags)
                    cmp["judge"] = {order[0]: j.A.model_dump(), order[1]: j.B.model_dump(),
                                    "better": {"A": order[0], "B": order[1]}.get(j.better, "tie")}
                except Exception as e:  # noqa: BLE001
                    cmp["judge"] = {"error": str(e)}
            row["vs_base"][o] = cmp
        rows.append(row)
        print(f"[{i}/{len(queries)}] {q[:28]}… " + " | ".join(
            f"{c}: 책 {res[c]['sec_books']}s 전체 {res[c]['sec_total']}s ${res[c]['usd']}" for c in args.configs), flush=True)

    per = {}
    for c in args.configs:
        rs = [r["results"][c] for r in rows]
        n = len(rs)
        per[c] = {"errors": sum(1 for x in rs if x["error"]),
                  "avg_sec_books": round(sum(x["sec_books"] for x in rs) / n, 1),
                  "avg_sec_total": round(sum(x["sec_total"] for x in rs) / n, 1),
                  "avg_usd": round(sum(x["usd"] or 0 for x in rs) / n, 5)}
    vs = {}
    for o in others:
        cm = [r["vs_base"][o] for r in rows]
        js = [x["judge"] for x in cm if "judge" in x and "error" not in x["judge"]]

        def avg(m, f, js=js):
            return round(sum(j[m][f] for j in js) / len(js), 2) if js else None

        def tot(m, f, js=js):
            return sum(j[m][f] for j in js) if js else None

        vs[o] = {"intent_agreement_avg": round(sum(x["intent_agreement"] or 0 for x in cm) / len(cm), 3),
                 "top_overlap_avg": round(sum(x["top_overlap"] for x in cm) / len(cm), 2)}
        if js:
            vs[o].update({
                "wins": {"기준": sum(j["better"] == base for j in js), "비교": sum(j["better"] == o for j in js),
                         "비김": sum(j["better"] == "tie" for j in js)},
                "relevance": {"기준": avg(base, "relevance_1to5"), "비교": avg(o, "relevance_1to5")},
                "reason_quality": {"기준": avg(base, "reason_quality_1to5"), "비교": avg(o, "reason_quality_1to5")},
                "unsupported_claims": {"기준": tot(base, "unsupported_claims"), "비교": tot(o, "unsupported_claims")},
                "likely_false": {"기준": tot(base, "likely_false_claims"), "비교": tot(o, "likely_false_claims")},
            })
    summary = {"base": base, "n": len(rows), "per_config": per, "vs_base": vs}
    if jclient:
        summary["judge_usd"] = round((jclient.usage["input_tokens"] * 4 + jclient.usage["output_tokens"] * 20) / 1e6, 3)

    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M")
    (OUT / f"compare-{stamp}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    for j, o in enumerate(others, 1):
        write_html(OUT / f"compare-{stamp}-blind{j}.html", rows, base, o, rng)
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"\n결과: eval/results/compare-{stamp}.json  (사람 비교용: compare-{stamp}-blind*.html)")


if __name__ == "__main__":
    main()
