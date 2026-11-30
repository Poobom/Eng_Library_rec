"""정보나루(도서관 정보나루) Open API 클라이언트 — 캐시 + 일일 호출 수 관리.

    python -m app.data4lib libcodes          # 서울 도서관의 정보나루 libCode를 libraries 테이블에 채움
    python -m app.data4lib exist 9780399226908 [lib_id]
    python -m app.data4lib coloan 9780399226908
    python -m app.data4lib usage             # 오늘 호출 수

- 같은 요청은 캐시를 쓴다: 대출 가능 여부(bookExist)는 하루, 함께 대출된 책(usageAnalysisList)은 30일.
- 정보나루는 IP 미등록 시 하루 500건 제한 (IP 등록 후 상향). DATA4LIB_DAILY_LIMIT(기본 5000)에 도달하면 호출하지 않는다.
- 대출 가능 여부는 정보나루 특성상 '전날 기준' 데이터다.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime, timedelta

import requests

from app import config, db
from app.libraries import norm_name

BASE = "http://data4library.kr/api/"
DAILY_LIMIT = int(os.getenv("DATA4LIB_DAILY_LIMIT", "5000"))  # IP 등록 후 기준. 미등록이면 480으로
TTL = {"bookExist": timedelta(days=1), "usageAnalysisList": timedelta(days=30), "libSrch": timedelta(days=30)}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_cache (key TEXT PRIMARY KEY, data TEXT, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS api_usage (day TEXT, api TEXT, calls INTEGER, PRIMARY KEY (day, api));
"""


class Data4LibError(RuntimeError):
    pass


def _init() -> None:
    with db.connect() as c:
        c.executescript(_SCHEMA)


def calls_today() -> int:
    _init()
    with db.connect() as c:
        r = c.execute("SELECT COALESCE(SUM(calls),0) FROM api_usage WHERE day=?", (date.today().isoformat(),)).fetchone()
        return int(r[0])


def call(api: str, **params) -> dict:
    """캐시 우선 호출. 한도 초과·오류 시 Data4LibError."""
    if not config.DATA4LIB_KEY:
        raise Data4LibError("DATA4LIB_KEY가 .env에 없습니다.")
    _init()
    key = api + "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
    with db.connect() as c:
        row = c.execute("SELECT data, fetched_at FROM api_cache WHERE key=?", (key,)).fetchone()
    if row and datetime.now() - datetime.fromisoformat(row["fetched_at"]) < TTL.get(api, timedelta(days=1)):
        return json.loads(row["data"])
    if calls_today() >= DAILY_LIMIT:
        raise Data4LibError(f"오늘 정보나루 호출 한도({DAILY_LIMIT}건)에 도달했습니다. 내일 다시 시도하거나 IP를 등록하세요.")
    try:
        r = requests.get(BASE + api, params={"authKey": config.DATA4LIB_KEY, "format": "json", **params}, timeout=15)
        res = r.json().get("response", {})
    except (requests.RequestException, ValueError) as e:
        raise Data4LibError(f"정보나루 연결 실패: {e}") from e
    with db.connect() as c:
        c.execute("INSERT INTO api_usage VALUES (?,?,1) ON CONFLICT(day, api) DO UPDATE SET calls=calls+1",
                  (date.today().isoformat(), api))
    if "error" in res:
        raise Data4LibError(str(res["error"]))
    with db.connect() as c:
        c.execute("INSERT OR REPLACE INTO api_cache VALUES (?,?,?)",
                  (key, json.dumps(res, ensure_ascii=False), datetime.now().isoformat(timespec="seconds")))
    return res


# ---------- 도서관 코드 ----------
def sync_lib_codes(region: str = "11") -> int:
    """libSrch로 정보나루 libCode를 받아 이름으로 매칭해 libraries.lib_code를 채운다."""
    libs = db.get_libraries()
    found, page = [], 1
    while True:
        res = call("libSrch", region=region, pageNo=page, pageSize=300)
        found += [x["lib"] for x in res.get("libs", [])]
        if len(found) >= int(res.get("numFound", 0)) or not res.get("libs"):
            break
        page += 1
    by_name: dict[str, str] = {}
    for l in found:
        by_name.setdefault(norm_name(l["libName"]), l["libCode"])
    n = 0
    with db.connect() as c:
        for lib in libs:
            code = by_name.get(norm_name(lib["name"]))
            if code and code != lib.get("lib_code"):
                c.execute("UPDATE libraries SET lib_code=? WHERE lib_id=?", (code, lib["lib_id"]))
                n += 1
    return n


# ---------- 대출 가능 여부 ----------
def loan_status(isbns: list[str], lib_code: str) -> dict:
    """{'has_book': bool, 'available': bool|None, 'isbn': str} — 전날 기준.
    도서관이 가진 판(ISBN)을 찾을 때까지 최대 3개 ISBN을 확인한다."""
    for isbn in isbns[:3]:
        res = call("bookExist", libCode=lib_code, isbn13=isbn)
        r = res.get("result", {})
        if r.get("hasBook") == "Y":
            return {"has_book": True, "available": r.get("loanAvailable") == "Y", "isbn": isbn}
    return {"has_book": False, "available": None, "isbn": ""}


# ---------- 함께 대출된 책 ----------
def co_loans(isbns: list[str], limit: int = 8) -> list[dict]:
    """이 책을 빌린 사람들이 함께 빌린 책 (전국 공공도서관 대출 데이터 기반)."""
    for isbn in isbns[:2]:
        res = call("usageAnalysisList", isbn13=isbn)
        items = res.get("coLoanBooks") or []
        if items:
            out = []
            for x in items[:limit]:
                b = x.get("book", x)
                out.append({"title": b.get("bookname", ""), "author": b.get("authors", ""),
                            "isbn13": b.get("isbn13", ""), "loans": int(b.get("loanCnt") or b.get("loanCount") or 0)})
            return out
    return []


def main() -> None:
    cmd, *rest = sys.argv[1:] or ["usage"]
    try:
        if cmd == "libcodes":
            print(f"libCode 갱신: {sync_lib_codes()}곳")
        elif cmd == "exist":
            lib = next((l for l in db.get_libraries() if l["lib_id"] == (rest[1] if len(rest) > 1 else "")), None) \
                or next(l for l in db.get_libraries() if l.get("lib_code"))
            print(lib["name"], loan_status([rest[0]], lib["lib_code"]))
        elif cmd == "coloan":
            for b in co_loans([rest[0]]):
                print(f"- {b['title']} / {b['author']} ({b['isbn13']})")
        print(f"오늘 호출 {calls_today()}건 / 한도 {DAILY_LIMIT}건")
    except Data4LibError as e:
        print("오류:", e)


if __name__ == "__main__":
    main()
