"""SQLite 저장소: books, tags, feedback."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from app.config import DB_PATH
from app.schemas import BookRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS books (
    work_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    data TEXT NOT NULL,      -- BookRecord JSON (필드 추가 시 스키마 변경 불필요)
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS tags (
    work_id TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    data TEXT NOT NULL,      -- BookTags JSON
    needs_review INTEGER DEFAULT 0,
    created_at TEXT,
    PRIMARY KEY (work_id, model, prompt_version)
);
CREATE TABLE IF NOT EXISTS libraries (
    lib_id TEXT PRIMARY KEY,  -- 시군구-도서관명 slug (정보나루 libCode 연동 시 lib_code 열 사용)
    name TEXT NOT NULL,
    sido TEXT, gu TEXT, kind TEXT,
    lat REAL, lng REAL,
    homepage TEXT, address TEXT, phone TEXT, closed_days TEXT,
    lib_code TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS holdings (
    isbn13 TEXT NOT NULL,
    lib_id TEXT NOT NULL,
    copies INTEGER DEFAULT 1,
    loans INTEGER DEFAULT 0,  -- 장서 파일의 누적 대출건수
    source TEXT,              -- 파일명 또는 'data4lib'
    updated_at TEXT,
    PRIMARY KEY (isbn13, lib_id)
);
CREATE INDEX IF NOT EXISTS idx_holdings_lib ON holdings(lib_id);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT,
    query TEXT,
    work_id TEXT,
    rating INTEGER           -- +1 / -1
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_book(b: BookRecord) -> None:
    with connect() as c:
        c.execute("INSERT OR REPLACE INTO books VALUES (?,?,?,?)",
                  (b.work_id, b.title, b.model_dump_json(), _now()))


def delete_books_except(keep: set[str]) -> int:
    """데이터셋에서 빠진 책 정리."""
    with connect() as c:
        ids = [r["work_id"] for r in c.execute("SELECT work_id FROM books")]
        gone = [w for w in ids if w not in keep]
        c.executemany("DELETE FROM books WHERE work_id=?", [(w,) for w in gone])
        return len(gone)


def _row_to_book(r: sqlite3.Row) -> BookRecord:
    return BookRecord.model_validate_json(r["data"])


def get_books() -> list[BookRecord]:
    with connect() as c:
        return [_row_to_book(r) for r in c.execute("SELECT * FROM books ORDER BY title")]


def get_book(work_id: str) -> BookRecord | None:
    with connect() as c:
        r = c.execute("SELECT * FROM books WHERE work_id=?", (work_id,)).fetchone()
        return _row_to_book(r) if r else None


def save_tags(work_id: str, model: str, prompt_version: str, data: dict, needs_review: bool) -> None:
    with connect() as c:
        c.execute(
            "INSERT OR REPLACE INTO tags VALUES (?,?,?,?,?,?)",
            (work_id, model, prompt_version, json.dumps(data, ensure_ascii=False), int(needs_review), _now()),
        )


def get_tags(model: str | None = None, prompt_version: str | None = None) -> dict[str, dict]:
    """work_id -> 태그 dict. model/version 미지정 시 책마다 가장 최근 결과."""
    q = "SELECT work_id, data, created_at FROM tags WHERE 1=1"
    args: list = []
    if model:
        q += " AND model=?"
        args.append(model)
    if prompt_version:
        q += " AND prompt_version=?"
        args.append(prompt_version)
    q += " ORDER BY created_at"
    with connect() as c:
        return {r["work_id"]: json.loads(r["data"]) for r in c.execute(q, args)}


def tagged_ids(model: str, prompt_version: str) -> set[str]:
    with connect() as c:
        rows = c.execute("SELECT work_id FROM tags WHERE model=? AND prompt_version=?", (model, prompt_version))
        return {r["work_id"] for r in rows}


def add_feedback(query: str, work_id: str, rating: int) -> None:
    with connect() as c:
        c.execute("INSERT INTO feedback (ts, query, work_id, rating) VALUES (?,?,?,?)", (_now(), query, work_id, rating))


# ---------- 도서관 / 소장 ----------
LIB_COLS = ["lib_id", "name", "sido", "gu", "kind", "lat", "lng", "homepage", "address", "phone", "closed_days", "lib_code"]


def upsert_libraries(libs: list[dict]) -> None:
    with connect() as c:
        c.executemany(
            f"INSERT OR REPLACE INTO libraries ({','.join(LIB_COLS)},updated_at) VALUES ({','.join('?' * (len(LIB_COLS) + 1))})",
            [tuple(lib.get(k) for k in LIB_COLS) + (_now(),) for lib in libs],
        )


def get_libraries(gu: str | None = None) -> list[dict]:
    with connect() as c:
        q, args = "SELECT * FROM libraries", ()
        if gu:
            q, args = q + " WHERE gu=?", (gu,)
        return [dict(r) for r in c.execute(q + " ORDER BY gu, name", args)]


def replace_holdings(lib_id: str, rows: list[tuple[str, int, int]], source: str) -> None:
    """한 도서관의 소장 목록 전체 교체. rows: (isbn13, copies, loans)"""
    with connect() as c:
        c.execute("DELETE FROM holdings WHERE lib_id=?", (lib_id,))
        now = _now()
        c.executemany("INSERT OR REPLACE INTO holdings VALUES (?,?,?,?,?,?)",
                      [(i, lib_id, cp, ln, source, now) for i, cp, ln in rows])


def holdings_for(isbns: list[str]) -> list[dict]:
    if not isbns:
        return []
    with connect() as c:
        q = (f"SELECT h.isbn13, h.copies, h.loans, l.* FROM holdings h JOIN libraries l USING (lib_id) "
             f"WHERE h.isbn13 IN ({','.join('?' * len(isbns))})")
        return [dict(r) for r in c.execute(q, isbns)]
