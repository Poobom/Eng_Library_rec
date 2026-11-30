"""큐레이션 데이터셋(seeds/books.csv) → 빈 칸 자동 보강 → SQLite.

    python -m app.ingest                # 데이터셋 전체 반영 (빈 칸은 Open Library/Google Books로 보강)
    python -m app.ingest --offline      # 보강 없이 데이터셋 값만 사용
    python -m app.ingest --refresh      # 이미 반영된 책도 다시 보강
    python -m app.ingest --prune        # 데이터셋에서 지운 책을 DB에서도 삭제

원칙: 데이터셋에 직접 입력한 값이 항상 우선. 외부 소스는 비어 있는 칸만 채운다.
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import requests

from app import config, db
from app.config import COVER_DIR, ROOT
from app.dataset import DEFAULT_PATH, SEEDS_DIR, Row, load
from app.schemas import BookRecord

UA = {"User-Agent": "EngPictureBookRecommender/0.1 (MVP research)"}
MAX_ISBNS = 20


def slug(title: str, author: str) -> str:
    s = f"{title}-{author.split(',')[0]}".lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:80]


def isbn10_to_13(isbn10: str) -> str | None:
    if len(isbn10) != 10 or not isbn10[:9].isdigit():
        return None
    core = "978" + isbn10[:9]
    total = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(core))
    return core + str((10 - total % 10) % 10)


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def open_library(title: str, author: str) -> dict:
    r = requests.get(
        "https://openlibrary.org/search.json",
        params={"title": title, **({"author": author} if author else {}), "limit": 5,
                "fields": "key,title,isbn,cover_i,first_publish_year"},
        headers=UA, timeout=20,
    )
    r.raise_for_status()
    docs = [d for d in r.json().get("docs", []) if _similar(d.get("title", ""), title) > 0.7]
    if not docs:
        return {}
    best = docs[0]
    isbns: list[str] = []
    for d in docs:
        for i in d.get("isbn", []):
            i13 = i if len(i) == 13 else isbn10_to_13(i)
            if i13 and i13.startswith(("978", "979")) and i13 not in isbns:
                isbns.append(i13)
    desc = ""
    try:
        w = requests.get(f"https://openlibrary.org{best['key']}.json", headers=UA, timeout=20).json()
        d = w.get("description", "")
        desc = d.get("value", "") if isinstance(d, dict) else d
    except (requests.RequestException, ValueError):
        pass
    return {"isbns": isbns, "cover_id": best.get("cover_i"), "year": best.get("first_publish_year"),
            "description": desc or ""}


# 카카오 책 검색은 사용하지 않는다: 카카오 운영정책상 API 응답을 AI 입력으로 쓸 수 없고 영구 저장도 금지 (2026-10 공식 답변).

_D4L = {"calls": 0, "disabled": ""}  # 정보나루 호출 수 / 한도 초과 등으로 중단된 사유


def data4lib_detail(isbns: list[str]) -> dict:
    """정보나루 srchDtlList — ISBN으로 소개글·표지 URL·출판연도. 표지는 화면 표시용 URL로만 쓴다."""
    if not config.DATA4LIB_KEY or _D4L["disabled"]:
        return {}
    for isbn in isbns[:2]:
        _D4L["calls"] += 1
        try:
            r = requests.get("http://data4library.kr/api/srchDtlList",
                             params={"authKey": config.DATA4LIB_KEY, "isbn13": isbn, "loaninfo": "N", "format": "json"},
                             headers=UA, timeout=20)
            res = r.json().get("response", {})
        except (requests.RequestException, ValueError):
            continue
        if "error" in res:
            _D4L["disabled"] = str(res["error"])[:200]  # 인증 오류·일일 한도 초과 → 이후 호출 중단
            print(f"  ! 정보나루 호출 중단: {_D4L['disabled']}")
            return {}
        detail = res.get("detail") or []
        if not detail:
            continue
        b = detail[0].get("book", {})
        desc = re.sub(r"<[^>]+>", " ", b.get("description") or "").strip()
        yr = (b.get("publication_year") or "").strip()
        return {"description": desc, "image": (b.get("bookImageURL") or "").strip(),
                "year": int(yr[:4]) if yr[:4].isdigit() else None}
    return {}


def _gkey() -> dict:
    return {"key": config.GOOGLE_BOOKS_KEY} if config.GOOGLE_BOOKS_KEY else {}


def open_library_isbn(isbns: list[str]) -> dict:
    """Open Library: ISBN → 판(edition) → 작품(work) 소개글 + ISBN 표지."""
    for isbn in isbns[:3]:
        r = requests.get(f"https://openlibrary.org/isbn/{isbn}.json", headers=UA, timeout=20)
        if r.status_code != 200:
            continue
        ed = r.json()
        desc = ed.get("description", "")
        if not desc and ed.get("works"):
            try:
                w = requests.get(f"https://openlibrary.org{ed['works'][0]['key']}.json", headers=UA, timeout=20).json()
                desc = w.get("description", "")
            except (requests.RequestException, ValueError):
                pass
        desc = desc.get("value", "") if isinstance(desc, dict) else (desc or "")
        # 표지는 cover ID로 받는다: ISBN 기반 표지 URL은 IP당 5분 100건 제한이 있어 대량 처리 시 매우 느려짐
        ids = [c for c in ed.get("covers", []) if isinstance(c, int) and c > 0]
        covers = [f"https://covers.openlibrary.org/b/id/{ids[0]}-L.jpg"] if ids else []
        return {"description": desc.strip(), "covers": covers}
    return {}


def google_books_isbn(isbns: list[str]) -> dict:
    for isbn in isbns[:3]:
        r = requests.get("https://www.googleapis.com/books/v1/volumes",
                         params={"q": f"isbn:{isbn}", **_gkey()}, headers=UA, timeout=20)
        if r.status_code != 200:
            continue
        for item in r.json().get("items", []):
            info = item.get("volumeInfo", {})
            desc = re.sub(r"<[^>]+>", " ", info.get("description", "")).strip()
            thumb = info.get("imageLinks", {}).get("thumbnail", "")
            if desc or thumb:
                return {"description": desc, "thumbnail": thumb}
    return {}


def google_books(title: str, author: str) -> dict:
    r = requests.get(
        "https://www.googleapis.com/books/v1/volumes",
        params={"q": f'intitle:"{title}"' + (f' inauthor:"{author}"' if author else ""),
                "maxResults": 10, "printType": "books", **_gkey()},
        headers=UA, timeout=20,
    )
    if r.status_code != 200:
        return {}
    best_desc, isbns, thumb = "", [], ""
    for item in r.json().get("items", []):
        info = item.get("volumeInfo", {})
        if _similar(info.get("title", ""), title) < 0.7:
            continue
        for ident in info.get("industryIdentifiers", []):
            if ident.get("type") == "ISBN_13":
                isbns.append(ident["identifier"])
        desc = info.get("description", "")
        if info.get("language") == "en" and len(desc) > len(best_desc):
            best_desc = desc
        thumb = thumb or info.get("imageLinks", {}).get("thumbnail", "")
    return {"description": re.sub(r"<[^>]+>", " ", best_desc).strip(), "isbns": isbns, "thumbnail": thumb}


def download_cover(work_id: str, urls: list[str]) -> tuple[str, str]:
    for url in urls:
        if not url:
            continue
        try:
            r = requests.get(url, headers=UA, timeout=30)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image") and len(r.content) > 2000:
                # 태깅용(Open Library) 표지는 하위 폴더에 따로 저장 — 기존 data/covers 파일은 절대 덮어쓰지 않는다
                path = COVER_DIR / "openlibrary" / f"{work_id}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
                return url, str(path.relative_to(ROOT))
        except requests.RequestException:
            continue
    return "", ""


def build_record(row: Row, enrich: bool) -> BookRecord:
    work_id = slug(row.title, row.author)
    rec = BookRecord(
        work_id=work_id, title=row.title, author=row.author, isbns=row.isbns,
        description=row.description, published_year=row.year, age_override=row.age,
        ar_level=row.ar_level, lexile=row.lexile, series=row.series,
        libraries=row.libraries, notes=row.notes,
    )

    # 표지는 두 갈래로 관리한다
    #  - cover_path: 태깅(AI 입력)에 쓰는 로컬 이미지 → 이용 조건이 명확한 Open Library 이미지만 저장
    #  - cover_url : 화면 표시용 원본 URL (파일로 저장하지 않음)
    tag_covers: list[str] = []
    if row.cover and not row.cover.startswith("http"):
        rec.cover_path = str((SEEDS_DIR / row.cover).relative_to(ROOT))
        rec.cover_source = "dataset"
    if rec.description:
        rec.desc_source = "dataset"

    if enrich and rec.isbns:
        # 1순위: ISBN 정확 일치. 정보나루 → Open Library → Google Books(소개글만)
        d4 = data4lib_detail(rec.isbns)
        if d4.get("description") and not rec.description:
            rec.description, rec.desc_source = d4["description"], "data4lib"
        rec.published_year = rec.published_year or d4.get("year")
        rec.cover_url = d4.get("image", "")
        oi = open_library_isbn(rec.isbns)
        if oi.get("description") and not rec.description:
            rec.description, rec.desc_source = oi["description"], "openlibrary"
        tag_covers += oi.get("covers", [])
        if not rec.description:
            gi = google_books_isbn(rec.isbns)
            if gi.get("description"):
                rec.description, rec.desc_source = gi["description"], "google"

    if enrich and (not rec.description or not rec.isbns or not rec.published_year):
        # ISBN으로 못 찾으면 제목 검색 (오매칭 방지를 위해 제목 유사도 0.7 이상만)
        author = "" if row.author == "Unknown" else row.author
        ol = open_library(row.title, author)
        if not rec.isbns:
            rec.isbns = ol.get("isbns", [])[:MAX_ISBNS]
        if ol.get("description") and not rec.description:
            rec.description, rec.desc_source = ol["description"], "openlibrary"
        rec.published_year = rec.published_year or ol.get("year")
        if ol.get("cover_id"):
            tag_covers.append(f"https://covers.openlibrary.org/b/id/{ol['cover_id']}-L.jpg")
        if not rec.description:
            gb = google_books(row.title, author)
            if gb.get("description"):
                rec.description, rec.desc_source = gb["description"], "google"

    if not rec.cover_path and tag_covers:
        ol_url, rec.cover_path = download_cover(work_id, tag_covers)
        if rec.cover_path:
            rec.cover_source = "openlibrary"
            rec.cover_url = rec.cover_url or ol_url
    return rec


def sync_from_dataset(rec: BookRecord, row: Row) -> bool:
    """이미 DB에 있는 책에 데이터셋 값을 덮어쓴다 (외부 호출 없음). 바뀐 게 있으면 True."""
    before = rec.model_dump_json()
    rec.isbns = list(dict.fromkeys(row.isbns + rec.isbns))[:MAX_ISBNS] if row.isbns else rec.isbns
    rec.title, rec.author = row.title, row.author
    rec.description = row.description or rec.description
    rec.published_year = row.year or rec.published_year
    rec.age_override, rec.ar_level, rec.lexile = row.age, row.ar_level, row.lexile
    rec.series, rec.libraries, rec.notes = row.series, row.libraries, row.notes
    if rec.model_dump_json() == before:
        return False
    db.upsert_book(rec)
    return True


def fill_missing(workers: int = 4) -> None:
    """소개글이나 화면용 표지가 빈 책만 정보나루로 다시 채운다 (일일 한도 때문에 빠진 책 보충용)."""
    targets = [b for b in db.get_books() if (not b.description or not b.cover_url) and b.isbns]
    print(f"빈 칸 보충 대상 {len(targets)}권")

    def work(b: BookRecord) -> tuple[BookRecord, bool]:
        d4 = data4lib_detail(b.isbns)
        changed = False
        if d4.get("description") and not b.description:
            b.description, b.desc_source, changed = d4["description"], "data4lib", True
        if d4.get("image") and not b.cover_url:
            b.cover_url, changed = d4["image"], True
        if d4.get("year") and not b.published_year:
            b.published_year = d4["year"]
        return b, changed

    filled = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for b, changed in ex.map(work, targets):
            if changed:
                db.upsert_book(b)
                filled += 1
    print(f"보충 완료: {filled}권 갱신, 정보나루 호출 {_D4L['calls']}회"
          + (f" (중단: {_D4L['disabled']})" if _D4L["disabled"] else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DEFAULT_PATH))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offline", action="store_true", help="외부 소스 보강 안 함")
    ap.add_argument("--refresh", action="store_true", help="이미 반영된 책도 다시 처리")
    ap.add_argument("--prune", action="store_true", help="데이터셋에 없는 책을 DB에서 삭제")
    ap.add_argument("--workers", type=int, default=4, help="동시 보강 권수")
    ap.add_argument("--fill-missing", action="store_true", help="이미 있는 책 중 소개글·화면용 표지가 빈 책만 정보나루로 다시 채움")
    args = ap.parse_args()

    rows, problems = load(Path(args.dataset))
    for p in problems:
        print("  ⚠", p)
    if args.limit:
        rows = rows[: args.limit]

    existing = {b.work_id for b in db.get_books()}
    ok = synced = 0
    todo = []
    for row in rows:
        wid = slug(row.title, row.author)
        if wid in existing and not args.refresh:
            # 외부 보강은 건너뛰되, 데이터셋에 적힌 값(ISBN·메모·연령 등)은 항상 반영
            if sync_from_dataset(db.get_book(wid), row):
                synced += 1
            continue
        todo.append(row)

    def work(row: Row) -> BookRecord:
        try:
            return build_record(row, enrich=not args.offline)
        except requests.RequestException as e:
            print(f"  ! 네트워크 오류 → 데이터셋 값만 저장 ({row.title}): {e}")
            return build_record(row, enrich=False)

    # 외부 API에 부담을 주지 않도록 동시 4권까지
    with ThreadPoolExecutor(max_workers=1 if args.offline else args.workers) as ex:
        for n, rec in enumerate(ex.map(work, todo), 1):
            db.upsert_book(rec)  # DB 쓰기는 메인 스레드에서만
            ok += 1
            print(f"[{n}/{len(todo)}] {rec.title[:50]} | 소개글 {len(rec.description)}자({rec.desc_source or '-'}) "
                  f"| 태깅용 표지 {rec.cover_source or 'X'} | 화면용 표지 {'O' if rec.cover_url else 'X'}", flush=True)
    if not args.offline:
        print(f"정보나루 호출 {_D4L['calls']}회" + (f" (중단: {_D4L['disabled']})" if _D4L["disabled"] else ""))

    if args.fill_missing and not args.offline:
        fill_missing(args.workers)

    if args.prune:
        removed = db.delete_books_except({slug(r.title, r.author) for r in load(Path(args.dataset))[0]})
        print(f"정리: {removed}권 삭제")
    print(f"완료: {ok}권 추가/갱신, 기존 {synced}권 데이터셋 값 동기화")


if __name__ == "__main__":
    main()
