"""도서관 장서 파일 → 소장 정보(holdings) + 영어 아동도서 카탈로그 CSV.

    python -m app.catalog                      # seeds/raw/*장서*대출목록*.csv 전부 → seeds/catalog.csv (500권)
    python -m app.catalog --n 300 --per-series 15 --max-chapter 80
    python -m app.catalog --no-llm             # 아동도서 판별 없이 (점검용)

흐름
1. 파일명에서 도서관 이름 → libraries 테이블과 매칭 (먼저 python -m app.libraries)
2. 영어 원서 후보: 제목이 영문 + KDC 74x(영어·영어 읽기책) 또는 84x(영미문학)
   - 한국 도서관은 영어 원서를 740/747로 분류하는 경우가 많고, 부가기호(7=아동)는 대부분 비어 있어 쓰지 않는다.
3. 같은 책의 여러 판·여러 권 → 작품 단위로 병합 (ingest.slug 와 같은 work_id)
4. 소장 정보 저장: 도서관별 ISBN, 권수, 누적 대출건수
5. 대출 많은 순으로 LLM이 대상 독자·형태를 판별 → 0~9세 그림책/리더스/얼리챕터/논픽션만 채택
   (결과는 data/catalog_cls.json 에 캐시 → 재실행 시 다시 호출하지 않음)
6. 시리즈당 상한을 둬서 한 시리즈가 목록을 독점하지 않게 함
7. 기존 큐레이션(seeds/books.csv, classics.csv)과 ISBN·work_id가 겹치면 그 값(소개글, AR, 메모 등)을 가져옴
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from app import config, db
from app.config import DATA_DIR
from app.dataset import COLUMNS, SEEDS_DIR, _isbn_ok
from app.dataset import load as load_dataset
from app.ingest import slug
from app.libraries import match_library, read_csv

RAW_DIR = SEEDS_DIR / "raw"
OUT_PATH = SEEDS_DIR / "catalog.csv"
CLS_CACHE = DATA_DIR / "catalog_cls.json"
KDC_PREFIXES = ("74", "84")
ACCEPT_KINDS = {"board_book", "picture_book", "leveled_reader", "early_chapter", "nonfiction"}


# ---------- 정리 ----------
def is_english_title(t: str) -> bool:
    t = t.strip()
    return bool(t) and sum(c.isascii() for c in t) / len(t) > 0.9 and bool(re.search(r"[A-Za-z]{3}", t))


def clean_title(t: str) -> str:
    t = re.sub(r"\s*=\s*(?=:|$)", "", t.strip())                # 'Gilbert and the lost tooth =  '
    t = re.sub(r"\s*=\s*[^:]*", "", t)                            # 대등서명 ' = Ghostly tales...'
    t = re.sub(r"\((The|A|An)\)\s*", lambda m: m.group(1) + " ", t, flags=re.I)
    t = re.sub(r"^\(([^)]+)\)\s*", r"\1 ", t)                      # '(Stories of) Santa'
    t = re.sub(r"\s*:\s*", ": ", t)
    return re.sub(r"\s+", " ", t).strip(" :")


_AUTH_CUT = re.compile(
    r"\.\s*(?=(?:cover\s+)?(?:illus|illst|pictures|interior|with|photo|designed|adapted))"  # 'X.illustrated by Y'
    r"|(?<=[a-z])\s*(?=(?:illustrat|illstrat|pictures by))"                                    # 'Dan Gutmanpictures by'
    r"|(?-i:(?<![A-Z][a-z])(?<=[a-z]{2})\.\s*(?=[A-Z]))"                                       # 'Mem Fox.Judy' (A. / Dr. / Jr. 은 유지)
    r"|;|\s+and\s+|,\s*(?:illus|pictures)", re.I)
_AUTH_PREFIX = re.compile(r"^(characters created by|story written by|written and illustrated by|written by|retold by|"
                          r"adapted by|text by|story by|illustrated by|illustrations by|pictures by|by)\s+", re.I)


def clean_author(a: str) -> str:
    a = re.sub(r"\s*(글|그림|지음|옮김|역)\b.*$", "", a.strip())
    first = _AUTH_CUT.split(a, maxsplit=1)[0]
    first = _AUTH_PREFIX.sub("", first.strip()).strip(" .,;")
    return re.sub(r"\s+", " ", first) or "Unknown"


def library_name_from_file(path: Path) -> str:
    return re.split(r"\s*장서", path.stem)[0].strip()


# ---------- 모델 ----------
@dataclass
class Work:
    work_id: str
    title: str
    author: str
    isbns: set[str] = field(default_factory=set)
    publisher: str = ""
    year: int | None = None
    kdc: str = ""
    loans: int = 0
    copies: int = 0
    libraries: set[str] = field(default_factory=set)
    volumes: set[str] = field(default_factory=set)  # '권' 값이 있으면 다권 시리즈를 한 항목으로 묶은 것


class _Cls(BaseModel):
    id: int
    audience: Literal["child_0_9", "older_child_10_13", "teen_adult", "unknown"]
    kind: Literal["board_book", "picture_book", "leveled_reader", "early_chapter", "middle_grade_novel",
                  "nonfiction", "graphic_novel", "other"]
    series: str


class _ClsBatch(BaseModel):
    items: list[_Cls]


CLS_SYSTEM = """You classify English-language books held by a Korean public library.
For each line (id | title | author | publisher | year), decide:
- audience: child_0_9 (babies to ~age 9), older_child_10_13, teen_adult, unknown
- kind: board_book, picture_book, leveled_reader (graded/early reader series such as Oxford Reading Tree,
  I Can Read, Usborne Young Reading), early_chapter (short illustrated chapter books such as Magic Tree House,
  Nate the Great), middle_grade_novel, nonfiction, graphic_novel, other (textbooks, workbooks, dictionaries, adult books)
- series: the series name if the book belongs to a well-known series, else "".
Use your knowledge of the title/author. If unsure, use audience=unknown. Return one item per id."""


def classify(works: list[Work], cache: dict, batch: int = 40) -> None:
    todo = [w for w in works if w.work_id not in cache]
    if not todo:
        return
    from app.llm import make_client
    client = make_client(config.TAG_BACKEND, config.TAG_MODEL)
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        lines = "\n".join(
            f"{n} | {w.title}{f' (series set, {len(w.volumes)} volumes)' if len(w.volumes) > 1 else ''}"
            f" | {w.author} | {w.publisher} | {w.year or ''}" for n, w in enumerate(chunk))
        res = client.structured(CLS_SYSTEM, lines, _ClsBatch, max_tokens=6000)
        for item in res.items:
            if 0 <= item.id < len(chunk):
                cache[chunk[item.id].work_id] = item.model_dump(exclude={"id"})
        CLS_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"  판별 {min(i + batch, len(todo))}/{len(todo)}")


# ---------- 파이프라인 ----------
def read_holdings_files(files: list[Path]) -> tuple[dict[str, Work], dict[str, list[str]]]:
    libs = db.get_libraries()
    if not libs:
        raise SystemExit("libraries 테이블이 비어 있습니다. 먼저 python -m app.libraries")
    works: dict[str, Work] = {}
    by_isbn: dict[str, str] = {}
    lib_names: dict[str, list[str]] = {}
    for path in files:
        lib = match_library(library_name_from_file(path), libs)
        if not lib:
            print(f"⚠ 서울 도서관 목록에서 찾을 수 없음 → 건너뜀: {path.name}")
            continue
        per_isbn: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        rows = read_csv(path)
        for r in rows:
            title = r.get("도서명", "")
            isbn = (r.get("ISBN") or "").replace("-", "").strip()
            if not is_english_title(title) or not (r.get("주제분류번호") or "").startswith(KDC_PREFIXES) or not _isbn_ok(isbn):
                continue
            copies = int(r.get("도서권수") or 1)
            loans = int(r.get("대출건수") or 0)
            per_isbn[isbn][0] += copies
            per_isbn[isbn][1] += loans
            wid = by_isbn.get(isbn)
            if not wid:
                t, a = clean_title(title), clean_author(r.get("저자", ""))
                wid = slug(t, a)
                by_isbn[isbn] = wid
                if wid not in works:
                    yr = r.get("발행년도", "")
                    works[wid] = Work(wid, t, a, publisher=(r.get("출판사") or "").strip(),
                                      year=int(yr) if yr.isdigit() else None, kdc=r.get("주제분류번호", ""))
            w = works[wid]
            w.isbns.add(isbn)
            w.loans += loans
            w.copies += copies
            w.libraries.add(lib["name"])
            if (r.get("권") or "").strip():
                w.volumes.add(r["권"].strip())
        db.replace_holdings(lib["lib_id"], [(i, c, l) for i, (c, l) in per_isbn.items()], path.name)
        lib_names[lib["name"]] = [path.name]
        print(f"✓ {lib['name']} ({lib['gu']}): 전체 {len(rows):,}행 → 영어 원서 {len(per_isbn):,}종")
    return works, lib_names


def norm_title(t: str) -> str:
    t = re.sub(r"^(the|a|an)\s+", "", t.lower().strip())
    return re.sub(r"[^a-z0-9]", "", t)


def curated_index() -> tuple[dict, dict, dict]:
    """큐레이션 목록 색인: ISBN / work_id / 정규화 제목 → Row. (classics.csv 는 ISBN이 없어 제목 매칭이 핵심)"""
    by_isbn, by_wid, by_title = {}, {}, {}
    for name in ("books.csv", "classics.csv"):
        p = SEEDS_DIR / name
        if p.exists():
            for row in load_dataset(p)[0]:
                by_wid.setdefault(slug(row.title, row.author), row)
                by_title.setdefault(norm_title(row.title), row)
                for i in row.isbns:
                    by_isbn.setdefault(i, row)
    return by_isbn, by_wid, by_title


def build(n: int, per_series: int, max_chapter: int, use_llm: bool) -> list[dict]:
    files = sorted(RAW_DIR.glob("*장서*대출목록*.csv"))
    works, _ = read_holdings_files(files)
    cur_isbn, cur_wid, cur_title = curated_index()

    def curated(w: Work):
        return (cur_wid.get(w.work_id) or next((cur_isbn[i] for i in w.isbns if i in cur_isbn), None)
                or cur_title.get(norm_title(w.title)))

    # 큐레이션 목록에 있는 소장 도서(검증된 고전·수상작)를 먼저, 나머지는 대출 많은 순
    ranked = sorted(works.values(), key=lambda w: (curated(w) is None, -w.loans, -len(w.libraries), w.title))
    n_cur = sum(1 for w in ranked if curated(w))
    print(f"영어 원서 작품 {len(ranked):,}종 (판 병합 후), 그중 큐레이션 목록과 일치 {n_cur}종")

    cache = json.loads(CLS_CACHE.read_text(encoding="utf-8")) if CLS_CACHE.exists() else {}
    chosen: list[tuple[Work, dict]] = []
    series_count: dict[str, int] = defaultdict(int)
    kind_count: dict[str, int] = defaultdict(int)
    chosen_by_ident: dict[tuple, Work] = {}
    pos = 0
    while len(chosen) < n and pos < len(ranked):
        window = ranked[pos:pos + 200]
        pos += len(window)
        if use_llm:
            classify(window, cache)
        for w in window:
            c = cache.get(w.work_id, {"audience": "unknown", "kind": "other", "series": ""}) if use_llm \
                else {"audience": "child_0_9", "kind": "picture_book", "series": ""}
            if c["audience"] != "child_0_9" or c["kind"] not in ACCEPT_KINDS:
                continue
            # 같은 책의 다른 판이 제목·저자 표기만 달라 따로 잡힌 경우 → 이미 고른 항목에 합친다
            cur = curated(w)
            ident = ("cur", cur.title.lower(), cur.author.lower()) if cur else ("work", norm_title(w.title), w.author.lower())
            if ident in chosen_by_ident:
                prev = chosen_by_ident[ident]
                prev.isbns |= w.isbns
                prev.libraries |= w.libraries
                prev.loans += w.loans
                prev.copies += w.copies
                continue
            if c["kind"] == "early_chapter" and kind_count["early_chapter"] >= max_chapter:
                continue  # 그림책 서비스이므로 챕터북 비중 제한
            key = (c["series"] or w.author).lower()
            if series_count[key] >= per_series:
                continue
            series_count[key] += 1
            kind_count[c["kind"]] += 1
            chosen_by_ident[ident] = w
            chosen.append((w, c))
            if len(chosen) >= n:
                break

    out = []
    for w, c in chosen:
        cur = curated(w)
        notes = [f"kind(llm): {c['kind']}", f"publisher: {w.publisher}", f"kdc: {w.kdc}",
                 f"loans: {w.loans}", f"copies: {w.copies}"]
        if len(w.volumes) > 1:
            notes.append(f"series set: {len(w.volumes)} volumes held (recommend as a series)")
        if cur and cur.notes:
            notes.append(cur.notes)
        out.append({
            "title": cur.title if cur else w.title,
            "author": cur.author if cur else w.author,
            "isbn": ";".join(sorted(set(w.isbns) | set(cur.isbns if cur else []))),
            "description": cur.description if cur else "",
            # 서점 이미지 URL은 쓰지 않는다 (약관). 로컬 파일만 유지
            "cover": cur.cover if cur and cur.cover and not cur.cover.startswith("http") else "",
            "year": (cur.year if cur and cur.year else w.year) or "",
            "age": (cur.age if cur else None) or ("0-3" if c["kind"] == "board_book" else ""),
            "ar_level": cur.ar_level if cur and cur.ar_level is not None else "",
            "lexile": ("BR" if cur.lexile == 0 else f"{cur.lexile}L") if cur and cur.lexile is not None else "",
            "series": (cur.series if cur and cur.series else c["series"] or (w.title if len(w.volumes) > 1 else "")),
            "libraries": ";".join(sorted(w.libraries)),
            "notes": "; ".join(notes),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--per-series", type=int, default=20)
    ap.add_argument("--max-chapter", type=int, default=120, help="얼리 챕터북 최대 권수")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()
    rows = build(args.n, args.per_series, args.max_chapter, not args.no_llm)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS)
        wr.writeheader()
        wr.writerows(rows)
    kinds = defaultdict(int)
    for r in rows:
        kinds[r["notes"].split(";")[0].split(": ")[1]] += 1
    print(f"카탈로그 {len(rows)}권 → {args.out}  {dict(kinds)}")


if __name__ == "__main__":
    main()
