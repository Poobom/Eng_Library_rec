"""큐레이션 데이터셋(seeds/books.csv) 로더 + 검증기.

    python -m app.dataset            # 형식 검사 리포트
    python -m app.dataset --template # 빈 템플릿 seeds/books.template.csv 생성

형식: UTF-8 CSV (엑셀 BOM 허용), 한 행 = 책 한 권, 다중 값은 ';' 구분.
필수: title, author / 선택: isbn, description, cover, year, age, ar_level, lexile, series, libraries, notes
"""
from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.config import ROOT
from app.schemas import taxonomy

SEEDS_DIR = ROOT / "seeds"
DEFAULT_PATH = SEEDS_DIR / "books.csv"
COLUMNS = ["title", "author", "isbn", "description", "cover", "year", "age",
           "ar_level", "lexile", "series", "libraries", "notes"]
REQUIRED = ["title", "author"]


@dataclass
class Row:
    line: int
    title: str
    author: str
    isbns: list[str] = field(default_factory=list)
    description: str = ""
    cover: str = ""
    year: int | None = None
    age: str | None = None
    ar_level: float | None = None
    lexile: int | None = None   # BR(Beginning Reader)은 0으로 저장
    series: str = ""
    libraries: list[str] = field(default_factory=list)
    notes: str = ""


def _split(v: str) -> list[str]:
    return [x.strip() for x in (v or "").split(";") if x.strip()]


def _isbn_ok(isbn: str) -> bool:
    if not re.fullmatch(r"97[89]\d{10}", isbn):
        return False
    total = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(isbn[:12]))
    return (10 - total % 10) % 10 == int(isbn[12])


def parse_lexile(v: str) -> int | None:
    v = (v or "").strip().upper()
    if not v:
        return None
    if v.startswith("BR"):
        return 0
    m = re.fullmatch(r"(?:AD|NC|GN)?(\d{1,4})L?", v)
    if not m:
        raise ValueError(f"lexile 형식 오류: {v!r} (예: 480L, BR)")
    return int(m.group(1))


def load(path: Path = DEFAULT_PATH) -> tuple[list[Row], list[str]]:
    """(정상 행, 문제 목록) 반환. 오류 행은 제외하고 경고만 있는 행은 포함."""
    ages = set(taxonomy()["single"]["age_band"])
    rows: list[Row] = []
    problems: list[str] = []
    seen: dict[tuple[str, str], int] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path.name}: 필수 열 없음 {missing}. 열 목록: {COLUMNS}")
        unknown = [c for c in reader.fieldnames or [] if c not in COLUMNS]
        if unknown:
            problems.append(f"알 수 없는 열 (무시됨): {unknown}")
        for n, raw in enumerate(reader, start=2):
            g = {k: (raw.get(k) or "").strip() for k in COLUMNS}
            if not g["title"] or not g["author"]:
                problems.append(f"{n}행: title/author 비어 있음 → 제외")
                continue
            key = (g["title"].lower(), g["author"].lower())
            if key in seen:
                problems.append(f"{n}행: {seen[key]}행과 중복 → 제외")
                continue
            seen[key] = n
            r = Row(line=n, title=g["title"], author=g["author"], description=g["description"],
                    cover=g["cover"], series=g["series"], libraries=_split(g["libraries"]), notes=g["notes"])
            for isbn in _split(g["isbn"]):
                isbn = isbn.replace("-", "")
                if _isbn_ok(isbn):
                    r.isbns.append(isbn)
                else:
                    problems.append(f"{n}행: 잘못된 ISBN-13 {isbn!r} (무시)")
            if g["year"]:
                if g["year"].isdigit():
                    r.year = int(g["year"])
                else:
                    problems.append(f"{n}행: year 숫자 아님 {g['year']!r} (무시)")
            if g["age"]:
                if g["age"] in ages:
                    r.age = g["age"]
                else:
                    problems.append(f"{n}행: age는 {sorted(ages)} 중 하나 (무시)")
            if g["ar_level"]:
                try:
                    r.ar_level = float(g["ar_level"])
                except ValueError:
                    problems.append(f"{n}행: ar_level 숫자 아님 {g['ar_level']!r} (무시)")
            try:
                r.lexile = parse_lexile(g["lexile"])
            except ValueError as e:
                problems.append(f"{n}행: {e} (무시)")
            if r.cover and not r.cover.startswith("http") and not (SEEDS_DIR / r.cover).exists():
                problems.append(f"{n}행: 표지 파일 없음 seeds/{r.cover} (자동 수집 시도)")
                r.cover = ""
            rows.append(r)
    return rows, problems


def level_from_known(ar: float | None, lexile: int | None) -> str | None:
    """AR/Lexile 이 있으면 수준 단계를 규칙으로 확정 (taxonomy level_band 정의와 일치)."""
    if ar is not None:
        return "1" if ar < 1.5 else "2" if ar < 2.5 else "3" if ar < 3.5 else "4"
    if lexile is not None:
        return "1" if lexile <= 200 else "2" if lexile <= 450 else "3" if lexile <= 650 else "4"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=str(DEFAULT_PATH))
    ap.add_argument("--template", action="store_true")
    args = ap.parse_args()
    if args.template:
        out = SEEDS_DIR / "books.template.csv"
        with open(out, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(COLUMNS)
        print(f"템플릿 생성: {out}")
        return
    rows, problems = load(Path(args.path))
    fill = lambda attr: sum(1 for r in rows if getattr(r, attr) not in (None, "", []))  # noqa: E731
    print(f"정상 {len(rows)}권")
    for attr in ("isbns", "description", "cover", "age", "ar_level", "lexile", "libraries"):
        print(f"  {attr:<12} 입력됨 {fill(attr):>4} / {len(rows)}")
    if problems:
        print(f"\n문제 {len(problems)}건:")
        for p in problems:
            print("  -", p)


if __name__ == "__main__":
    main()
