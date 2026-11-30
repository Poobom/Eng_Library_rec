"""전국도서관표준데이터 CSV → libraries 테이블 (서울만).

    python -m app.libraries                          # seeds/raw/전국도서관표준데이터.csv
    python -m app.libraries --path <csv> --include-small   # 작은도서관도 포함

출처: 공공데이터포털 전국도서관표준데이터 (15013109). 파일 인코딩은 CP949/UTF-8 자동 감지.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

from app import db
from app.config import ROOT

DEFAULT_PATH = ROOT / "seeds" / "raw" / "전국도서관표준데이터.csv"
KINDS = {"공공도서관", "어린이도서관"}  # 작은도서관·학교도서관은 장서 파일이 없어 기본 제외


def read_csv(path: Path) -> list[dict]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("cp949", errors="replace")
    return list(csv.DictReader(text.splitlines()))


def lib_id(gu: str, name: str) -> str:
    return f"{gu}-{name}".replace(" ", "")


def norm_name(name: str) -> str:
    """'강남구립도곡정보문화도서관' / '도곡정보문화도서관' / '서울특별시교육청 개포도서관' → 비교용 핵심 이름."""
    n = re.sub(r"\s+", "", name)
    n = re.sub(r"^(서울특별시|서울시|서울)(교육청)?", "", n)
    n = re.sub(r"^[가-힣]{1,3}구(립|청)?", "", n)
    return n


def _float(v: str) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path: Path = DEFAULT_PATH, include_small: bool = False) -> list[dict]:
    out = []
    for r in read_csv(path):
        if not r.get("시도명", "").startswith("서울"):
            continue
        if not include_small and r.get("도서관유형") not in KINDS:
            continue
        name, gu = r["도서관명"].strip(), r["시군구명"].strip().split()[-1]  # '서울특별시 도봉구' → '도봉구'
        out.append({
            "lib_id": lib_id(gu, name), "name": name, "sido": "서울특별시", "gu": gu,
            "kind": r.get("도서관유형"), "lat": _float(r.get("위도")), "lng": _float(r.get("경도")),
            "homepage": (r.get("홈페이지주소") or "").strip(), "address": r.get("소재지도로명주소", "").strip(),
            "phone": r.get("도서관전화번호", "").strip(), "closed_days": r.get("휴관일", "").strip(), "lib_code": None,
        })
    return out


def match_library(name: str, libs: list[dict]) -> dict | None:
    """장서 파일의 도서관 이름 → libraries 행. 핵심 이름 일치 > 포함 관계 순."""
    key = norm_name(name)
    exact = [lib for lib in libs if norm_name(lib["name"]) == key]
    if len(exact) == 1:
        return exact[0]
    gu = re.match(r"^([가-힣]{1,3}구)", name.replace("서울특별시", "").strip())
    cands = exact or [lib for lib in libs if key in norm_name(lib["name"]) or norm_name(lib["name"]) in key]
    if gu:
        cands = [lib for lib in cands if lib["gu"] == gu.group(1)] or cands
    return cands[0] if len(cands) == 1 else None


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    p = math.pi / 180
    a = 0.5 - math.cos((lat2 - lat1) * p) / 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * (1 - math.cos((lng2 - lng1) * p)) / 2
    return 12742 * math.asin(math.sqrt(a))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=str(DEFAULT_PATH))
    ap.add_argument("--include-small", action="store_true")
    args = ap.parse_args()
    libs = load(Path(args.path), args.include_small)
    db.upsert_libraries(libs)
    by_gu: dict[str, int] = {}
    for lib in libs:
        by_gu[lib["gu"]] = by_gu.get(lib["gu"], 0) + 1
    print(f"서울 도서관 {len(libs)}곳 저장 (좌표 없음 {sum(1 for x in libs if x['lat'] is None)}곳)")
    print("  " + ", ".join(f"{g} {n}" for g, n in sorted(by_gu.items())))


if __name__ == "__main__":
    main()
