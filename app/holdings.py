"""소장·대출 정보 제공자. 추천 엔진은 이 인터페이스만 사용한다.

- FileHoldingsProvider: 정보나루 장서 파일(월 단위)로 적재한 holdings 테이블 기반. 대출 가능 여부는 모름(None).
- 대출 가능 여부는 매번 조회하지 않는다. 화면에서 버튼을 눌렀을 때만 app.data4lib.loan_status 로 확인 (API 한도 절약).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from app import db
from app.libraries import haversine_km


@dataclass
class Holding:
    lib_id: str
    name: str
    gu: str
    homepage: str
    copies: int
    distance_km: float | None = None
    loan_available: bool | None = None  # None = 확인 불가 (도서관 사이트에서 확인)
    lib_code: str = ""                   # 정보나루 도서관 코드 (대출 가능 여부 조회용)
    isbns: list[str] = field(default_factory=list)  # 이 도서관이 실제로 가진 판(ISBN)


class HoldingsProvider(Protocol):
    def holders(self, isbns: list[str], gu: str | None = None,
                near: tuple[float, float] | None = None, limit: int = 3) -> list[Holding]: ...


class FileHoldingsProvider:
    def holders(self, isbns, gu=None, near=None, limit=3):
        best: dict[str, Holding] = {}
        for r in db.holdings_for(isbns):
            h = best.get(r["lib_id"])
            if h:
                h.copies += r["copies"]
                h.isbns.append(r["isbn13"])
                continue
            dist = haversine_km(near[0], near[1], r["lat"], r["lng"]) if near and r["lat"] else None
            best[r["lib_id"]] = Holding(r["lib_id"], r["name"], r["gu"], r["homepage"] or "", r["copies"], dist,
                                        lib_code=r.get("lib_code") or "", isbns=[r["isbn13"]])
        hs = list(best.values())
        # 정렬: 거리(위치 있을 때) → 같은 구 우선 → 권수
        hs.sort(key=lambda h: (h.distance_km if h.distance_km is not None else 999,
                               0 if gu and h.gu == gu else 1, -h.copies))
        return hs[:limit]


def provider() -> HoldingsProvider:
    return FileHoldingsProvider()
