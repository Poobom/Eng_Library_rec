"""taxonomy.yaml에서 pydantic 스키마를 생성한다.

BookTags  — 책 1권의 태깅 결과 (LLM 출력 스키마)
QueryIntent — 부모의 한국어 요청을 구조화한 결과
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, create_model

from app.config import TAXONOMY_PATH


@lru_cache
def taxonomy() -> dict:
    with open(TAXONOMY_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _lit(values):
    return Literal[tuple(values)]  # type: ignore[valid-type]


def ko_label(dim: str, value: str) -> str:
    tx = taxonomy()
    for group in ("single", "multi"):
        if dim in tx[group] and value in tx[group][dim]:
            return tx[group][dim][value]["ko"]
    return value


def _build_book_tags():
    tx = taxonomy()
    fields: dict = {}
    for dim, values in tx["single"].items():
        fields[dim] = (_lit(values.keys()), Field(description=f"Exactly one {dim} value."))
    for dim, values in tx["multi"].items():
        item = create_model(
            f"{dim.title().replace('_', '')}Tag",
            value=(_lit(values.keys()), ...),
            evidence=(str, Field(description="Short quote or observation from the description/cover that supports this tag.")),
            confidence=(float, Field(description="0.0-1.0 confidence.")),
        )
        fields[dim] = (list[item], Field(description=f"All applicable {dim} tags (0-4 items)."))
    fields["style_notes"] = (str, Field(description="One sentence describing the cover illustration style in English."))
    fields["summary_ko"] = (str, Field(description="부모를 위한 2문장 한국어 책 소개."))
    return create_model("BookTags", **fields)


def _build_query_intent():
    tx = taxonomy()
    s, m = tx["single"], tx["multi"]
    return create_model(
        "QueryIntent",
        age_band=(Optional[_lit(s["age_band"].keys())], None),
        reading_mode=(Optional[_lit(s["reading_mode"].keys())], None),
        level_band=(Optional[_lit(s["level_band"].keys())], None),
        text_amount=(Optional[_lit(s["text_amount"].keys())], None),
        format=(Optional[_lit(s["format"].keys())], None),
        color_palette=(Optional[_lit(s["color_palette"].keys())], None),
        themes=(list[_lit(m["themes"].keys())], []),
        protagonist=(list[_lit(m["protagonist"].keys())], []),
        mood=(list[_lit(m["mood"].keys())], []),
        language_features=(list[_lit(m["language_features"].keys())], []),
        art_style=(list[_lit(m["art_style"].keys())], []),
        gu=(Optional[str], Field(None, description="서울 자치구 이름 (예: 강남구). 언급 없으면 null.")),
        free_text_en=(str, Field(description="The request rewritten as a short English search query for semantic matching.")),
        is_book_request=(bool, Field(description="False if the message is not asking for children's book recommendations.")),
    )


BookTags = _build_book_tags()
QueryIntent = _build_query_intent()

SINGLE_DIMS = list(taxonomy()["single"].keys())
MULTI_DIMS = list(taxonomy()["multi"].keys())


class BookRecord(BaseModel):
    work_id: str
    title: str
    author: str = ""
    isbns: list[str] = []
    description: str = ""
    cover_url: str = ""
    cover_path: str = ""
    published_year: Optional[int] = None
    # 데이터셋에서 직접 입력한 값 (LLM 추정보다 우선)
    age_override: Optional[str] = None
    ar_level: Optional[float] = None
    lexile: Optional[int] = None
    series: str = ""
    libraries: list[str] = []
    notes: str = ""
    # 음원 (사실 정보, LLM이 판단하지 않음): cd / saypen / audiobook / youtube_readaloud
    audio: list[str] = []
    # 출처 (약관 관리용): data4lib / openlibrary / google / dataset
    desc_source: str = ""
    cover_source: str = ""  # cover_path(태깅 입력) 이미지의 출처
