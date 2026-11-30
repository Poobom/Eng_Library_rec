"""환경 설정. 값은 .env 또는 환경변수에서 읽는다."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Windows 콘솔(cp949)에서 ✓·⚠ 같은 기호 출력 시 죽지 않도록
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(errors="replace")

DATA_DIR = ROOT / "data"
COVER_DIR = DATA_DIR / "covers"
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "books.db"))
EMB_PATH = DATA_DIR / "embeddings.npz"
TAXONOMY_PATH = ROOT / "taxonomy.yaml"

# LLM 백엔드: "claude" | "ollama"
TAG_BACKEND = os.getenv("TAG_BACKEND", "claude")
TAG_MODEL = os.getenv("TAG_MODEL", "claude-haiku-5-5")
CHAT_BACKEND = os.getenv("CHAT_BACKEND", "claude")
CHAT_MODEL = os.getenv("CHAT_MODEL", "claude-sonnet-5-5")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# 추천 단계별 모델 (비우면 CHAT_MODEL). 형식: 모델명[#effort]  예) claude-haiku-5-5#high
INTENT_BACKEND = os.getenv("INTENT_BACKEND") or CHAT_BACKEND
INTENT_MODEL = os.getenv("INTENT_MODEL") or CHAT_MODEL
EXPLAIN_BACKEND = os.getenv("EXPLAIN_BACKEND") or CHAT_BACKEND
EXPLAIN_MODEL = os.getenv("EXPLAIN_MODEL") or CHAT_MODEL
# 추천 이유: template = LLM 호출 없이 일치 태그 + 소개글(줄거리)로 구성 (기본, 0원·즉시)
#           llm      = 책마다 EXPLAIN_MODEL로 문장 생성 (권당 약 1~3초, 질문마다 Sonnet 호출 5회)
EXPLAIN_MODE = (os.getenv("EXPLAIN_MODE") or "template").lower()

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
GOOGLE_BOOKS_KEY = os.getenv("GOOGLE_BOOKS_KEY", "")
DATA4LIB_KEY = os.getenv("DATA4LIB_KEY", "")  # 정보나루 API (승인 후 발급)

PROMPT_VERSION = "tag-v2"

for d in (DATA_DIR, COVER_DIR):
    d.mkdir(parents=True, exist_ok=True)
