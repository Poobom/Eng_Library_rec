# 영어 그림책 추천 (시범판)

부모가 한국어로 원하는 책을 설명하면 영어 그림책을 추천합니다. 추천 카드에는 다음을 함께 보여줍니다.
- 추천 근거 (요청과 맞는 태그, 점수 구성)
- 한국어 줄거리 요약 (원문 소개글은 접어서 제공)
- 그 책을 가진 가까운 서울 공공도서관 (시범 지역: 강남구)
- 대출 가능 여부 (버튼을 누를 때만 조회)

## 구조
| 파일 | 역할 |
|---|---|
| `taxonomy.yaml` | 태그 체계. 스키마, 프롬프트, UI 라벨을 모두 여기서 만듭니다. |
| `app/libraries.py` | 전국도서관표준데이터 → 서울 도서관 목록 |
| `app/catalog.py` | 도서관 장서 파일 → 영어 아동도서 카탈로그 (`seeds/catalog.csv`) |
| `app/ingest.py` | 카탈로그 → 소개글·표지 보강 (정보나루 → Open Library → Google Books) → DB |
| `app/tagger.py` | 태깅 (소개글 + 표지 → 태그, Claude Haiku) |
| `app/recommend.py` | 질의 해석 (Claude Sonnet) → 필터 → 임베딩(BGE-M3) + 태그 점수 → 추천 이유 |
| `app/holdings.py`, `app/data4lib.py` | 소장 도서관, 대출 가능 여부, 함께 빌린 책 (정보나루 API) |
| `app/llm.py` | Claude / Ollama 공통 인터페이스 |
| `ui/streamlit_app.py` | 추천 화면 |
| `ui/gold_review.py` | 태깅 검수용 골드셋 화면 |
| `eval/` | 태깅 평가, 모델 비교 |
| `docs/tech-stack.html` | 프로그램 구성과 배포 아키텍처 |

## 데이터 준비
원본 데이터는 저장소에 포함하지 않습니다. 직접 내려받아 `seeds/raw/`에 넣으세요.
- `전국도서관표준데이터.csv`: 공공데이터포털 15013109 (CP949 그대로 사용 가능)
- `<도서관명> 장서 대출목록 (YYYY년 MM월).csv`: 도서관 정보나루 › 공개 데이터 › 장서/대출데이터. 도서관마다 1개씩.

`seeds/classics.csv`는 고전·수상작 제목 목록이며, 카탈로그를 만들 때 우선순위에 반영됩니다.

## 실행
```powershell
python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env    # ANTHROPIC_API_KEY, DATA4LIB_KEY 입력

.\.venv\Scripts\python -m app.libraries        # 1. 서울 도서관 목록
.\.venv\Scripts\python -m app.catalog          # 2. 장서 파일 → holdings + seeds/catalog.csv
.\.venv\Scripts\python -m app.ingest --dataset seeds/catalog.csv --prune   # 3. 소개글·표지 보강
.\.venv\Scripts\python -m app.tagger --workers 5                           # 4. 태깅
.\.venv\Scripts\python -m app.recommend --build-index                      # 5. 임베딩 (BGE-M3 첫 실행 시 약 2GB 다운로드)
.\.venv\Scripts\python -m app.recommend "공룡 좋아하는 6살, 반복 표현 많은 쉬운 책" --gu 강남구
.\.venv\Scripts\streamlit run ui/streamlit_app.py                         # 6. 화면
```
- 카탈로그 크기: `app.catalog --n 1000` 처럼 지정합니다.
- 데이터를 고친 뒤: `ingest --refresh` → 소개글·표지가 바뀐 책은 `tagger --retag --only <work_id>` → `recommend --build-index` (바뀐 책만 다시 계산).

## 설정 (`.env`)
| 키 | 설명 |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API 키 |
| `DATA4LIB_KEY` | 도서관 정보나루 API 키. 하루 500건 넘게 쓰려면 서버 IP 등록 필요 |
| `GOOGLE_BOOKS_KEY` | 선택 |
| `INTENT_MODEL`, `EXPLAIN_MODEL` | 단계별 모델 (비우면 `CHAT_MODEL`) |
| `EXPLAIN_MODE` | `template`(기본, LLM 호출 없이 즉시) 또는 `llm` |

## 데이터 이용 원칙
- 카카오 책 검색 API는 사용하지 않습니다 (운영정책상 AI 입력·영구 저장 불가).
- 서점 사이트를 크롤링하지 않습니다.
- 책 본문은 수집하지 않습니다. 소개글과 표지만 씁니다.

## 골드셋 & 평가
```powershell
.\.venv\Scripts\streamlit run ui/gold_review.py   # 표본 검수 → eval/gold.jsonl
.\.venv\Scripts\python eval/eval_tags.py
```
