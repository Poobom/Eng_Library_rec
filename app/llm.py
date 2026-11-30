"""LLM 백엔드 추상화. Claude(API)와 Ollama(로컬 SLM)를 같은 인터페이스로 사용한다.

structured(): 시스템 프롬프트 + 사용자 텍스트(+이미지) → pydantic 모델 인스턴스
text():       자유 텍스트 응답
"""
from __future__ import annotations

import base64
from typing import Protocol, TypeVar

import anthropic
import requests
from pydantic import BaseModel, ValidationError

from app import config

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    model: str

    def structured(self, system: str, user: str, schema: type[T], image: bytes | None = None,
                   image_media_type: str = "image/jpeg", max_tokens: int = 4000) -> T: ...

    def text(self, system: str, user: str, max_tokens: int = 2000) -> str: ...


# Sonnet 5.5 / Opus 5.5는 서버 측 refusal fallback을 지원한다 (Haiku는 미지원).
_FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeClient:
    def __init__(self, model: str, effort: str | None = None):
        self.model = model
        self.effort = effort  # low | medium | high | xhigh | max (None = 모델 기본값)
        self.client = anthropic.Anthropic(max_retries=8)  # 속도 제한(429) 시 retry-after를 따라 재시도
        self.use_fallback = model in _FALLBACK_MODELS
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}  # 비용 측정용 누적값

    def _track(self, resp) -> None:
        u = getattr(resp, "usage", None)
        if u is None:
            return
        self.usage["calls"] += 1
        self.usage["input_tokens"] += (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) \
            + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        self.usage["output_tokens"] += u.output_tokens or 0

    def _user_content(self, user: str, image: bytes | None, media_type: str) -> list[dict]:
        content: list[dict] = []
        if image:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type,
                           "data": base64.standard_b64encode(image).decode()},
            })
        content.append({"type": "text", "text": user})
        return content

    def _check(self, resp) -> None:
        if resp.stop_reason == "refusal":
            raise LLMError(f"model refused: {getattr(resp, 'stop_details', None)}")
        if resp.stop_reason == "max_tokens":
            raise LLMError("output truncated (max_tokens)")

    def structured(self, system, user, schema, image=None, image_media_type="image/jpeg", max_tokens=4000):
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": self._user_content(user, image, image_media_type)}],
            output_format=schema,
        )
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if self.use_fallback:
            resp = self.client.beta.messages.parse(betas=[_FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.parse(**kwargs)
        self._track(resp)
        self._check(resp)
        if resp.parsed_output is None:
            raise LLMError("no parsed output")
        return resp.parsed_output

    def text(self, system, user, max_tokens=2000):
        kwargs = dict(model=self.model, max_tokens=max_tokens, system=system,
                      messages=[{"role": "user", "content": user}])
        if self.use_fallback:
            resp = self.client.beta.messages.create(betas=[_FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        self._track(resp)
        self._check(resp)
        return "".join(b.text for b in resp.content if b.type == "text").strip()


class OllamaClient:
    """로컬 SLM (Phase 2). Ollama의 JSON schema 강제 출력 + 검증 실패 시 재시도."""

    def __init__(self, model: str, base_url: str = config.OLLAMA_URL, retries: int = 2):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.retries = retries

    def _chat(self, messages: list[dict], fmt: dict | None) -> str:
        body = {"model": self.model, "messages": messages, "stream": False, "options": {"temperature": 0}}
        if fmt:
            body["format"] = fmt
        r = requests.post(f"{self.base_url}/api/chat", json=body, timeout=600)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def structured(self, system, user, schema, image=None, image_media_type="image/jpeg", max_tokens=4000):
        user_msg: dict = {"role": "user", "content": user}
        if image:
            user_msg["images"] = [base64.standard_b64encode(image).decode()]
        messages = [{"role": "system", "content": system}, user_msg]
        last_err = ""
        for _ in range(self.retries + 1):
            raw = self._chat(messages, schema.model_json_schema())
            try:
                return schema.model_validate_json(raw)
            except ValidationError as e:
                last_err = str(e)
                messages += [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"Your JSON failed validation:\n{last_err}\nReturn corrected JSON only."},
                ]
        raise LLMError(f"validation failed after retries: {last_err[:500]}")

    def text(self, system, user, max_tokens=2000):
        return self._chat([{"role": "system", "content": system}, {"role": "user", "content": user}], None).strip()


def make_client(backend: str, model: str) -> LLMClient:
    """model은 '모델명' 또는 '모델명#effort' (예: claude-haiku-5-5#high)."""
    model, _, effort = model.partition("#")
    if backend == "claude":
        return ClaudeClient(model, effort or None)
    if backend == "ollama":
        return OllamaClient(model)
    raise ValueError(f"unknown backend {backend}")


def intent_client() -> LLMClient:
    return make_client(config.INTENT_BACKEND, config.INTENT_MODEL)


def explain_client() -> LLMClient:
    return make_client(config.EXPLAIN_BACKEND, config.EXPLAIN_MODEL)


def tag_client() -> LLMClient:
    return make_client(config.TAG_BACKEND, config.TAG_MODEL)


def chat_client() -> LLMClient:
    return make_client(config.CHAT_BACKEND, config.CHAT_MODEL)

