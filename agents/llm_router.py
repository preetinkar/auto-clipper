"""Shared Multi-Tier LLM Router for all agents.

Fallback order (when use_lite_before_groq=True):
    1. Best Gemini models in GEMINI_MODEL_CHAIN (skips 503/504/429/404 immediately)
    2. Gemini Lite models (3.5-flash-lite, 3.1-flash-lite)
    3. Groq live active chat model (auto-discovered via models.list())
"""

from __future__ import annotations

import json
import os
import re
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_CHAIN = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]

# Jo model is run mein fail/timeout ho gaya, use baaki clips pe dubara try mat karo
_SKIPPED_MODELS: set[str] = set()

NON_CHAT_HINTS = (
    "whisper", "tts", "playai", "orpheus", "guard", "safeguard",
    "embed", "rerank", "moderation", "audio", "speech", "compound",
)
PREFERRED_GROQ_HINTS = (
    "gpt-oss-120b", "llama-4-maverick", "llama-4-scout",
    "qwen", "kimi", "llama-3.3", "llama", "deepseek", "gpt-oss-20b",
)


def _log(msg: str) -> None:
    print(msg, flush=True)


def get_gemini_chain(use_lite_before_groq: bool = True) -> list[str]:
    raw_chain = (os.getenv("GEMINI_MODEL_CHAIN") or "").strip()
    if raw_chain:
        models = [m.strip() for m in raw_chain.split(",") if m.strip()]
    else:
        models = list(DEFAULT_GEMINI_CHAIN)

    if not use_lite_before_groq:
        models = [m for m in models if "lite" not in m.lower()]

    return list(dict.fromkeys(models))


def _extract_json_block(raw: str) -> str:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    return txt[start : end + 1] if start != -1 and end != -1 else txt


def _get_live_groq_models(groq_client: Groq) -> list[str]:
    env_model = (os.getenv("GROQ_MODEL") or "").strip()
    candidates: list[str] = [env_model] if env_model else []

    live = groq_client.models.list().data or []
    chat_ids = [
        m.id
        for m in live
        if getattr(m, "id", None)
        and getattr(m, "active", True)
        and not any(bad in m.id.lower() for bad in NON_CHAT_HINTS)
    ]

    def _rank(mid: str) -> tuple[int, str]:
        low = mid.lower()
        for idx, hint in enumerate(PREFERRED_GROQ_HINTS):
            if hint in low:
                return (idx, mid)
        return (len(PREFERRED_GROQ_HINTS), mid)

    for mid in sorted(chat_ids, key=_rank):
        if mid not in candidates:
            candidates.append(mid)

    if not candidates:
        raise RuntimeError("Groq account par koi active chat model nahi mila.")
    return candidates[:4]


def _call_gemini_once(
    model_name: str,
    prompt: str,
    schema_cls: type[T] | None,
    temperature: float,
    timeout_ms: int,
) -> T | str:
    client = genai.Client(http_options=types.HttpOptions(timeout=timeout_ms))
    try:
        cfg_kwargs: dict = {"temperature": temperature}
        if schema_cls is not None:
            cfg_kwargs["response_mime_type"] = "application/json"
            cfg_kwargs["response_schema"] = schema_cls

        res = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        text = (res.text or "").strip()
        if not text:
            raise RuntimeError(f"Empty response from {model_name}")
        return schema_cls.model_validate_json(text) if schema_cls else text
    finally:
        try:
            client.close()
        except Exception:
            pass


def _call_groq_fallback(
    prompt: str,
    schema_cls: type[T] | None,
    temperature: float,
    system_prompt: str,
) -> tuple[T | str, str]:
    groq_client = Groq()
    models_to_try = _get_live_groq_models(groq_client)

    user_content = prompt
    if schema_cls is not None:
        schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
        user_content = (
            f"{prompt}\n\n"
            "Return ONLY a single valid JSON object strictly conforming to this JSON Schema "
            "(no markdown fences, no commentary):\n"
            f"{schema_json}"
        )

    last_err: Exception | None = None
    for model_id in models_to_try:
        _log(f"[LLMRouter] Trying Groq fallback ({model_id})...")
        try:
            kwargs: dict = {
                "model": model_id,
                "temperature": temperature,
                "timeout": 60.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            }
            if schema_cls is not None:
                kwargs["response_format"] = {"type": "json_object"}

            comp = groq_client.chat.completions.create(**kwargs)
            raw = (comp.choices[0].message.content or "").strip()
            if not raw:
                raise RuntimeError("Empty Groq response.")
            if schema_cls is not None:
                return schema_cls.model_validate_json(_extract_json_block(raw)), model_id
            return raw, model_id
        except Exception as e:
            last_err = e
            _log(f"[LLMRouter] Groq '{model_id}' failed ({str(e)[:110]}), trying next...")

    raise last_err or RuntimeError("All Groq fallback models failed.")


def generate_structured(
    prompt: str,
    schema_cls: type[T],
    *,
    temperature: float = 0.4,
    use_lite_before_groq: bool = True,
    timeout_ms: int = 35_000,
    system_prompt: str = "You are a precise assistant. Always output valid JSON matching the requested schema.",
) -> tuple[T, str]:
    """Runs active Gemini chain (skipping already-failed models) -> Groq fallback."""
    chain = [
        m for m in get_gemini_chain(use_lite_before_groq=use_lite_before_groq)
        if m not in _SKIPPED_MODELS
    ]

    for idx, model_name in enumerate(chain, start=1):
        _log(f"[LLMRouter] Trying Gemini {idx}/{len(chain)} ({model_name})...")
        try:
            parsed = _call_gemini_once(
                model_name=model_name,
                prompt=prompt,
                schema_cls=schema_cls,
                temperature=temperature,
                timeout_ms=timeout_ms,
            )
            return parsed, f"Gemini ({model_name})"  # type: ignore[return-value]
        except Exception as e:
            _SKIPPED_MODELS.add(model_name)
            _log(f"[LLMRouter] {model_name} failed (cached skip for this run) -> {str(e)[:100]}")

    parsed_groq, groq_model = _call_groq_fallback(
        prompt=prompt,
        schema_cls=schema_cls,
        temperature=temperature,
        system_prompt=system_prompt,
    )
    return parsed_groq, f"Groq ({groq_model})"  # type: ignore[return-value]
