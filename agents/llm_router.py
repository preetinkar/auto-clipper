"""LLM router: retry with backoff, per-model circuit breaker, Groq text fallback. Thread-safe."""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(RuntimeError):
    """Every provider failed. Callers must defer the work, never assume success."""


_lock = threading.Lock()
_open_until: dict[str, float] = {}
_strikes: dict[str, int] = {}


def _log(msg: str) -> None:
    print(msg, flush=True)


def models_from_env(var: str = "GEMINI_MODEL_CHAIN") -> list[str]:
    raw = os.getenv(var) or "gemini-3.5-flash,gemini-3.5-flash-lite"
    return [m.strip() for m in raw.split(",") if m.strip()]


def _trip(model: str, seconds: float | None = None) -> None:
    with _lock:
        _strikes[model] = _strikes.get(model, 0) + 1
        cool = seconds or min(600, 60 * 2 ** (_strikes[model] - 1))
        _open_until[model] = time.time() + cool
    _log(f"[LLM] {model} cooling down for {cool:.0f}s")


def _reset(model: str) -> None:
    with _lock:
        _strikes.pop(model, None)
        _open_until.pop(model, None)


def _is_open(model: str) -> bool:
    with _lock:
        return _open_until.get(model, 0) > time.time()


def _transient(err: str) -> bool:
    return any(k in err for k in ("429", "500", "502", "503", "504", "UNAVAILABLE",
                                  "RESOURCE_EXHAUSTED", "timed out", "Timeout", "DEADLINE"))


def _gemini(model: str, contents, schema, temperature: float, timeout_ms: int):
    client = genai.Client(http_options=types.HttpOptions(timeout=timeout_ms))
    try:
        cfg: dict = {"temperature": temperature}
        if schema is not None:
            cfg.update(response_mime_type="application/json", response_schema=schema)
        res = client.models.generate_content(model=model, contents=contents,
                                             config=types.GenerateContentConfig(**cfg))
        text = (res.text or "").strip()
        if not text:
            raise RuntimeError("empty response")
        return schema.model_validate_json(text) if schema else text
    finally:
        client.close()


def _groq(prompt: str, schema, temperature: float, system_prompt: str):
    from groq import Groq

    client = Groq()
    models = [m for m in (os.getenv("GROQ_MODEL"), "openai/gpt-oss-120b", "openai/gpt-oss-20b") if m]
    user = prompt
    if schema is not None:
        user += ("\n\nReturn ONLY one JSON object matching this JSON Schema:\n"
                 + json.dumps(schema.model_json_schema()))
    last = None
    for model in dict.fromkeys(models):
        if _is_open(model):
            continue
        try:
            kwargs: dict = {"model": model, "temperature": temperature, "timeout": 90.0,
                            "messages": [{"role": "system", "content": system_prompt},
                                         {"role": "user", "content": user}]}
            if schema is not None:
                kwargs["response_format"] = {"type": "json_object"}
            raw = (client.chat.completions.create(**kwargs).choices[0].message.content or "").strip()
            if schema is None:
                return raw, model
            match = re.search(r"\{.*\}", raw, re.S)
            return schema.model_validate_json(match.group(0) if match else raw), model
        except Exception as e:
            last = e
            _log(f"[LLM] Groq {model} failed: {str(e)[:120]}")
            _trip(model)
    raise LLMUnavailable(f"Groq unavailable: {last}")


def generate(contents, schema: type[T] | None = None, *, models: list[str] | None = None,
             temperature: float = 0.2, timeout_ms: int = 90_000, groq_fallback: bool = True,
             system_prompt: str = "You output only valid JSON matching the schema.") -> tuple[T, str]:
    """contents: str, or a list of parts (multimodal; Groq fallback is skipped then)."""
    errors: list[str] = []
    chain = models or models_from_env()
    with _lock:
        wait = min(_open_until.get(m, 0) for m in chain) - time.time()
    if 0 < wait <= 120:  # short outage: waiting beats deferring the whole campaign
        time.sleep(wait)
    for model in chain:
        if _is_open(model):
            errors.append(f"{model}: cooling down")
            continue
        for attempt in range(2):
            try:
                started = time.time()
                out = _gemini(model, contents, schema, temperature, timeout_ms)
                _reset(model)
                _log(f"[LLM] {schema.__name__ if schema else 'text'} answered by {model} in {time.time() - started:.0f}s")
                return out, f"Gemini ({model})"
            except Exception as e:
                err = str(e)
                _log(f"[LLM] {model} attempt {attempt + 1} failed: {err[:140]}")
                errors.append(f"{model}: {err[:100]}")
                if "PerDay" in err or "per day" in err:
                    _trip(model, 3600)
                    break
                if "404" in err:
                    _trip(model, 3600)
                    break
                if "timed out" in err or "DEADLINE" in err:
                    _trip(model)
                    break  # retrying a slow request just repeats the wait
                if not _transient(err):
                    break  # bad request / schema problem: cooling down would not help
                if attempt == 1:
                    _trip(model)
                else:
                    time.sleep(2 ** (attempt + 1) + random.random())
    if groq_fallback and isinstance(contents, str):
        out, model = _groq(contents, schema, temperature, system_prompt)
        return out, f"Groq ({model})"
    raise LLMUnavailable("; ".join(errors[-4:]) or "no models configured")


def generate_structured(prompt: str, schema_cls: type[T], *, temperature: float = 0.4,
                        use_lite_before_groq: bool = True, timeout_ms: int = 60_000,
                        system_prompt: str = "You output only valid JSON matching the schema.") -> tuple[T, str]:
    """Backward-compatible entry point used by scout and source resolver."""
    models = models_from_env()
    if not use_lite_before_groq:
        models = [m for m in models if "lite" not in m]
    return generate(prompt, schema_cls, models=models, temperature=temperature,
                    timeout_ms=timeout_ms, system_prompt=system_prompt)
