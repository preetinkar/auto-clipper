"""One structured rule set per campaign, enforced in plain Python at planning and copy time."""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agents.llm_router import generate
from agents.media import digest


class Term(BaseModel):
    term: str
    aliases: list[str] = Field(default_factory=list, description="Likely speech-to-text spellings")


class ComplianceSpec(BaseModel):
    spoken_terms: list[Term] = Field(default_factory=list, description="Words EVERY clip must contain in its speech")
    caption_phrases: list[str] = Field(default_factory=list, description="Exact text every caption/description must contain")
    required_hashtags: list[str] = Field(default_factory=list)
    required_handles: list[str] = Field(default_factory=list, description="@handles that must be tagged")
    forbidden_caption_terms: list[str] = Field(default_factory=list)
    allow_creator_credit: bool = True
    captions_policy: Literal["auto", "required", "forbidden"] = "auto"
    min_duration_sec: int = 0
    max_duration_sec: int = 0


def load_spec(brief: dict, work_dir: Path) -> ComplianceSpec:
    """Extract once per campaign; cached in compliance.json (editable) until the rules change."""
    source = {k: brief.get(k) for k in ("campaign_name", "content_rules", "forbidden_rules",
                                         "required_hashtags", "guideline_text")}
    key = digest(source)
    cache = work_dir / "compliance.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("key") == key:
            return ComplianceSpec.model_validate(data["spec"])

    prompt = f"""Convert these paid clipping campaign rules into a machine-checkable spec.
Rules:
{json.dumps(source, ensure_ascii=False, indent=2)}

- spoken_terms: ONLY words that must be HEARD/present inside each clip (e.g. "every clip needs a real X moment").
- caption_phrases: ONLY text that must appear in the post caption/description (brand mention, CTA). Never put these in spoken_terms unless the rules also require them to be said.
- allow_creator_credit=false if the rules say no socials tag, no credit, or keep the caption minimal.
- captions_policy: "forbidden" only if on-screen subtitles are banned; "required" only if explicitly demanded.
- Durations: 0 when not stated. Invent nothing."""
    spec, _ = generate(prompt, ComplianceSpec, temperature=0.0)
    spec.required_hashtags = list(dict.fromkeys(
        "#" + t.lstrip("#") for t in [*(brief.get("required_hashtags") or []), *spec.required_hashtags] if t.strip("# ")))
    cache.write_text(json.dumps({"key": key, "spec": spec.model_dump()}, indent=2, ensure_ascii=False), encoding="utf-8")
    return spec


def _tokens(text: str) -> list[str]:
    return [t[:-2] if t.endswith("'s") else t for t in re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))]


def _similar(a: str, b: str) -> bool:
    return a == b or (len(a) >= 5 and SequenceMatcher(None, a, b).ratio() >= 0.82)


def contains_term(words: list[dict], term: Term) -> bool:
    heard = [t for w in words for t in _tokens(w["word"])]
    for candidate in [term.term, *term.aliases]:
        want = _tokens(candidate)
        if not want:
            continue
        for i in range(len(heard) - len(want) + 1):
            if all(_similar(x, y) for x, y in zip(want, heard[i:i + len(want)])):
                return True
    return False


def missing_spoken(spec: ComplianceSpec, words: list[dict]) -> list[str]:
    return [t.term for t in spec.spoken_terms if not contains_term(words, t)]


def enforce_caption(text: str, spec: ComplianceSpec, extra_hashtags: list[str] | None = None,
                    fallback: str = "") -> str:
    """Return a caption that satisfies the spec no matter what the LLM wrote."""
    def clean(body: str) -> str:
        if not spec.allow_creator_credit:
            body = re.sub(r"(?im)^\s*(credit|credits|via|follow)\b.*$", "", body)
        allowed = {h.lstrip("@").lower() for h in spec.required_handles}
        body = re.sub(r"(?<!\w)@([\w.]+)", lambda m: m.group(0) if m.group(1).rstrip(".").lower() in allowed else "", body)
        return re.sub(r"\n{3,}", "\n\n", body).strip()

    def banned(body: str) -> bool:
        return any(re.search(rf"(?<!\w){re.escape(t.lower())}(?!\w)", body.lower())
                   for t in spec.forbidden_caption_terms if t.strip())

    body = clean(text)
    if banned(body):
        body = clean(fallback)
        if banned(body):
            body = ""
    for phrase in spec.caption_phrases:
        if phrase.lower() not in body.lower():
            body = f"{body}\n\n{phrase}".strip()
    for handle in spec.required_handles:
        handle = "@" + handle.lstrip("@")
        if handle.lower() not in body.lower():
            body = f"{body}\n{handle}".strip()
    present = {t.lower() for t in re.findall(r"#\w+", body)}
    missing = [t for t in dict.fromkeys([*spec.required_hashtags, *(extra_hashtags or [])]) if t.lower() not in present]
    if missing:
        body = f"{body}\n\n{' '.join(missing)}".strip()
    return body
