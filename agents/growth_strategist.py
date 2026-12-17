"""Agent 2.5 - Copywriter: one LLM call per campaign, rules enforced in code afterwards."""
from __future__ import annotations

import json

from pydantic import BaseModel, Field

from agents.compliance import ComplianceSpec, enforce_caption
from agents.llm_router import LLMUnavailable, generate


class ClipCopy(BaseModel):
    clip_id: str
    youtube_title: str
    youtube_description: str
    instagram_caption: str
    hashtags: list[str] = Field(default_factory=list)


class CopyBatch(BaseModel):
    clips: list[ClipCopy]


def write_copy(brief: dict, spec: ComplianceSpec, clips: dict[str, dict]) -> dict[str, dict]:
    """clips: {clip_id: {title, hook, transcript}} -> {clip_id: copy fields}."""
    payload = [{"clip_id": cid, "title": c["title"], "hook": c.get("hook", ""),
                "transcript": c.get("transcript", "")[:2500]} for cid, c in clips.items()]
    prompt = f"""Write post copy for these short clips, specific to what is said in each. No filler, no invented facts.
Campaign: {brief.get('campaign_name')}
Rules: {brief.get('content_rules') or []}
Forbidden: {brief.get('forbidden_rules') or []}
Must appear verbatim in every description and caption: {spec.caption_phrases}
{'You may credit the creator by name.' if spec.allow_creator_credit else 'No credit lines, no @mentions.'}
youtube_title: under 70 characters. descriptions: 2-4 short lines. hashtags: 3-5.
Clips:
{json.dumps(payload, ensure_ascii=False, indent=1)}"""
    try:
        batch, _ = generate(prompt, CopyBatch, temperature=0.6)
        written = {c.clip_id: c for c in batch.clips}
    except LLMUnavailable as e:
        print(f"[Copy] LLM unavailable, using plain compliant captions: {e}", flush=True)
        written = {}

    out = {}
    for cid, clip in clips.items():
        c = written.get(cid)
        fallback = clip.get("hook") or clip["title"]
        tags = c.hashtags[:5] if c else []
        title = enforce_title(c.youtube_title if c else clip["title"], spec)
        out[cid] = {
            "youtube_title": title,
            "youtube_description": enforce_caption(c.youtube_description if c else fallback, spec,
                                                   [*("#" + t.lstrip("#") for t in tags), "#shorts"], fallback),
            "instagram_caption": enforce_caption(c.instagram_caption if c else fallback, spec,
                                                 [*("#" + t.lstrip("#") for t in tags), "#reels"], fallback),
        }
    return out


def enforce_title(title: str, spec: ComplianceSpec) -> str:
    title = " ".join(title.replace("<", "").replace(">", "").split())
    for term in spec.forbidden_caption_terms:
        if term.strip() and term.lower() in title.lower():
            title = "Watch this"
    return title[:95] or "Watch this"
