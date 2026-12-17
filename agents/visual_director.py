"""Agent 1.8 - Visual Director (semantic choices only) + fail-closed Visual QA."""
from __future__ import annotations

import os
import re
import threading
import urllib.request
from pathlib import Path
from typing import Literal

import cv2
from google.genai import types
from pydantic import BaseModel, Field

from agents import media
from agents.llm_router import LLMUnavailable, generate, models_from_env
from agents.state import atomic_write, read_json


class EditDirectives(BaseModel):
    layout_mode: Literal["single_center", "split_screen_2person", "full_frame_blur_bg"]
    existing_captions_position: Literal["none", "bottom", "center", "top"] = Field(
        description="Burned-in SPOKEN-WORD subtitles in the raw frames (not tickers, banners or signs)")
    top_x_pct: float = Field(0.5, ge=0, le=1, description="Horizontal position of the main speaker")
    bottom_x_pct: float = Field(0.2, ge=0, le=1, description="Horizontal position of the second person")
    bottom_overlay_pct: float = Field(0.0, ge=0, le=0.3, description="Height of a bottom ticker/banner to cut off")
    must_keep_elements: list[str] = Field(default_factory=list)
    visual_reasoning: str = ""


class QAResult(BaseModel):
    has_double_captions: bool
    faces_properly_framed: bool
    has_forbidden_content: bool
    issues: list[str] = Field(default_factory=list)


# Parallel uploads share one home connection and all time out together.
_vision_slot = threading.Lock()


def _vision(parts, schema, seconds: int = 90):
    with _vision_slot:
        return generate(parts, schema, temperature=0.0, groq_fallback=False, timeout_ms=seconds * 1000,
                        models=models_from_env("VISUAL_DIRECTOR_MODELS"))


class GuidelineNotes(BaseModel):
    visual_rules: list[str] = Field(description="Short rules about layout, captions, overlays and what to show")


def guideline_notes(brief: dict, campaign_dir: Path, pdf: bytes | None) -> str:
    """Read the PDF once per campaign and reuse the result as text."""
    text = (brief.get("guideline_text") or "")[:3000]
    if not pdf:
        return text
    cache = campaign_dir / f"guideline_notes_{media.digest(len(pdf), pdf[-4096:].hex())}.json"
    if cache.exists():
        return "\n".join(read_json(cache, []))
    print(f"[VisualDirector] Reading the guideline PDF once ({len(pdf) / 1e6:.1f} MB)...", flush=True)
    try:
        notes, _ = _vision([types.Part.from_bytes(data=pdf, mime_type="application/pdf"),
                            "List the visual editing rules in this clipping guideline, including what its "
                            "example screenshots show (layout, captions, overlays)."], GuidelineNotes, 150)
    except LLMUnavailable as e:
        print(f"[VisualDirector] PDF not readable right now, continuing with text rules: {e}", flush=True)
        return text
    atomic_write(cache, notes.visual_rules)
    return "\n".join(notes.visual_rules)


def _frames(video, duration: float, fractions, width: int) -> list:
    cap = cv2.VideoCapture(str(video))
    parts = []
    for f in fractions:
        cap.set(cv2.CAP_PROP_POS_MSEC, duration * f * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        if frame.shape[1] > width:
            frame = cv2.resize(frame, (width, int(frame.shape[0] * width / frame.shape[1])))
        parts.append(types.Part.from_bytes(data=cv2.imencode(".jpg", frame)[1].tobytes(), mime_type="image/jpeg"))
    cap.release()
    return parts


def fetch_guideline_pdf(brief: dict, campaign_dir: Path) -> bytes | None:
    """Downloaded once per campaign, images intact."""
    cached = campaign_dir / "campaign_guidelines.pdf"
    if cached.exists():
        return cached.read_bytes()
    for url in [*(brief.get("external_guideline_links") or []), *(brief.get("asset_links") or [])]:
        doc = re.search(r"docs\.google\.com/document/d/([A-Za-z0-9_-]+)", url)
        if doc:
            url = f"https://docs.google.com/document/d/{doc.group(1)}/export?format=pdf"
        elif not url.lower().split("?")[0].endswith(".pdf"):
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read(15_000_001)
            if raw[:4] == b"%PDF" and len(raw) <= 15_000_000:
                cached.write_bytes(raw)
                return raw
        except Exception as e:
            print(f"[VisualDirector] PDF fetch failed: {str(e)[:80]}", flush=True)
    return None


def analyze_visual_directives(brief: dict, video, cache_dir: Path, guidance: str = "") -> dict:
    """Raises LLMUnavailable instead of guessing: a wrong 'no captions' guess causes double captions."""
    rules = [brief.get("content_rules"), brief.get("forbidden_rules")]
    cache = cache_dir / f"directives_{media.digest(media.fingerprint(video), rules, guidance)}.json"
    if cache.exists():
        return read_json(cache, {})
    info = media.probe(video)
    parts: list = _frames(video, info["duration"], (0.1, 0.3, 0.5, 0.7, 0.9), 768)
    parts.append(f"""Frames from a raw {info['width']}x{info['height']} video.
Rules: {rules}
Visual guideline notes: {guidance or 'none'}
Choose layout_mode: split_screen_2person if 2+ people/camera boxes share the frame or the guideline shows a
stacked split; full_frame_blur_bg if wide on-screen UI must stay readable; else single_center.
Report burned-in subtitles of spoken words (check every frame; tickers and banners are NOT subtitles).
Exact crop coordinates are computed by face detection; only say which side each person is on.""")
    d, engine = _vision(parts, EditDirectives)
    result = {**d.model_dump(), "director_engine": engine}
    atomic_write(cache, result)
    print(f"[VisualDirector] {result['layout_mode']}, source captions={result['existing_captions_position']} ({engine})", flush=True)
    return result


def _local_issues(clip: Path, expected: dict) -> list[str]:
    info = media.probe(clip)
    issues = []
    if (info["width"], info["height"]) != (1080, 1920):
        issues.append(f"wrong size {info['width']}x{info['height']}")
    if abs(info["duration"] - expected["duration"]) > 0.7:
        issues.append(f"duration {info['duration']:.1f}s, expected {expected['duration']:.1f}s")
    if expected.get("has_audio") and not info["has_audio"]:
        issues.append("audio track missing")
    cap = cv2.VideoCapture(str(clip))
    dark = 0
    for f in (0.1, 0.3, 0.5, 0.7, 0.9):
        cap.set(cv2.CAP_PROP_POS_MSEC, info["duration"] * f * 1000)
        ok, frame = cap.read()
        dark += 1 if not ok or frame.mean() < 8 else 0
    cap.release()
    if dark >= 3:
        issues.append("video is mostly black")
    return issues


def verify_rendered_clip(brief: dict, clip: Path, expected: dict) -> dict:
    """verdict: pass | fail | defer. 'defer' is never published; it is re-checked on the next run."""
    issues = _local_issues(clip, expected)
    if issues:
        return {"verdict": "fail", "issues": issues, "engine": "local"}
    duration = media.probe(clip)["duration"]
    parts = _frames(clip, duration, (0.05, 0.25, 0.5, 0.75, 0.95), 540)
    parts.append(f"""Frames from a finished 9:16 Short about to be auto-published.
Forbidden by campaign: {brief.get('forbidden_rules') or []}
has_double_captions: two separate sets of spoken-word subtitles visible at once (tickers/signs don't count).
faces_properly_framed: false only if a main person's face is cut off or missing.
has_forbidden_content: a forbidden watermark, tag or element is visible.""")
    try:
        r, engine = _vision(parts, QAResult)
    except LLMUnavailable as e:
        if os.getenv("QA_ALLOW_LOCAL_ONLY") == "1":
            return {"verdict": "pass", "issues": [], "engine": "local-only"}
        return {"verdict": "defer", "issues": [f"vision unavailable: {e}"], "engine": "none"}
    bad = r.has_double_captions or not r.faces_properly_framed or r.has_forbidden_content
    return {"verdict": "fail" if bad else "pass", "engine": engine, **r.model_dump()}
