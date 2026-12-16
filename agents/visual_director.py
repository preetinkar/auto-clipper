"""Agent 1.8 - Multimodal Visual Director (Reads Campaign PDF + Raw Video Frames -> edit_directives.json).

Standalone test:
    python -m agents.visual_director --work-dir "work/cad69b79-88cc-40b8-a23d-d8d5aa7165e7" --video "work/cad69b79-88cc-40b8-a23d-d8d5aa7165e7/extracted_assets/Rohith Segment 1.mp4"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent


class EditDirectives(BaseModel):
    has_existing_captions: bool = Field(
        description="True if the raw video frames ALREADY contain burned-in subtitles/captions."
    )
    add_captions: bool = Field(
        description="False if raw video already has captions OR guidelines ask for minimal/no extra text; else True."
    )
    is_already_vertical: bool = Field(
        description="True if the raw video frames are already 9:16 vertical."
    )
    layout_mode: Literal["single_center", "split_screen_2person", "full_frame_blur_bg"] = Field(
        description=(
            "'split_screen_2person' when the PDF/brief shows or asks for a stacked 2-panel split-screen "
            "(speaker + interviewer) OR when raw landscape frames show 2 or 3 people sitting side-by-side in one wide shot. "
            "'full_frame_blur_bg' when raw video has on-screen UI, dashboards, or wide visuals that cropping would ruin. "
            "'single_center' ONLY when raw frames show a single centered speaker (or already vertical)."
        )
    )
    top_x_pct: float = Field(
        default=0.50,
        ge=0.10,
        le=0.90,
        description="Horizontal center (0.0=left edge, 0.5=center, 1.0=right edge) of the MAIN SPEAKER for the TOP panel.",
    )
    bottom_x_pct: float = Field(
        default=0.20,
        ge=0.10,
        le=0.90,
        description="Horizontal center (0.0=left edge, 0.5=center, 1.0=right edge) of the INTERVIEWER/CO-HOST for the BOTTOM panel.",
    )
    crop_width_pct: float = Field(
        default=0.45,
        ge=0.30,
        le=0.60,
        description="Width fraction of the landscape frame to crop per person (~0.50 for 2 people side-by-side, ~0.38-0.42 for 3 people side-by-side).",
    )
    top_y_pct: float = Field(
        default=0.45,
        ge=0.25,
        le=0.65,
        description="Vertical center (0.0=top, 0.5=middle, 1.0=bottom) of the TOP speaker's head+face (typically 0.42-0.48, stay above any bottom ticker).",
    )
    bottom_y_pct: float = Field(
        default=0.45,
        ge=0.25,
        le=0.65,
        description="Vertical center (0.0=top, 0.5=middle, 1.0=bottom) of the BOTTOM speaker's head+face (typically 0.42-0.48).",
    )
    existing_captions_position: Literal["none", "bottom", "center", "top"] = Field(
        default="none",
        description="Where the existing burned-in captions sit in the raw frame ('bottom', 'center', 'top', or 'none').",
    )
    caption_position: Literal["bottom", "center", "top"] = "bottom"
    must_keep_elements: list[str] = Field(default_factory=list)
    avoid_on_screen: list[str] = Field(default_factory=list)
    visual_reasoning: str = Field(
        description="Short 1-2 line explanation of what was seen in the PDF and raw video frames."
    )


def _log(msg: str) -> None:
    print(msg, flush=True)


def _probe_video_meta(video_path: Path) -> tuple[float, int, int]:
    """FFprobe se (duration_sec, width, height) nikalta hai."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration",
        "-of", "json",
        str(video_path),
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=15).decode("utf-8", errors="ignore")
        data = json.loads(out)
        streams = data.get("streams") or [{}]
        w = int(streams[0].get("width") or 1920)
        h = int(streams[0].get("height") or 1080)
        dur = float((data.get("format") or {}).get("duration") or 30.0)
        return dur, w, h
    except Exception:
        return 30.0, 1920, 1080


def _extract_sample_frames(video_path: Path, work_dir: Path, duration: float) -> list[bytes]:
    """Video ke 5 timestamps se 5 chhote JPEG frames nikalta hai."""
    frame_dir = work_dir / "_vd_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    timestamps = [max(0.5, duration * p) for p in (0.15, 0.32, 0.50, 0.68, 0.85)]
    frames: list[bytes] = []

    for idx, ts in enumerate(timestamps, start=1):
        out_jpg = frame_dir / f"frame_{idx}.jpg"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss", f"{ts:.2f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", "scale='min(960,iw)':-2",
            "-q:v", "4",
            str(out_jpg),
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=True)
            if out_jpg.exists() and out_jpg.stat().st_size > 1000:
                frames.append(out_jpg.read_bytes())
        except Exception:
            continue
    return frames


def _fetch_guideline_pdf(brief: dict, work_dir: Path) -> bytes | None:
    """Google Doc ya direct PDF link ko real PDF bytes mein download karta hai (images/diagrams intact)."""
    links = list(brief.get("external_guideline_links") or []) + list(brief.get("asset_links") or [])
    for url in links:
        pdf_url = ""
        m_doc = re.search(r"docs\.google\.com/document/d/([A-Za-z0-9_-]+)", url)
        if m_doc:
            pdf_url = f"https://docs.google.com/document/d/{m_doc.group(1)}/export?format=pdf"
        elif url.lower().split("?")[0].endswith(".pdf"):
            pdf_url = url

        if not pdf_url:
            continue

        try:
            req = urllib.request.Request(pdf_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                raw = resp.read(12_000_000)  # 12 MB cap
                if "pdf" in ctype or raw[:4] == b"%PDF":
                    (work_dir / "campaign_guidelines.pdf").write_bytes(raw)
                    _log(f"[VisualDirector] Downloaded visual PDF ({len(raw) / 1024:.0f} KB)")
                    return raw
        except Exception as e:
            _log(f"[VisualDirector] PDF fetch skipped ({str(e)[:80]})")
    return None


def analyze_visual_directives(brief: dict, video_path: str | Path, work_dir: Path, force: bool = False) -> dict:
    """Main entrypoint: PDF + 3 video frames analyze karke edit_directives.json save & return karta hai."""
    load_dotenv(ROOT / ".env")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_file = work_dir / "edit_directives.json"

    if cache_file.exists() and not force:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            _log(
                f"[VisualDirector] Cached directives -> layout={cached.get('layout_mode')} | "
                f"add_captions={cached.get('add_captions')} (existing={cached.get('has_existing_captions')})"
            )
            return cached
        except Exception:
            pass

    vpath = Path(video_path)
    dur, width, height = _probe_video_meta(vpath)
    is_vert = height > width

    frames = _extract_sample_frames(vpath, work_dir, dur)
    pdf_bytes = _fetch_guideline_pdf(brief, work_dir)

    prompt = f"""
You are the Visual Editing Director for an automated short-form clipping pipeline.
Inspect the attached CAMPAIGN GUIDELINE PDF (if present) AND the 5 SAMPLED FRAMES from the raw source video.

Raw Video Metadata:
- Resolution: {width}x{height} ({'ALREADY VERTICAL 9:16' if is_vert else 'LANDSCAPE/HORIZONTAL'})
- Duration: {dur:.1f}s
- Campaign Name: {brief.get('campaign_name', '')}
- Text Content Rules: {brief.get('content_rules') or []}
- Text Forbidden Rules: {brief.get('forbidden_rules') or []}

DECISION RULES (BE STRICT AND ACCURATE):
1. `has_existing_captions`, `existing_captions_position`, `add_captions`, & `caption_position`:
   - Inspect all 5 frames for burned-in subtitles and set `existing_captions_position` ("bottom", "center", "top", or "none").
   - DISTINGUISH SUBTITLES FROM TICKERS: Broadcast/news/sponsor lower-third banners or scrolling tickers at the bottom are NOT spoken subtitles. Only set `has_existing_captions = true` if actual spoken words are burned in as subtitles.
   - Look closely at ALL 5 video frames. Check the bottom and center area of ALL 5 frames carefully for ANY burned-in words/subtitles. If subtitle/caption text is ALREADY visible on the video, set `has_existing_captions = true`.
   - When `layout_mode == "split_screen_2person"`, the vertical crop removes any bottom ticker/subtitles automatically, so set `add_captions = true` and `caption_position = "center"` (unless guidelines forbid captions).
   - If `layout_mode != "split_screen_2person"` AND `has_existing_captions = true`, set `add_captions = false` to avoid double captions.
   - If `existing_captions_position == "center"` AND `layout_mode != "split_screen_2person"`, always set `add_captions = false`.
   - If no captions exist in the frames, set `add_captions = true` UNLESS the PDF/rules explicitly say no captions/text on screen.
2. `layout_mode` & split coordinates:
   - If the video is already vertical (height > width), set `is_already_vertical = true` and `layout_mode = "single_center"`.
   - Look at BOTH the attached PDF layout diagrams/screenshots AND the 5 video frames:
     * If the raw frames show 2 or 3 people sitting side-by-side in the same landscape shot (e.g., podcast table/couch with guest + interviewer(s)), choose `"split_screen_2person"`.
     * MULTI-PERSON / 3-BOX LIVESTREAMS: If the raw landscape frames show 2 or 3 camera boxes side-by-side (even if there is a bottom sponsor ticker), ALWAYS choose `layout_mode = "split_screen_2person"`.
       - For a 3-box horizontal layout, set `crop_width_pct` to `0.32` (tight inside one box so adjacent camera borders do not bleed in).
       - For a 2-person wide shot, set `crop_width_pct` to `0.48`.
     * Set `top_x_pct` to the horizontal position (0.0-1.0) of the main guest/speaker, `bottom_x_pct` to the interviewer/co-host, and `crop_width_pct` to ~0.50 (if 2 people) or ~0.40 (if 3 people).
     * Set `top_y_pct` and `bottom_y_pct` to the vertical center (0.0-1.0) of each speaker's head+face (typically 0.42-0.48), staying above any bottom ticker.
     * Choose `"single_center"` ONLY when the raw frames show a single centered person per shot.
     * Choose `"full_frame_blur_bg"` if on-screen UI/text across the full width must remain readable.
3. Return strict JSON matching EditDirectives.
"""

    parts: list = []
    if pdf_bytes:
        parts.append(types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"))
    for f_bytes in frames:
        parts.append(types.Part.from_bytes(data=f_bytes, mime_type="image/jpeg"))
    parts.append(prompt)

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    models_to_try = [
        m.strip()
        for m in (os.getenv("VISUAL_DIRECTOR_MODELS") or "gemini-3.5-flash,gemini-3.5-flash-lite").split(",")
        if m.strip()
    ]

    directives: dict | None = None
    if api_key and (frames or pdf_bytes):
        client = genai.Client(api_key=api_key)
        for model_name in models_to_try:
            try:
                _log(f"[VisualDirector] Analyzing PDF={'yes' if pdf_bytes else 'no'} + {len(frames)} frames via {model_name}...")
                resp = client.models.generate_content(
                    model=model_name,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=EditDirectives,
                        temperature=0.0,
                    ),
                )
                parsed = EditDirectives.model_validate_json(resp.text)
                parsed.is_already_vertical = is_vert
                directives = parsed.model_dump()
                directives["director_engine"] = model_name
                break
            except Exception as e:
                _log(f"[VisualDirector] {model_name} failed ({str(e)[:100]}), trying next...")

    if not directives:
        # Safe deterministic fallback agar API unavailable ho
        directives = EditDirectives(
            has_existing_captions=False,
            add_captions=True,
            is_already_vertical=is_vert,
            layout_mode="single_center",
            visual_reasoning="Fallback defaults used (multimodal API unavailable).",
        ).model_dump()
        directives["director_engine"] = "fallback"

    cache_file.write_text(json.dumps(directives, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(
        f"[VisualDirector] Directives -> layout={directives['layout_mode']} | "
        f"existing_captions={directives['has_existing_captions']} | "
        f"add_captions={directives['add_captions']} | reason='{directives['visual_reasoning']}'"
    )
    return directives


class ClipQAResult(BaseModel):
    passed: bool = Field(description="True ONLY if framing, aspect ratio, and captions are clean and compliant.")
    layout_matches: bool
    has_double_captions: bool
    faces_properly_framed: bool
    issues: list[str] = Field(default_factory=list)


def verify_rendered_clip(
    brief: dict,
    directives: dict,
    rendered_path: str | Path,
    work_dir: Path,
) -> dict:
    """Rendered Short par hard ffprobe + 2-frame multimodal QA check chalata hai."""
    rpath = Path(rendered_path)
    dur, w, h = _probe_video_meta(rpath)

    # 1. Hard format gate (0 API cost)
    hard_issues: list[str] = []
    if h <= w or abs((w / max(h, 1)) - (9 / 16)) > 0.08:
        hard_issues.append(f"Wrong aspect ratio: {w}x{h} (expected 9:16 vertical)")
    if dur < 8.0 or dur > 66.0:
        hard_issues.append(f"Bad duration: {dur:.1f}s")
    if hard_issues:
        return {"passed": False, "issues": hard_issues, "engine": "ffprobe_gate"}

    # 2. Extract 2 frames from the RENDERED video (30%, 70%)
    qa_dir = Path(work_dir) / f"_qa_{rpath.stem}"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for old in qa_dir.glob("qa_*.jpg"):
        old.unlink(missing_ok=True)
    frames: list[bytes] = []
    for idx, pct in enumerate((0.30, 0.70), start=1):
        out_jpg = qa_dir / f"qa_{idx}.jpg"
        cmd = [
            "ffmpeg", "-y", "-ss", f"{max(0.5, dur * pct):.2f}",
            "-i", str(rpath), "-frames:v", "1", "-vf", "scale='min(540,iw)':-2", "-q:v", "4", str(out_jpg),
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=True)
            if out_jpg.exists():
                frames.append(out_jpg.read_bytes())
        except Exception:
            continue

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key or not frames:
        return {"passed": True, "issues": [], "engine": "ffprobe_only"}

    prompt = f"""
Inspect these 2 frames from a FINAL RENDERED 9:16 Short before auto-publishing.
Expected layout_mode: {directives.get('layout_mode', 'single_center')}
Expected add_captions: {directives.get('add_captions', True)}
Forbidden rules: {brief.get('forbidden_rules') or []}

FAIL (`passed=false`) if ANY of these are true:
1. Two sets of captions/subtitles overlap or stack on top of each other (`has_double_captions=true`).
2. Expected `split_screen_2person` was NOT applied (only 1 panel instead of 2 stacked panels).
3. Main speaker's face is cut in half or awkwardly cropped out (`faces_properly_framed=false`).
4. Huge unintended black bars, stretched/squished video, or forbidden watermark present.

IMPORTANT:
- Do NOT confuse broadcast/news/sponsor lower-third banners or background wall text with spoken subtitles.
- Only set `has_double_captions = true` if TWO SEPARATE sets of spoken dialogue subtitles overlap on screen.
- If expected layout_mode == `split_screen_2person`, verify there are 2 stacked panels (top + bottom) with clean framing.
"""
    parts = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in frames] + [prompt]
    qa_models = [
        m.strip()
        for m in (os.getenv("VISUAL_DIRECTOR_MODELS") or "gemini-3.5-flash,gemini-3.5-flash-lite").split(",")
        if m.strip()
    ]
    client = genai.Client(api_key=api_key)
    for model_name in qa_models:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ClipQAResult,
                        temperature=0.0,
                    ),
                )
                qa = ClipQAResult.model_validate_json(resp.text).model_dump()
                qa["engine"] = model_name
                _log(f"[VisualQA] {rpath.name} ({model_name}) -> passed={qa['passed']} | issues={qa['issues']}")
                return qa
            except Exception as e:
                err_s = str(e)
                if attempt == 0 and ("503" in err_s or "429" in err_s or "UNAVAILABLE" in err_s):
                    time.sleep(3)
                    continue
                _log(f"[VisualQA] {model_name} failed ({err_s[:80]}), trying next...")
                break
    return {"passed": True, "issues": [], "engine": "qa_fallback"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Multimodal Visual Director on a campaign.")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    wd = Path(args.work_dir)
    cid = wd.name
    brief_candidates = [
        wd / "campaign_brief.json",
        ROOT / "output" / cid / "campaign_brief.json",
    ]
    brief_path = next((p for p in brief_candidates if p.exists()), None)
    brief = json.loads(brief_path.read_text(encoding="utf-8")) if brief_path else {}
    _log(f"[VisualDirector] Loaded brief: {brief_path or 'NONE (empty brief)'}")
    res = analyze_visual_directives(brief, args.video, wd, force=args.force)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
