"""Agent 2 - Analyst (Download + Probe + Groq Whisper + Gemini Visual Fallback).

Supports YouTube URLs, Google Drive links, aur local video files.
- Speech videos: Groq Whisper (90-min auto-chunking) -> Gemini clip plan.
- Silent / music-only / B-roll videos: Auto visual fallback
  (<= 20 min: 360p proxy video upload to Gemini; > 20 min: 60 timestamped keyframes).

Standalone test:
    python -m agents.analyst --source "video.mp4" --workspace work/test
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import yt_dlp
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq
from typing import Literal

from pydantic import BaseModel, Field

from agents.llm_router import generate_structured

ROOT = Path(__file__).resolve().parent.parent
GROQ_MAX_MB = 24.0
CHUNK_DURATION_SEC = 5400  # 90 min chunks (~16 MB at 24kbps mono)
VISUAL_VIDEO_MAX_SEC = 1200.0  # <= 20 min -> 360p proxy upload; > 20 min -> keyframes
VISUAL_MAX_KEYFRAMES = 60


class ClipSegment(BaseModel):
    start: float = Field(description="Segment start time in seconds.")
    end: float = Field(description="Segment end time in seconds.")
    role: Literal["single", "hook_anchor", "main_body", "payoff"] = "single"


class PlannedClip(BaseModel):
    title: str
    hook: str
    reason: str
    segments: list[ClipSegment] = Field(
        description=(
            "1 segment for a self-contained moment, OR 2-3 chronological/stitched segments "
            "(e.g. a 5-12s intro/brand-mention hook stitched cleanly into a later 20-40s workflow/payoff)."
        )
    )
    satisfies_rules: bool = Field(
        default=True,
        description="True ONLY if the spoken transcript inside `segments` satisfies EVERY campaign content_rule.",
    )
    compliance_quote: str = Field(
        default="",
        description="Exact spoken phrase from the selected segments proving mandatory brand/topic mention exists.",
    )
    description: str = ""


class Clip(BaseModel):
    start: float
    end: float
    title: str
    description: str = ""
    hook: str = ""
    reason: str = ""
    segments: list[ClipSegment] = Field(default_factory=lambda: [])


class ClipPlan(BaseModel):
    clips: list[PlannedClip]


def _get_field(item, key):
    return item[key] if isinstance(item, dict) else getattr(item, key)


def _format_transcript_for_llm(segments: list[dict], max_chars: int = 65_000) -> str:
    """Compact [start-end] lines banata hai — 1.5 hr tak ka transcript Gemini & Groq dono mein safely fit hota hai."""
    lines: list[str] = []
    total = 0
    for seg in segments:
        start = float(seg.get("start", 0))
        end = float(seg.get("end", 0))
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        line = f"[{start:.1f}-{end:.1f}] {txt}"
        if total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def _dynamic_clip_bounds(duration: float) -> tuple[int, int]:
    if duration <= 50.0:
        return (1, 1)
    if duration <= 120.0:
        return (1, 2)
    if duration <= 240.0:
        return (1, 4)
    return (2, 6)


def _extract_mandatory_keywords(rules: list[str] | None) -> list[str]:
    out: list[str] = []
    for r in (rules or []):
        for m in re.findall(r'"([^"]+)"', str(r)):
            if m.strip():
                out.append(m.strip())
    return list(dict.fromkeys(out))


def _generate_with_retry(
    client: genai.Client,
    model_name: str,
    contents,
    config: types.GenerateContentConfig,
):
    """503/429 spikes par exponential backoff ke saath retry karta hai."""
    last_err: Exception | None = None
    for attempt in range(1, 5):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as e:
            last_err = e
            msg = str(e)
            if "503" in msg or "UNAVAILABLE" in msg or "429" in msg:
                wait_sec = 2 ** attempt
                print(f"[Analyst] Gemini busy ({attempt}/4), retrying in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            raise
    raise last_err or RuntimeError("Gemini API call failed after retries.")


def _probe_media(media_path: Path) -> tuple[float, int, int, bool]:
    """ffprobe se video ki duration, width, height, aur audio stream presence verify karta hai."""
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe system PATH mein nahi mila. FFmpeg properly install karo.")

    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,width,height:format=duration",
            "-of", "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    data = json.loads(out)
    streams = data.get("streams") or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    if not video_streams:
        raise RuntimeError(f"Video stream nahi mila (file corrupted ho sakti hai): {media_path}")

    duration = float(data.get("format", {}).get("duration") or 0.0)
    width = int(video_streams[0].get("width") or 0)
    height = int(video_streams[0].get("height") or 0)
    if duration < 5.0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video metadata ({duration}s, {width}x{height}): {media_path}")

    return duration, width, height, has_audio


def _prepare_source(source_url: str, ws: Path, slug: str) -> Path:
    """Local file, Google Drive link, ya YouTube URL se playable MP4 ready karta hai."""
    local_path = Path(source_url)
    if local_path.is_file():
        print(f"[Analyst] Using local video file: {local_path.resolve()}")
        return local_path.resolve()

    target_mp4 = ws / f"{slug}_source.mp4"
    if target_mp4.exists() and target_mp4.stat().st_size > 100_000:
        print(f"[Analyst] Source already downloaded, skipping: {target_mp4}")
        return target_mp4

    if "drive.google.com" in source_url:
        import gdown

        print(f"[Analyst] Downloading from Google Drive: {source_url}")
        gdown.download(url=source_url, output=str(target_mp4), quiet=False, fuzzy=True)
        if not target_mp4.exists():
            raise RuntimeError("Google Drive download fail hua (folder link hai ya access restricted hai).")
        return target_mp4

    if source_url.startswith(("http://", "https://")):
        print(f"[Analyst] Downloading via yt-dlp (max 1080p): {source_url}")
        ydl_opts = {
            "outtmpl": str(ws / f"{slug}_source.%(ext)s"),
            "format": (
                "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
                "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"
            ),
            "merge_output_format": "mp4",
            "playlist_items": "1",
            "noplaylist": True,
            "quiet": False,
            "no_warnings": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(source_url, download=True)
            if isinstance(info, dict) and info.get("entries"):
                info = next((e for e in info["entries"] if e), info)
            downloaded = Path(ydl.prepare_filename(info))

        if target_mp4.exists():
            return target_mp4
        if downloaded.with_suffix(".mp4").exists():
            downloaded.with_suffix(".mp4").rename(target_mp4)
            return target_mp4
        if downloaded.exists():
            return downloaded
        raise RuntimeError(f"yt-dlp download complete hua par output file nahi mili: {source_url}")

    raise RuntimeError(f"Invalid source (na local file mili, na valid URL): {source_url}")


def _transcribe_audio(audio_path: Path, ws: Path, slug: str) -> tuple[list[dict], list[dict]]:
    """Groq Whisper se word + segment timestamps nikalta hai (auto-chunking if > 24 MB)."""
    groq_client = Groq()
    size_mb = audio_path.stat().st_size / (1024 * 1024)

    if size_mb <= GROQ_MAX_MB:
        chunks = [(audio_path, 0.0)]
    else:
        print(f"[Analyst] Audio {size_mb:.1f} MB hai — 90-min chunks mein split kar raha hun...")
        chunk_pattern = ws / f"{slug}_chunk_%03d.mp3"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(audio_path),
                "-f", "segment",
                "-segment_time", str(CHUNK_DURATION_SEC),
                "-c", "copy",
                str(chunk_pattern),
            ],
            check=True,
        )
        chunk_files = sorted(ws.glob(f"{slug}_chunk_*.mp3"))
        if not chunk_files:
            raise RuntimeError("Audio chunking fail ho gayi.")

        chunks = []
        offset = 0.0
        for cf in chunk_files:
            chunks.append((cf, offset))
            dur_out = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(cf),
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            offset += float(dur_out or CHUNK_DURATION_SEC)

    all_words: list[dict] = []
    all_segments: list[dict] = []

    for idx, (chunk_path, offset) in enumerate(chunks, start=1):
        print(f"[Analyst] Transcribing chunk {idx}/{len(chunks)} via Groq Whisper...")
        with chunk_path.open("rb") as audio_file:
            transcription = groq_client.audio.transcriptions.create(
                file=(chunk_path.name, audio_file.read()),
                model="whisper-large-v3-turbo",
                response_format="verbose_json",
                timestamp_granularities=["word", "segment"],
            )

        for w in transcription.words or []:
            all_words.append(
                {
                    "word": _get_field(w, "word").strip(),
                    "start": round(float(_get_field(w, "start")) + offset, 3),
                    "end": round(float(_get_field(w, "end")) + offset, 3),
                }
            )
        for s in transcription.segments or []:
            all_segments.append(
                {
                    "start": round(float(_get_field(s, "start")) + offset, 2),
                    "end": round(float(_get_field(s, "end")) + offset, 2),
                    "text": _get_field(s, "text").strip(),
                }
            )

    return all_words, all_segments


def _has_usable_speech(words_data: list[dict], segments_data: list[dict], duration: float) -> bool:
    """Silent videos aur music-only Whisper hallucinations ko detect karta hai."""
    if not segments_data:
        return False
    min_words = 12 if duration >= 45.0 else 5
    spoken_chars = sum(len(s.get("text", "").strip()) for s in segments_data)
    return len(words_data) >= min_words and spoken_chars >= 25


def _plan_with_proxy_video(
    gemini_client: genai.Client,
    model_name: str,
    video_path: Path,
    ws: Path,
    slug: str,
    has_audio: bool,
    visual_prompt: str,
) -> str:
    """360p 1fps proxy MP4 bana kar Gemini Files API se visual clip planning karwata hai."""
    proxy_path = ws / f"{slug}_visual_proxy.mp4"
    if not proxy_path.exists():
        print("[Analyst] Creating lightweight 360p 1fps proxy for Gemini visual analysis...")
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_path),
            "-vf", "scale=-2:360,fps=1",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p",
        ]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "64k", "-ac", "1"]
        else:
            cmd += ["-an"]
        cmd.append(str(proxy_path))
        subprocess.run(cmd, check=True)

    print(f"[Analyst] Uploading proxy ({proxy_path.stat().st_size / (1024 * 1024):.1f} MB) to Gemini...")
    uploaded = gemini_client.files.upload(file=str(proxy_path))
    try:
        deadline = time.time() + 180.0
        while time.time() < deadline:
            state_name = str(getattr(uploaded.state, "name", uploaded.state)).upper()
            if state_name == "ACTIVE":
                break
            if state_name == "FAILED":
                raise RuntimeError("Gemini File API video processing FAILED.")
            time.sleep(2)
            uploaded = gemini_client.files.get(name=uploaded.name)
        else:
            raise RuntimeError("Gemini File API processing timed out.")

        res = _generate_with_retry(
            gemini_client,
            model_name,
            contents=[uploaded, visual_prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ClipPlan,
                temperature=0.25,
            ),
        )
        if not res.text:
            raise RuntimeError("Gemini ne visual video analysis se empty plan return kiya.")
        return res.text
    finally:
        try:
            gemini_client.files.delete(name=uploaded.name)
        except Exception:
            pass


def _plan_with_keyframes(
    gemini_client: genai.Client,
    model_name: str,
    video_path: Path,
    duration: float,
    visual_prompt: str,
) -> str:
    """OpenCV se up to 60 evenly-spaced timestamped keyframes nikal kar Gemini ko bhejta hai."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV se video open nahi hua: {video_path}")

    num_frames = min(VISUAL_MAX_KEYFRAMES, max(12, int(duration // 5)))
    step = duration / num_frames
    contents: list = [visual_prompt, "\nSampled video frames with exact timestamps:"]

    try:
        for i in range(num_frames):
            ts = round(min(duration - 0.5, (i + 0.5) * step), 1)
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            h, w = frame.shape[:2]
            if w > 480:
                new_h = max(2, int(h * (480 / w)))
                frame = cv2.resize(frame, (480, new_h), interpolation=cv2.INTER_AREA)

            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                contents.append(f"[Timestamp: {ts:.1f}s]")
                contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))
    finally:
        cap.release()

    if len(contents) <= 2:
        raise RuntimeError("Video se koi bhi keyframe extract nahi ho paaya.")

    print(f"[Analyst] Sending {(len(contents) - 2) // 2} timestamped keyframes to {model_name}...")
    res = _generate_with_retry(
        gemini_client,
        model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ClipPlan,
            temperature=0.25,
        ),
    )
    if not res.text:
        raise RuntimeError("Gemini ne keyframe visual analysis se empty plan return kiya.")
    return res.text


def _resolve_platforms_text(campaign_brief: dict, target_platforms: list[str] | None) -> str:
    label_map = {
        "youtube": "YouTube Shorts",
        "instagram": "Instagram Reels",
        "tiktok": "TikTok",
    }
    chosen_labels = [
        label_map.get(p.strip().lower(), p.strip())
        for p in (target_platforms or [])
        if p.strip()
    ]
    accepted = [p.strip() for p in (campaign_brief.get("accepted_platforms") or []) if p.strip()]

    if chosen_labels and accepted:
        matched = [
            a for a in accepted
            if any(c.split()[0].lower() in a.lower() for c in chosen_labels)
        ]
        effective = matched or chosen_labels
    else:
        effective = accepted or chosen_labels or ["YouTube Shorts", "Instagram Reels"]

    return ", ".join(effective)


def transcribe_only(
    source_url: str,
    campaign_brief: dict,
    workspace: str | Path = "work",
    model_name: str = "gemini-3.5-flash",
    target_platforms: list[str] | None = None,
) -> dict:
    """Source prepare + ffprobe + Whisper transcription. Returns bundle (no LLM planning)."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg system PATH mein nahi mila.")

    ws = Path(workspace)
    ws.mkdir(parents=True, exist_ok=True)

    raw_name = campaign_brief.get("campaign_name") or "campaign"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", raw_name).strip("_").lower()[:24] or "campaign"

    video_path = _prepare_source(source_url, ws, slug)
    duration, width, height, has_audio = _probe_media(video_path)
    print(f"[Analyst] Probed video: {duration:.1f}s ({width}x{height}) | Audio: {has_audio}")

    words_path = ws / f"{slug}_words.json"
    segments_path = ws / f"{slug}_segments.json"
    words_data: list[dict] = []
    segments_data: list[dict] = []

    if has_audio:
        audio_path = ws / f"{slug}_audio.mp3"
        if not audio_path.exists():
            print("[Analyst] Extracting 24kbps mono audio...")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(video_path),
                    "-vn", "-ac", "1", "-ar", "16000", "-b:a", "24k",
                    str(audio_path),
                ],
                check=True,
            )

        if words_path.exists() and segments_path.exists():
            print("[Analyst] Cached transcript found, skipping Whisper API call.")
            words_data = json.loads(words_path.read_text(encoding="utf-8"))
            segments_data = json.loads(segments_path.read_text(encoding="utf-8"))
        else:
            words_data, segments_data = _transcribe_audio(audio_path, ws, slug)
            words_path.write_text(
                json.dumps(words_data, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            segments_path.write_text(
                json.dumps(segments_data, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    else:
        print("[Analyst] Video mein audio track nahi hai — seedha visual fallback pe ja raha hun.")
        words_path.write_text("[]", encoding="utf-8")
        segments_path.write_text("[]", encoding="utf-8")

    meta_file = ws / "analysis_meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    if source_url:
        meta["source_url"] = source_url
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "video_id": slug,
        "video_path": str(video_path),
        "words_path": str(words_path),
        "segments_path": str(segments_path),
        "duration": duration,
        "has_audio": has_audio,
        "width": width,
        "height": height,
        "words": words_data,
        "segments": segments_data,
        "analysis_mode": "transcript" if _has_usable_speech(words_data, segments_data, duration) else "visual_pending",
    }


def plan_clips_from_transcript(
    transcript_bundle: dict,
    brief: dict,
    directives: dict | None = None,
    work_dir: str | Path = "work",
    model_name: str = "gemini-3.5-flash",
    target_platforms: list[str] | None = None,
) -> dict:
    """Transcript bundle se flexible clip plan (segments + compliance) banata hai."""
    ws = Path(work_dir)
    ws.mkdir(parents=True, exist_ok=True)

    video_path = Path(transcript_bundle["video_path"])
    duration = float(transcript_bundle["duration"])
    words_data = transcript_bundle.get("words") or []
    segments_data = transcript_bundle.get("segments") or []
    has_audio = bool(transcript_bundle.get("has_audio", True))
    slug = transcript_bundle["video_id"]
    words_path = Path(transcript_bundle.get("words_path") or (ws / f"{slug}_words.json"))
    segments_path = Path(transcript_bundle.get("segments_path") or (ws / f"{slug}_segments.json"))

    directives = directives or {}
    min_d = max(10, int(brief.get("min_duration_sec") or 30))
    max_d = max(min_d + 5, int(brief.get("max_duration_sec") or 60))
    min_c, max_c = _dynamic_clip_bounds(duration)

    rules_text = "\n".join(f"- {r}" for r in (brief.get("content_rules") or []))
    forbidden_text = "\n".join(f"- {r}" for r in (brief.get("forbidden_rules") or []))
    hashtags_text = " ".join(brief.get("required_hashtags") or [])
    platforms_text = _resolve_platforms_text(brief, target_platforms)
    must_keep = directives.get("must_keep_elements") or []

    mandatory_kws = _extract_mandatory_keywords(brief.get("content_rules") or [])

    gemini_client = genai.Client()
    analysis_mode = "transcript"
    engine_used = f"Gemini ({model_name})"

    raw_name = brief.get("campaign_name") or slug
    if _has_usable_speech(words_data, segments_data, duration):
        transcript_text = _format_transcript_for_llm(segments_data)
        prompt = f"""
You are a senior short-form viral video editor.
Video duration: {duration:.1f}s.
Campaign Rules (MANDATORY): {brief.get('content_rules') or []}
Forbidden Rules: {brief.get('forbidden_rules') or []}
Visual Must-Keep Elements: {must_keep}

DECISION RULES:
1. FLEXIBLE CLIP COUNT ({min_c} to {max_c} clips):
   - Do NOT force a fixed number of clips. Pick ONLY as many clips as the footage naturally supports with high retention and 100% rule compliance.
   - Total combined duration per clip should be 18s to 58s (unless the entire source video is shorter).
2. MANDATORY COMPLIANCE & SMART STITCHING:
   - Every single clip MUST independently satisfy ALL Campaign Rules (for example, if rules require a "Perplexity" moment, the speaker MUST mention it inside that clip's segments).
   - If the required brand intro/context happens early (e.g., 0s-14s) and the best standalone workflow/insight happens later (e.g., 58s-94s), STITCH them into one clip using 2 segments:
     * Segment 1 (`hook_anchor`): Clean intro/brand mention ending at a natural sentence pause (5-14s).
     * Segment 2 (`main_body`): The workflow/value segment starting cleanly on a sentence boundary (18-42s).
   - If a continuous span already contains the brand mention AND full payoff, just use 1 segment (`role="single"`).
3. Clean sentence boundaries only — never cut mid-word.

Return clips with `segments` (list of {{start,end,role}}), `title`, `hook`, `reason`, `description`, `satisfies_rules`, `compliance_quote`.

Transcript:
{transcript_text}
"""

        plan_obj, engine_used = generate_structured(
            prompt,
            ClipPlan,
            temperature=0.3,
            use_lite_before_groq=True,
            timeout_ms=90_000,
            system_prompt="You are a viral short-form video editor. Return strictly valid ClipPlan JSON.",
        )
        print(f"[Analyst] Selected {len(plan_obj.clips)} clip(s) via {engine_used}", flush=True)
        parsed_plan = {"clips": [c.model_dump() for c in plan_obj.clips]}
    else:
        print("[Analyst] Usable speech nahi mili — switching to Gemini Visual Fallback...")
        words_path.write_text("[]", encoding="utf-8")
        segments_path.write_text("[]", encoding="utf-8")
        words_data = []
        segments_data = []

        visual_prompt = f"""
You are a short-form clipping director ({platforms_text}) working on a paid Content Rewards campaign.
This video has little or no spoken dialogue (gameplay, visual edit, B-roll, or music footage).
Analyze the VISUALS (and music/action beats if audible) to pick the TOP {min_c} to {max_c} highest-retention standalone clips.

Campaign: {raw_name}
Total Source Video Duration: {duration:.1f} seconds
Allowed Clip Duration: STRICTLY between {min_d} and {max_d} seconds each.

Required Content Rules:
{rules_text or "- High-retention visual hook, peak action, reveal, or satisfying sequence."}

Forbidden Content (NEVER clip these):
{forbidden_text or "- None specified."}

Required Hashtags (include in description):
{hashtags_text or "None"}

Instructions:
- Start immediately on eye-catching motion, visual contrast, action buildup, or a clear reveal (skip static menus/loading/intros).
- End cleanly right after the payoff, climax, or scene cut.
- Timestamps must be in seconds between 0 and {duration:.1f}.
- Title must be punchy and under 60 characters.
- Write a ready-to-paste caption/description for {platforms_text} containing all required hashtags.
- Return each clip with segments: [{{"start":..,"end":..,"role":"single"}}].
"""
        if duration <= VISUAL_VIDEO_MAX_SEC:
            try:
                raw_plan_json = _plan_with_proxy_video(
                    gemini_client, model_name, video_path, ws, slug, has_audio, visual_prompt
                )
                analysis_mode = "visual_video"
            except Exception as e:
                print(f"[Analyst] Proxy video upload failed ({e}), falling back to keyframes...")
                raw_plan_json = _plan_with_keyframes(
                    gemini_client, model_name, video_path, duration, visual_prompt
                )
                analysis_mode = "visual_keyframes"
        else:
            raw_plan_json = _plan_with_keyframes(
                gemini_client, model_name, video_path, duration, visual_prompt
            )
            analysis_mode = "visual_keyframes"
        parsed_plan = json.loads(raw_plan_json)

    # Compliance check + normalize
    valid_clips = []
    for c in parsed_plan.get("clips", []):
        segs = c.get("segments")
        if not segs:
            segs = [{"start": c.get("start", 0.0), "end": c.get("end", duration), "role": "single"}]
            c["segments"] = segs

        # stitched transcript text
        text_parts = []
        for seg in segs:
            s, e = float(seg["start"]), float(seg["end"])
            for st in segments_data:
                if float(st.get("end", 0)) >= s - 1.0 and float(st.get("start", 0)) <= e + 1.0:
                    text_parts.append(st.get("text", ""))
        stitched = " ".join(text_parts)

        ok = bool(c.get("satisfies_rules", True))
        for kw in mandatory_kws:
            if kw.lower() not in stitched.lower():
                ok = False
        if not ok:
            print(f"[Analyst] Dropping non-compliant clip: {c.get('title','?')} (missing mandatory keyword)")
            continue

        # clamp segments
        clamped_segs = []
        for seg in segs:
            s = max(0.0, min(float(seg["start"]), duration - 1.0))
            e = max(s + 1.0, min(float(seg["end"]), duration))
            clamped_segs.append({"start": round(s, 2), "end": round(e, 2), "role": seg.get("role", "single")})
        c["segments"] = clamped_segs
        c["start"] = clamped_segs[0]["start"]
        c["end"] = clamped_segs[-1]["end"]
        c["satisfies_rules"] = True
        valid_clips.append(c)

    valid_clips = valid_clips[:max_c]
    parsed_plan["clips"] = valid_clips
    plan_path = ws / f"{slug}_plan.json"
    plan_path.write_text(json.dumps(parsed_plan, indent=2, ensure_ascii=False), encoding="utf-8")

    meta_file = ws / "analysis_meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    if transcript_bundle.get("source_url"):
        meta["source_url"] = transcript_bundle["source_url"]
    else:
        meta.setdefault("source_url", "")
    meta["analyst_engine"] = engine_used
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Analyst] Done ({analysis_mode})! {len(valid_clips)} clip(s) planned -> {plan_path}")
    return {
        "video_id": slug,
        "video_path": str(video_path),
        "words_path": str(words_path),
        "plan_path": str(plan_path),
        "duration": duration,
        "analysis_mode": analysis_mode,
        "required_overlay": brief.get("required_overlay_or_watermark", "None"),
    }


def run_analyst(
    source_url: str,
    campaign_brief: dict,
    workspace: str | Path = "work",
    model_name: str = "gemini-3.5-flash",
    target_platforms: list[str] | None = None,
) -> dict:
    """Backward-compatible wrapper: transcribe + plan."""
    bundle = transcribe_only(source_url, campaign_brief, workspace=workspace, model_name=model_name, target_platforms=target_platforms)
    if source_url and not bundle.get("source_url"):
        bundle["source_url"] = source_url
    return plan_clips_from_transcript(
        bundle,
        campaign_brief,
        directives=None,
        work_dir=workspace,
        model_name=model_name,
        target_platforms=target_platforms,
    )


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run Agent 2 (Analyst) standalone.")
    parser.add_argument("--source", required=True, help="YouTube URL, Drive link, or local MP4")
    parser.add_argument("--workspace", default="work/manual_test", help="Working folder")
    parser.add_argument("--brief", default=None, help="Optional path to campaign_brief.json")
    parser.add_argument(
        "--platforms",
        default="youtube,instagram",
        help="Target platforms (comma-separated: youtube, instagram, tiktok)",
    )
    args = parser.parse_args()

    if args.brief and Path(args.brief).exists():
        brief = json.loads(Path(args.brief).read_text(encoding="utf-8"))
    else:
        brief = {
            "campaign_name": "Manual Test",
            "min_duration_sec": 30,
            "max_duration_sec": 60,
            "content_rules": [],
            "forbidden_rules": [],
            "required_hashtags": ["#shorts"],
        }

    platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    result = run_analyst(args.source, brief, workspace=args.workspace, target_platforms=platforms)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()