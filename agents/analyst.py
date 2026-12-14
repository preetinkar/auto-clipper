"""Agent 2 - Analyst (Download + Probe + Groq Whisper + Gemini Clip Planner).

Supports YouTube URLs, Google Drive links, aur local video files.
Lambey podcasts (2+ hrs) ko automatically 90-min audio chunks mein tod kar
Groq Whisper pe transcribe karta hai taaki 25 MB limit kabhi hit na ho.

Standalone test:
    python -m agents.analyst --source "video.mp4" --workspace work/test
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import yt_dlp
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
GROQ_MAX_MB = 24.0
CHUNK_DURATION_SEC = 5400  # 90 min chunks (~16 MB at 24kbps mono)


class Clip(BaseModel):
    start: float
    end: float
    title: str
    description: str
    hook: str
    reason: str


class ClipPlan(BaseModel):
    clips: list[Clip]


def _get_field(item, key):
    return item[key] if isinstance(item, dict) else getattr(item, key)


def _probe_media(media_path: Path) -> tuple[float, int, int]:
    """ffprobe se video ki duration, width, aur height verify karta hai."""
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe system PATH mein nahi mila. FFmpeg properly install karo.")

    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    data = json.loads(out)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"Video stream nahi mila (file corrupted ho sakti hai): {media_path}")

    duration = float(data.get("format", {}).get("duration") or 0.0)
    width = int(streams[0].get("width") or 0)
    height = int(streams[0].get("height") or 0)
    if duration < 5.0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video metadata ({duration}s, {width}x{height}): {media_path}")

    return duration, width, height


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


def run_analyst(
    source_url: str,
    campaign_brief: dict,
    workspace: str | Path = "work",
    model_name: str = "gemini-3.8-flash",
    target_platforms: list[str] | None = None,
) -> dict:
    """Source prepare -> ffprobe -> Whisper -> Gemini rule-based viral clip plan."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg system PATH mein nahi mila.")

    ws = Path(workspace)
    ws.mkdir(parents=True, exist_ok=True)

    raw_name = campaign_brief.get("campaign_name") or "campaign"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", raw_name).strip("_").lower()[:24] or "campaign"

    # 1. Source video ready karo + ffprobe validation
    video_path = _prepare_source(source_url, ws, slug)
    duration, width, height = _probe_media(video_path)
    print(f"[Analyst] Probed video: {duration:.1f}s ({width}x{height})")

    # 2. Compressed 24kbps mono audio extract karo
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

    # 3. Groq Whisper transcription (re-run pe cached words/segments reuse honge)
    words_path = ws / f"{slug}_words.json"
    segments_path = ws / f"{slug}_segments.json"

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

    if not segments_data:
        raise RuntimeError("Transcript empty aaya — video mein speech audio nahi mila.")

    transcript_text = "\n".join(
        f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}" for s in segments_data
    )

    # 4. Gemini se campaign rules ke hisaab se clips select karwao
    min_d = max(10, int(campaign_brief.get("min_duration_sec") or 30))
    max_d = max(min_d + 5, int(campaign_brief.get("max_duration_sec") or 60))
    max_clips_rule = int(campaign_brief.get("max_clips") or 0)
    num_clips = min(max_clips_rule, 5) if max_clips_rule > 0 else 3

    rules_text = "\n".join(f"- {r}" for r in (campaign_brief.get("content_rules") or []))
    forbidden_text = "\n".join(f"- {r}" for r in (campaign_brief.get("forbidden_rules") or []))
    hashtags_text = " ".join(campaign_brief.get("required_hashtags") or [])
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
        # Sirf wahi platforms rakho jo user aur campaign dono mein common hain
        matched = [
            a for a in accepted
            if any(c.split()[0].lower() in a.lower() for c in chosen_labels)
        ]
        effective_platforms = matched or chosen_labels
    else:
        effective_platforms = accepted or chosen_labels or ["YouTube Shorts", "Instagram Reels"]

    platforms_text = ", ".join(effective_platforms)

    print(f"[Analyst] Planning {num_clips} clip(s) ({min_d}s-{max_d}s) with {model_name}...")
    gemini_client = genai.Client()
    prompt = f"""
You are a short-form clipping director ({platforms_text}) working on a paid Content Rewards campaign.
Follow EVERY campaign rule strictly so the submission is never rejected.

Campaign: {raw_name}
Total Source Video Duration: {duration:.1f} seconds
Clips to Pick: TOP {num_clips} standalone viral moments
Allowed Clip Duration: STRICTLY between {min_d} and {max_d} seconds each.

Required Content Rules:
{rules_text or "- High-retention standalone moment with an immediate hook."}

Forbidden Content (NEVER clip these):
{forbidden_text or "- None specified."}

Required Hashtags (include in description):
{hashtags_text or "None"}

Instructions:
- Start right on a strong hook, bold claim, or question (skip 'um', 'so yeah' filler).
- End cleanly on a complete thought or punchline.
- Timestamps must be in seconds between 0 and {duration:.1f}.
- Title must be punchy and under 60 characters.
- Write a ready-to-paste caption/description for {platforms_text} containing all required hashtags.

Transcript:
{transcript_text}
"""

    response = gemini_client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ClipPlan,
            temperature=0.25,
        ),
    )
    if not response.text:
        raise RuntimeError("Gemini ne empty clip plan return kiya.")

    parsed_plan = json.loads(response.text)

    # Safety clamp: out-of-bounds ya ultra-short clips filter/clamp karo
    valid_clips = []
    for c in parsed_plan.get("clips", []):
        start = max(0.0, min(float(c["start"]), duration - 5.0))
        end = max(start + 5.0, min(float(c["end"]), duration))
        if end - start >= 5.0:
            valid_clips.append({**c, "start": round(start, 2), "end": round(end, 2)})

    parsed_plan["clips"] = valid_clips
    plan_path = ws / f"{slug}_plan.json"
    plan_path.write_text(json.dumps(parsed_plan, indent=2, ensure_ascii=False), encoding="utf-8")

    # Debug report save karo
    meta_path = ws / "analysis_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "campaign_name": raw_name,
                "source_url": source_url,
                "video_path": str(video_path),
                "duration": duration,
                "resolution": [width, height],
                "clips_planned": len(valid_clips),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"[Analyst] Done! {len(valid_clips)} clip(s) planned -> {plan_path}")
    return {
        "video_id": slug,
        "video_path": str(video_path),
        "words_path": str(words_path),
        "plan_path": str(plan_path),
        "duration": duration,
        "required_overlay": campaign_brief.get("required_overlay_or_watermark", "None"),
    }


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run Agent 2 (Analyst) standalone.")
    parser.add_argument("--source", required=True, help="YouTube URL, Drive link, or local MP4")
    parser.add_argument("--workspace", default="work/manual_test", help="Working folder")
    parser.add_argument("--brief", default=None, help="Optional path to campaign_brief.json")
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

    result = run_analyst(args.source, brief, workspace=args.workspace)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()