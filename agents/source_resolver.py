import os
import re
import json
import time
from urllib.parse import urlparse
import yt_dlp
from pydantic import BaseModel
from google import genai
from google.genai import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_FILE = ROOT / "processed_videos.txt"

# 5 min se chhote (Shorts/trailers) aur 1 hr 55 min se bade (Groq 25MB limit risk) skip karo
MIN_VIDEO_SEC = 90
MAX_VIDEO_SEC = 6900


def get_processed_ids() -> set[str]:
    if not PROCESSED_FILE.exists():
        return set()
    with open(PROCESSED_FILE, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def mark_video_processed(video_id: str) -> None:
    if not video_id:
        return
    with open(PROCESSED_FILE, "a", encoding="utf-8") as f:
        f.write(f"{video_id}\n")


def _extract_yt_video_id(url: str) -> str | None:
    if "/shorts/" in url:
        return None
    m = re.search(r"(?:v=|youtu\.be/|/live/)([a-zA-Z0-9_-]{11})", url)
    return m.group(1) if m else None


def _normalize_channel_videos_url(url: str) -> str | None:
    """Kisi bhi YouTube channel URL ko seedha uske /videos tab pe normalize karta hai."""
    parsed = urlparse(url.strip())
    if parsed.netloc not in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        return None
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if not parts:
        return None

    # Formats: /@handle, /channel/UC..., /c/name, /user/name
    if parts[0].startswith("@"):
        return f"https://www.youtube.com/{parts[0]}/videos"
    if parts[0] in {"channel", "c", "user"} and len(parts) >= 2:
        return f"https://www.youtube.com/{parts[0]}/{parts[1]}/videos"
    return None


def _fetch_channel_videos(channel_videos_url: str, max_items: int = 15) -> list[dict]:
    """yt-dlp se bina download kiye channel ke latest videos ki list nikalta hai."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "playlistend": max_items,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_videos_url, download=False)

    entries = info.get("entries") or [] if isinstance(info, dict) else []
    results = []
    for e in entries:
        if not e or not e.get("id"):
            continue
        vid = e["id"]
        results.append({
            "video_id": vid,
            "url": f"https://www.youtube.com/watch?v={vid}",
            "title": e.get("title") or "Untitled",
            "duration": int(e.get("duration") or 0),
            "channel": e.get("channel") or e.get("uploader") or "",
            "channel_url": e.get("channel_url") or "",
            "live_status": e.get("live_status") or "",
        })
    return results


def _search_youtube(query: str, max_results: int = 10) -> list[dict]:
    """YouTube pe search karke top candidate videos + unke channel URLs nikalta hai."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)

    entries = info.get("entries") or [] if isinstance(info, dict) else []
    results = []
    for e in entries:
        if not e or not e.get("id"):
            continue
        vid = e["id"]
        results.append({
            "video_id": vid,
            "url": f"https://www.youtube.com/watch?v={vid}",
            "title": e.get("title") or "Untitled",
            "duration": int(e.get("duration") or 0),
            "channel": e.get("channel") or e.get("uploader") or "",
            "channel_url": e.get("channel_url") or e.get("uploader_url") or "",
            "live_status": e.get("live_status") or "",
        })
    return results


def _filter_candidates(videos: list[dict], processed: set[str]) -> list[dict]:
    """Processed videos, active livestreams, Shorts, aur oversized streams ko filter karta hai."""
    good = []
    fallback = []
    for v in videos:
        if v["video_id"] in processed:
            continue
        if v["live_status"] in {"is_live", "is_upcoming"}:
            continue
        dur = v["duration"]
        if MIN_VIDEO_SEC <= dur <= MAX_VIDEO_SEC:
            good.append(v)
        elif dur == 0 or dur >= 65:
            # Agar duration metadata missing ho ya thoda bada/chhota ho toh fallback mein rakho
            fallback.append(v)
    return good or fallback


def _generate_with_retry(
    client: genai.Client,
    model_name: str,
    contents: str,
    config: types.GenerateContentConfig,
):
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
                wait_sec = 2 ** attempt  # 2s, 4s, 8s, 16s
                print(f"[SourceResolver] Gemini busy ({attempt}/4), retrying in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            raise
    raise last_err or RuntimeError("Gemini API call failed after retries.")


def _pick_best_video_with_gemini(candidates: list[dict], brief: dict) -> dict:
    """Gemini se verify karwata hai ki video official creator ka hai aur campaign rules se match karta hai."""
    if len(candidates) == 1:
        return candidates[0]

    class VideoChoice(BaseModel):
        chosen_index: int
        reason: str

    lines = [
        f"[{i}] Title: {v['title']} | Channel: {v['channel']} | Duration: {v['duration']}s | URL: {v['url']}"
        for i, v in enumerate(candidates)
    ]

    prompt = f"""
Pick the SINGLE best YouTube video to clip for this Content Rewards campaign.

Campaign Name: {brief.get('campaign_name')}
Target Creator/Brand: {brief.get('creator_name', '')}
Content Rules: {brief.get('content_rules', [])}

Selection Priority:
1. MUST belong to the official creator/brand channel (reject random fan reupload or third-party clip channels).
2. Match the campaign's actual niche and rules (gaming, streams, vlogs, films/trailers, comedy, commentary, tutorials, brand showcases, or podcasts) — pick the video with the highest viral clip potential.
3. Return the 0-based `chosen_index` from the list below.

Candidate Videos:
{chr(10).join(lines)}
"""

    client = genai.Client()
    res = _generate_with_retry(
        client,
        "gemini-3.8-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=VideoChoice,
            temperature=0.0,
        ),
    )
    if not res.text: return candidates[0]
    data = json.loads(res.text)
    idx = int(data.get("chosen_index", 0))
    if 0 <= idx < len(candidates):
        print(f"[SourceResolver] Gemini picked [{idx}]: {data.get('reason')}")
        return candidates[idx]
    return candidates[0]


def resolve_source_video(brief: dict) -> dict:
    """
    CampaignBrief se guaranteed ek downloadable video (URL + video_id) nikal kar deta hai.
    Level 1: Direct Video / Drive URL
    Level 2: Channel URL ya @handle -> /videos tab se latest fresh video
    Level 3: Sirf Creator Name -> YouTube search -> official channel verify -> fresh video
    """
    processed = get_processed_ids()
    source_urls = brief.get("source_urls") or []

    # --- LEVEL 1: Direct YouTube Video ya Google Drive link ---
    for u in source_urls:
        if "drive.google.com" in u:
            print(f"[SourceResolver] Level 1 (Google Drive): {u}")
            return {"video_id": "", "url": u, "title": brief["campaign_name"]}

        vid = _extract_yt_video_id(u)
        if vid and vid not in processed:
            print(f"[SourceResolver] Level 1 (Direct YouTube Video): {u}")
            return {"video_id": vid, "url": u, "title": brief["campaign_name"]}

    # --- LEVEL 2: Channel URL ya @handle ---
    channel_videos_url = None
    for u in source_urls:
        normalized = _normalize_channel_videos_url(u)
        if normalized:
            channel_videos_url = normalized
            break

    if not channel_videos_url:
        handle = (brief.get("youtube_handle") or "").strip().lstrip("@")
        if handle:
            channel_videos_url = f"https://www.youtube.com/@{handle}/videos"

    if channel_videos_url:
        print(f"[SourceResolver] Level 2 (Channel /videos tab): {channel_videos_url}")
        try:
            videos = _fetch_channel_videos(channel_videos_url, max_items=15)
            candidates = _filter_candidates(videos, processed)
            if candidates:
                chosen = _pick_best_video_with_gemini(candidates[:8], brief)
                return chosen
        except Exception as e:
            print(f"[SourceResolver] Channel fetch failed ({e}), falling back to YouTube search...")

    # --- LEVEL 3: No URL/Handle -> YouTube Search by Creator/Campaign Name ---
    creator = (brief.get("creator_name") or brief.get("campaign_name") or "").strip()
    if not creator:
        raise RuntimeError("Campaign brief mein na URL hai aur na hi creator_name.")

    print(f"[SourceResolver] Level 3 (YouTube Auto-Search): '{creator}'")
    search_results = _search_youtube(f"{creator} official", max_results=10)
    if not search_results:
        search_results = _search_youtube(creator, max_results=10)

    candidates = _filter_candidates(search_results, processed)
    if not candidates:
        raise RuntimeError(f"'{creator}' ke liye koi fresh long-form YouTube video nahi mila.")

    # Gemini official channel wala best video pick karega
    chosen = _pick_best_video_with_gemini(candidates, brief)

    # Bonus: Agar official channel URL mila toh seedha uske latest /videos tab se bhi check kar sakte ho
    print(f"[SourceResolver] Resolved Video -> {chosen['title']} ({chosen['url']})")
    return chosen