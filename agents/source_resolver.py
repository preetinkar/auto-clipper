"""Agent 1.5 - Source Resolver (source_links + drive_asset_links + LLM Router fallback)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yt_dlp
from dotenv import load_dotenv
from pydantic import BaseModel

from agents.llm_router import generate_structured

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov")


class SourceChoice(BaseModel):
    is_valid_match: bool
    chosen_index: int
    reason: str


def _log(msg: str) -> None:
    print(msg, flush=True)


def _find_cached_video(work_dir: Path) -> Path | None:
    for ext in VIDEO_EXTS:
        matches = sorted(work_dir.glob(f"source*{ext}"))
        if matches and matches[0].stat().st_size > 1_000_000:
            return matches[0]
    return None


def _is_direct_yt_video(url: str) -> bool:
    return bool(re.search(r"(youtube\.com/watch\?v=|youtu\.be/[A-Za-z0-9_-]{8,})", url, re.I))


def _is_yt_channel_or_playlist(url: str) -> bool:
    return bool(re.search(r"youtube\.com/(@|channel/|c/|user/|playlist\?list=)", url, re.I))


def _extract_yt_candidates(url_or_query: str, max_items: int = 6) -> list[dict]:
    """Channel, playlist, ya ytsearch se candidate long-form videos list karta hai."""
    target = url_or_query.strip()
    if re.search(r"youtube\.com/(@[^/]+|channel/[^/]+|c/[^/]+)/?$", target, re.I):
        target = target.rstrip("/") + "/videos"

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "playlistend": max_items,
    }
    candidates: list[dict] = []
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(target, download=False) or {}
        entries = info.get("entries") or []
        for e in entries:
            if not e:
                continue
            vid_url = e.get("url") or e.get("webpage_url") or ""
            if vid_url and not vid_url.startswith("http"):
                vid_url = f"https://www.youtube.com/watch?v={vid_url}"
            dur = int(e.get("duration") or 0)
            # Shorts (< 2 min) aur 4hr+ live streams avoid karo
            if dur and (dur < 120 or dur > 14400):
                continue
            if vid_url:
                candidates.append(
                    {
                        "title": e.get("title") or "Untitled",
                        "url": vid_url,
                        "duration_sec": dur,
                        "channel": e.get("channel") or e.get("uploader") or "",
                    }
                )
    except Exception as e:
        _log(f"[SourceResolver] Candidate lookup skipped for '{target}': {str(e)[:100]}")
    return candidates


def _pick_best_candidate_via_llm(brief: dict, candidates: list[dict]) -> dict:
    if len(candidates) == 1:
        return candidates[0]

    indexed = [{"index": i, **c} for i, c in enumerate(candidates)]
    prompt = f"""
Pick the SINGLE best long-form source video to clip into high-retention Shorts/Reels for this campaign.

Campaign Name: {brief.get('campaign_name', '')}
Creator Name: {brief.get('creator_name', '')}
Content Rules: {brief.get('content_rules') or 'None'}
Forbidden Rules: {brief.get('forbidden_rules') or 'None'}

Candidates:
{json.dumps(indexed, indent=2, ensure_ascii=False)}

STRICT VALIDATION:
- If NONE of the candidates genuinely match the campaign creator and content rules (for example, unrelated stories/compilations when brand/product footage is required), set `is_valid_match = false` and explain why in `reason`.
- Only set `is_valid_match = true` if the chosen video is real clippable footage for this exact campaign (ideally 8–90 minutes).
"""
    choice, engine = generate_structured(
        prompt,
        SourceChoice,
        temperature=0.1,
        use_lite_before_groq=True,
        system_prompt="You validate and select the best source video for clipping. Never pick unrelated videos. Return valid JSON only.",
    )
    if not choice.is_valid_match:
        raise RuntimeError(f"Koi valid source video campaign rules match nahi karti ({engine}): {choice.reason}")

    idx = choice.chosen_index if 0 <= choice.chosen_index < len(candidates) else 0
    picked = candidates[idx]
    _log(f"[SourceResolver] Picked via {engine}: '{picked['title']}' ({choice.reason})")
    return picked


def _download_with_ytdlp(url: str, work_dir: Path) -> Path:
    out_tmpl = str(work_dir / "source.%(ext)s")
    attempts = [
        {
            # Default yt-dlp client + koi strict ext=mp4 lock nahi (merge_output_format mp4 bana dega)
            "format": "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
        },
        {
            "format": "b[height<=1080]/b",
            "extractor_args": {"youtube": {"player_client": ["mweb", "web"]}},
        },
    ]

    last_err: Exception | None = None
    for i, extra in enumerate(attempts, start=1):
        ydl_opts = {
            "merge_output_format": "mp4",
            "outtmpl": out_tmpl,
            "noplaylist": True,
            "quiet": False,
            "no_warnings": True,
            "retries": 3,
            "fragment_retries": 3,
            **extra,
        }
        _log(f"[SourceResolver] Downloading source (attempt {i}/{len(attempts)}) -> {url}")
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                fname = Path(ydl.prepare_filename(info))
                mp4_path = fname.with_suffix(".mp4")
                if mp4_path.exists():
                    return mp4_path
                if fname.exists():
                    return fname
        except Exception as e:
            last_err = e
            err_msg = str(e)
            _log(f"[SourceResolver] Download attempt {i} failed: {err_msg[:120]}")
            if "drm protected" in err_msg.lower():
                raise RuntimeError(f"DRM_PROTECTED: {url}") from e

    cached = _find_cached_video(work_dir)
    if cached:
        return cached
    raise RuntimeError(f"Source video download failed after retries: {last_err}")


def _try_download_drive_assets(drive_links: list[str], work_dir: Path) -> tuple[Path, str] | None:
    """Google Drive file ya folder se pehla usable video download karta hai."""
    for link in drive_links:
        # 1. Direct Drive file link -> yt-dlp natively handle karta hai
        if "/file/d/" in link or "open?id=" in link:
            try:
                path = _download_with_ytdlp(link, work_dir)
                return path, link
            except Exception as e:
                _log(f"[SourceResolver] Direct Drive file download failed ({str(e)[:90]}), trying next...")
                continue

        # 2. Drive folder link -> optional gdown support (pip install gdown)
        if "/folders/" in link:
            try:
                import gdown  # type: ignore

                drive_dir = work_dir / "drive_assets"
                drive_dir.mkdir(parents=True, exist_ok=True)
                _log(f"[SourceResolver] Fetching Drive folder assets via gdown -> {link}")
                gdown.download_folder(url=link, output=str(drive_dir), quiet=False, remaining_ok=True)
                videos = [p for p in drive_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.stat().st_size > 1_000_000]
                if videos:
                    videos.sort(key=lambda p: p.stat().st_size, reverse=True)
                    return videos[0], link
            except ImportError:
                _log("[SourceResolver] Drive folder download ke liye `pip install gdown` chahiye — falling back to YouTube source.")
            except Exception as e:
                _log(f"[SourceResolver] Drive folder download skipped ({str(e)[:90]}).")
    return None


def resolve_source(brief: dict, work_dir: Path) -> dict:
    """Main entrypoint called by main.py. Returns dict with video_path and source_url."""
    load_dotenv(ROOT / ".env")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    meta_file = work_dir / "analysis_meta.json"
    existing_meta: dict = {}
    if meta_file.exists():
        try:
            existing_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    cached = _find_cached_video(work_dir)
    if cached:
        _log(f"[SourceResolver] Cached source found -> {cached.name}")
        return {
            "video_path": str(cached.resolve()),
            "source_url": existing_meta.get("source_url", ""),
            "origin": "cache",
        }

    source_links = [u for u in (brief.get("source_links") or []) if u]
    drive_links = [u for u in (brief.get("drive_asset_links") or []) if u]

    chosen_url = ""
    chosen_title = ""
    origin = ""

    # Priority 1: Direct YouTube video / channel / playlist from CampaignBrief
    direct_yt = [u for u in source_links if _is_direct_yt_video(u)]
    if direct_yt:
        chosen_url = direct_yt[0]
        origin = "brief_source_link"
    else:
        channel_candidates: list[dict] = []
        for link in source_links:
            if _is_yt_channel_or_playlist(link):
                channel_candidates.extend(_extract_yt_candidates(link, max_items=6))
        if channel_candidates:
            picked = _pick_best_candidate_via_llm(brief, channel_candidates[:8])
            chosen_url = picked["url"]
            chosen_title = picked["title"]
            origin = "brief_channel_or_playlist"

    # Priority 2: Google Drive asset links (agar YT source_links se kuch na mila ho)
    if not chosen_url and drive_links:
        drive_hit = _try_download_drive_assets(drive_links, work_dir)
        if drive_hit:
            video_path, drive_url = drive_hit
            existing_meta.update({"source_url": drive_url, "video_path": str(video_path.resolve()), "origin": "google_drive"})
            meta_file.write_text(json.dumps(existing_meta, indent=2, ensure_ascii=False), encoding="utf-8")
            return {"video_path": str(video_path.resolve()), "source_url": drive_url, "origin": "google_drive"}

    # Priority 3: YouTube search fallback + LLM picker (with DRM/error retry across candidates)
    if not chosen_url:
        raw_name = (brief.get("campaign_name") or brief.get("creator_name") or "").strip()
        clean_name = re.sub(r"\b(clipping|clips|campaign|launch|release)\b", "", raw_name, flags=re.I)
        clean_name = " ".join(clean_name.split()) or raw_name
        query = f"ytsearch6:{clean_name}"
        _log(f"[SourceResolver] Searching YouTube -> {query}")
        remaining = _extract_yt_candidates(query, max_items=6)
        if not remaining:
            raise RuntimeError(f"Source video nahi mili for '{clean_name}'.")

        last_err: Exception | None = None
        for attempt_idx in range(min(3, len(remaining))):
            picked = _pick_best_candidate_via_llm(brief, remaining)
            try:
                video_path = _download_with_ytdlp(picked["url"], work_dir)
                existing_meta.update(
                    {
                        "source_url": picked["url"],
                        "source_title": picked["title"],
                        "video_path": str(video_path.resolve()),
                        "origin": "youtube_search",
                    }
                )
                meta_file.write_text(json.dumps(existing_meta, indent=2, ensure_ascii=False), encoding="utf-8")
                return {
                    "video_path": str(video_path.resolve()),
                    "source_url": picked["url"],
                    "title": picked["title"],
                    "origin": "youtube_search",
                }
            except Exception as e:
                last_err = e
                _log(f"[SourceResolver] Candidate {attempt_idx + 1} failed ({str(e)[:100]}), trying next candidate...")
                remaining = [c for c in remaining if c["url"] != picked["url"]]
                if not remaining:
                    break

        raise RuntimeError(f"Saare YouTube candidates fail ho gaye (DRM/download error): {last_err}")

    video_path = _download_with_ytdlp(chosen_url, work_dir)
    existing_meta.update(
        {
            "source_url": chosen_url,
            "source_title": chosen_title,
            "video_path": str(video_path.resolve()),
            "origin": origin,
        }
    )
    meta_file.write_text(json.dumps(existing_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "video_path": str(video_path.resolve()),
        "source_url": chosen_url,
        "title": chosen_title,
        "origin": origin,
    }
