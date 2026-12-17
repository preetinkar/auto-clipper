"""Agent 1.5 - Source Resolver (source_links + drive_asset_links + LLM Router fallback)."""

from __future__ import annotations

import json
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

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


def _list_videos_in_dir(folder: Path, max_files: int = 20) -> list[Path]:
    videos = [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in VIDEO_EXTS
        and not p.name.startswith(".")
        and p.stat().st_size > 500_000
    ]
    videos.sort(key=lambda p: p.stat().st_size, reverse=True)
    return videos[:max_files]


def _pick_best_video_in_dir(folder: Path) -> Path | None:
    vids = _list_videos_in_dir(folder, max_files=1)
    return vids[0] if vids else None


def _find_cached_videos(work_dir: Path) -> list[Path]:
    for sub in ("extracted_assets", "drive_assets"):
        sub_dir = work_dir / sub
        if sub_dir.exists():
            vids = _list_videos_in_dir(sub_dir)
            if vids:
                return vids
    for ext in VIDEO_EXTS:
        matches = sorted(work_dir.glob(f"source*{ext}"))
        if matches and matches[0].stat().st_size > 1_000_000:
            return [matches[0]]
    return []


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

    cached = _find_cached_videos(work_dir)
    if cached:
        return cached[0]
    raise RuntimeError(f"Source video download failed after retries: {last_err}")


MAX_DIRECT_DOWNLOAD_BYTES = 1_500_000_000  # 1.5 GB safety cap


def _to_dropbox_direct_url(url: str) -> str:
    """Dropbox share link ko rlkey preserve rakhte hue direct download (?dl=1) mein convert karta hai."""
    parts = urlsplit(url.strip())
    q = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in ("dl", "raw")]
    q.append(("dl", "1"))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q), ""))


def _stream_download_url(url: str, work_dir: Path, label: str = "direct") -> Path:
    """HTTP streaming se video file ya folder ZIP download karta hai (Dropbox, direct .mp4, etc.)."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    _log(f"[SourceResolver] Streaming ({label}) -> {url}")

    with urllib.request.urlopen(req, timeout=45) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        cdisp = resp.headers.get("Content-Disposition") or ""
        clen = int(resp.headers.get("Content-Length") or "0")

        if "text/html" in ctype:
            raise RuntimeError(f"Link ne video/zip ke bajay HTML page return kiya ({ctype}).")
        if clen > MAX_DIRECT_DOWNLOAD_BYTES:
            raise RuntimeError(f"Archive/file bahut badi hai ({clen / 1e6:.0f} MB > 1500 MB cap).")

        # Filename infer karo
        m_fn = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', cdisp, flags=re.I)
        fname = Path(m_fn.group(1)).name if m_fn else Path(urlsplit(url).path).name
        is_zip = "zip" in ctype or fname.lower().endswith(".zip")

        if is_zip:
            target_path = work_dir / "assets_bundle.zip"
        else:
            ext = Path(fname).suffix.lower() if Path(fname).suffix.lower() in VIDEO_EXTS else ".mp4"
            target_path = work_dir / f"source{ext}"

        downloaded = 0
        part = target_path.with_name(target_path.name + ".part")
        with open(part, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > MAX_DIRECT_DOWNLOAD_BYTES:
                    raise RuntimeError("Download size 1.5 GB safety cap cross kar gaya.")
                f.write(chunk)
        # A cut-off download must never be mistaken for a cached source.
        if clen and downloaded != clen:
            raise RuntimeError(f"Incomplete download ({downloaded}/{clen} bytes).")
        part.replace(target_path)

    _log(f"[SourceResolver] Downloaded {downloaded / 1e6:.1f} MB -> {target_path.name}")

    if target_path.suffix.lower() == ".zip":
        extract_dir = work_dir / "extracted_assets"
        staging = work_dir / "extracting"
        shutil.rmtree(staging, ignore_errors=True)
        with zipfile.ZipFile(target_path, "r") as zf:
            zf.extractall(staging)
        shutil.rmtree(extract_dir, ignore_errors=True)
        staging.rename(extract_dir)
        target_path.unlink(missing_ok=True)  # zip delete karke space bachao

        best_vid = _pick_best_video_in_dir(extract_dir)
        if not best_vid:
            raise RuntimeError("Extracted ZIP archive mein koi valid video file (.mp4/.mov/.mkv) nahi mili.")
        _log(f"[SourceResolver] Selected video from ZIP -> {best_vid.name} ({best_vid.stat().st_size / 1e6:.1f} MB)")
        return best_vid

    return target_path


def _try_download_provided_assets(asset_links: list[str], work_dir: Path) -> tuple[Path, str] | None:
    """Universal provided-footage downloader: Dropbox, Google Drive, Direct MP4/ZIP, aur generic yt-dlp hosts."""
    for link in asset_links:
        low = link.lower()
        try:
            # 1. Dropbox (single file ya folder — rlkey intact rakhte hue dl=1)
            if "dropbox.com" in low:
                direct_url = _to_dropbox_direct_url(link)
                path = _stream_download_url(direct_url, work_dir, label="dropbox")
                return path, link

            # 2. Google Drive folder (gdown) ya file (yt-dlp)
            if "drive.google.com" in low:
                if "/folders/" in low:
                    import gdown  # type: ignore

                    drive_dir = work_dir / "drive_assets"
                    drive_dir.mkdir(parents=True, exist_ok=True)
                    _log(f"[SourceResolver] Fetching Drive folder via gdown -> {link}")
                    gdown.download_folder(url=link, output=str(drive_dir), quiet=False, remaining_ok=True)
                    best = _pick_best_video_in_dir(drive_dir)
                    if best:
                        return best, link
                else:
                    return _download_with_ytdlp(link, work_dir), link

            # 3. Direct video / zip URL (S3, Cloudflare R2, Frame.io direct, CDN, etc.)
            if re.search(r"\.(mp4|mov|mkv|webm|zip)(\?|$)", low):
                path = _stream_download_url(link, work_dir, label="direct_media")
                return path, link

            # 4. Generic fallback: yt-dlp (Vimeo, Frame.io, Loom, Streamable, Kick, Twitch, etc.)
            return _download_with_ytdlp(link, work_dir), link

        except Exception as e:
            _log(f"[SourceResolver] Asset link failed ({link[:70]}): {str(e)[:120]} — trying next...")
            continue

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

    allow_search = os.getenv("ALLOW_SEARCH_FOOTAGE") == "1"
    cached_vids = _find_cached_videos(work_dir)
    if cached_vids and existing_meta.get("origin") == "youtube_search" and not allow_search:
        raise RuntimeError("Cached footage came from a YouTube search, not from the campaign. Not using it "
                           "(ALLOW_SEARCH_FOOTAGE=1 to override).")
    if cached_vids:
        _log(f"[SourceResolver] Cached source found -> {len(cached_vids)} video(s): {[v.name for v in cached_vids]}")
        return {
            "video_path": str(cached_vids[0].resolve()),
            "video_paths": [str(v.resolve()) for v in cached_vids],
            "source_url": existing_meta.get("source_url", ""),
            "origin": "cache",
        }

    asset_links = list(
        dict.fromkeys([u for u in ((brief.get("asset_links") or []) + (brief.get("drive_asset_links") or [])) if u])
    )
    source_links = [u for u in (brief.get("source_links") or []) if u]
    only_provided = bool(brief.get("only_provided_footage", False))

    chosen_url = ""
    chosen_title = ""
    origin = ""

    # Priority 1: Provided Cloud / Direct Assets (Dropbox, Drive, Frame.io, Direct MP4/ZIP)
    if asset_links:
        asset_hit = _try_download_provided_assets(asset_links, work_dir)
        if asset_hit:
            video_path, asset_url = asset_hit
            all_vids = _find_cached_videos(work_dir) or [video_path]
            existing_meta.update(
                {
                    "source_url": asset_url,
                    "video_path": str(all_vids[0].resolve()),
                    "video_paths": [str(v.resolve()) for v in all_vids],
                    "origin": "provided_asset",
                }
            )
            meta_file.write_text(json.dumps(existing_meta, indent=2, ensure_ascii=False), encoding="utf-8")
            return {
                "video_path": str(all_vids[0].resolve()),
                "video_paths": [str(v.resolve()) for v in all_vids],
                "source_url": asset_url,
                "origin": "provided_asset",
            }

    # Priority 2: Direct YouTube / Vimeo / Twitch / Kick links from brief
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

    # Priority 3: YouTube search fallback — BLOCKED agar campaign sirf provided footage allow karta hai
    if not chosen_url and only_provided:
        raise RuntimeError(
            "Campaign strictly requires provided footage (`only_provided_footage=True`), "
            "aur koi provided asset link download nahi ho paya — YouTube search fallback blocked."
        )

    if not chosen_url and not allow_search:
        raise RuntimeError("The campaign gives no downloadable footage; not guessing with a YouTube search "
                           "(ALLOW_SEARCH_FOOTAGE=1 to override).")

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
                    "video_paths": [str(video_path.resolve())],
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
        "video_paths": [str(video_path.resolve())],
        "source_url": chosen_url,
        "title": chosen_title,
        "origin": origin,
    }
