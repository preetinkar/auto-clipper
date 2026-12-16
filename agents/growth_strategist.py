"""Agent 2.5 - Deep Transcript Growth Strategist (Multi-Tier Gemini -> Groq Router).

Standalone run:
    python -m agents.growth_strategist --pack "output/43c7d7af-dc09-44cd-a88a-72dfc9d61a30/submission_pack.json"
Optional manual handle override:
    python -m agents.growth_strategist --pack "output/.../submission_pack.json" --ig-handle "@handle" --no-search
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yt_dlp
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

from agents.llm_router import generate_structured, get_gemini_chain

ROOT = Path(__file__).resolve().parent.parent


class CreatorHandles(BaseModel):
    display_name: str
    instagram_handle: str = ""
    youtube_handle: str = ""
    source_notes: str = ""


class PlatformClipCopy(BaseModel):
    clip_index: int
    content_analysis: str
    target_keywords: list[str]
    youtube_title: str
    youtube_description: str
    youtube_hashtags: list[str]
    instagram_caption: str
    instagram_hashtags: list[str]
    pinned_comment: str
    applied_tricks: list[str]


def _log(msg: str) -> None:
    print(msg, flush=True)


def _infer_creator_name(creator_name: str, campaign_name: str) -> str:
    if (creator_name or "").strip():
        return creator_name.strip()
    raw = (campaign_name or "").strip()
    if not raw:
        return ""
    head = re.split(r"\s*[-–—|:]\s*", raw, maxsplit=1)[0].strip()
    head = re.sub(r"\b(clipping|campaign|clips|podcast|official)\b", "", head, flags=re.I).strip()
    return head or raw


def _normalize_handle(raw: str) -> str:
    val = (raw or "").strip()
    if not val or val.lower() in {"none", "null", "n/a", "unknown"}:
        return ""
    m = re.search(r"@([A-Za-z0-9._-]+)", val)
    if m:
        return f"@{m.group(1).rstrip('.')}"
    m_ig = re.search(r"instagram\.com/([A-Za-z0-9._]+)", val, re.I)
    if m_ig and m_ig.group(1).lower() not in {"p", "reel", "reels", "explore"}:
        return f"@{m_ig.group(1)}"
    m_yt = re.search(r"youtube\.com/@([A-Za-z0-9._-]+)", val, re.I)
    if m_yt:
        return f"@{m_yt.group(1)}"
    if re.fullmatch(r"[A-Za-z0-9._-]{3,35}", val):
        return f"@{val}"
    return ""


def _clean_tags(tags: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in tags:
        s = re.sub(r"[^A-Za-z0-9_#]", "", str(t or "").strip())
        if not s or s == "#":
            continue
        if not s.startswith("#"):
            s = f"#{s}"
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def _extract_handles_from_source(work_dir: Path | None) -> tuple[str, str]:
    """Zero-quota: source YouTube URL se yt-dlp ke through official YT @handle aur IG link nikalta hai."""
    if not work_dir or not work_dir.exists():
        return "", ""
    meta_file = work_dir / "analysis_meta.json"
    if not meta_file.exists():
        return "", ""

    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        source_url = (meta.get("source_url") or "").strip()
        if not source_url or "youtu" not in source_url.lower():
            return "", ""

        _log("[GrowthStrategist] Fetching official handles via yt-dlp (zero AI quota)...")
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as ydl:
            info = ydl.extract_info(source_url, download=False) or {}

        yt_handle = _normalize_handle(
            info.get("uploader_id") or info.get("uploader_url") or info.get("channel_url") or ""
        )
        desc = info.get("description") or ""
        ig_handle = ""
        m_ig = re.search(r"instagram\.com/([A-Za-z0-9._]+)", desc, re.I)
        if m_ig and m_ig.group(1).lower() not in {"p", "reel", "reels", "explore"}:
            ig_handle = f"@{m_ig.group(1)}"

        return yt_handle, ig_handle
    except Exception as e:
        _log(f"[GrowthStrategist] yt-dlp handle lookup skipped: {e}")
        return "", ""


def _resolve_creator_handles(
    creator_name: str,
    campaign_name: str,
    work_dir: Path | None = None,
    existing_yt_handle: str = "",
    existing_ig_handle: str = "",
    use_search: bool = True,
) -> CreatorHandles:
    display = _infer_creator_name(creator_name, campaign_name)
    yt_known = _normalize_handle(existing_yt_handle)
    ig_known = _normalize_handle(existing_ig_handle)

    if not yt_known or not ig_known:
        yt_vid, ig_vid = _extract_handles_from_source(work_dir)
        yt_known = yt_known or yt_vid
        ig_known = ig_known or ig_vid

    if use_search and (not yt_known or not ig_known):
        _log(f"[GrowthStrategist] Checking missing handle(s) via Gemini Search for '{display}'...")
        for search_model in get_gemini_chain(use_lite_before_groq=True):
            client = genai.Client(http_options=types.HttpOptions(timeout=20_000))
            try:
                res = client.models.generate_content(
                    model=search_model,
                    contents=(
                        f'Find official Instagram URL ([instagram.com/](https://instagram.com/)<user>) and YouTube handle '
                        f'([youtube.com/](https://youtube.com/)@<handle>) for "{display}" ({campaign_name}). Reply with exact URLs/handles only.'
                    ),
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        temperature=0.0,
                    ),
                )
                txt = res.text or ""
                if not ig_known:
                    m_ig = re.search(r"instagram\.com/([A-Za-z0-9._]+)", txt, re.I)
                    if m_ig and m_ig.group(1).lower() not in {"p", "reel", "reels", "explore"}:
                        ig_known = f"@{m_ig.group(1)}"
                if not yt_known:
                    m_yt = re.search(r"youtube\.com/@([A-Za-z0-9._-]+)", txt, re.I)
                    if m_yt:
                        yt_known = f"@{m_yt.group(1)}"
                break
            except Exception as e:
                _log(f"[GrowthStrategist] Search on {search_model} skipped: {str(e)[:100]}")
            finally:
                try:
                    client.close()
                except Exception:
                    pass

    handles = CreatorHandles(
        display_name=display,
        instagram_handle=ig_known,
        youtube_handle=yt_known,
        source_notes="yt-dlp + search",
    )
    _log(
        f"[GrowthStrategist] Verified Handles -> Creator: {handles.display_name} | "
        f"IG: {handles.instagram_handle or 'Not found'} | YT: {handles.youtube_handle or 'Not found'}"
    )
    return handles


def _load_work_context(work_dir: Path | None) -> tuple[dict, list[dict], list[dict]]:
    if not work_dir or not work_dir.exists():
        return {}, [], []

    brief: dict = {}
    brief_file = work_dir / "campaign_brief.json"
    if brief_file.exists():
        try:
            brief = json.loads(brief_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    plan_clips: list[dict] = []
    plan_files = sorted(work_dir.glob("*_plan.json"))
    if plan_files:
        try:
            plan_clips = json.loads(plan_files[0].read_text(encoding="utf-8")).get("clips") or []
        except Exception:
            pass

    segments: list[dict] = []
    seg_files = sorted(work_dir.glob("*_segments.json"))
    if seg_files:
        try:
            segments = json.loads(seg_files[0].read_text(encoding="utf-8"))
        except Exception:
            pass

    return brief, plan_clips, segments


def _slice_transcript(segments: list[dict], start: float | None, end: float | None) -> str:
    if not segments or start is None or end is None:
        return ""
    lines = [
        s.get("text", "").strip()
        for s in segments
        if float(s.get("end", 0)) >= float(start) - 1.0 and float(s.get("start", 0)) <= float(end) + 1.0
    ]
    return " ".join(l for l in lines if l)[:1200]


def _find_clip_keys(pack: dict) -> list[str]:
    found: list[str] = []
    for k, val in pack.items():
        if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
            if any(field in val[0] for field in ("file", "video", "path", "title", "start")):
                found.append(k)
    return found


def _recover_clips_from_disk(pack_dir: Path, work_dir: Path | None) -> list[dict]:
    mp4s = sorted(
        pack_dir.glob("*.mp4"),
        key=lambda p: (int(m.group(1)) if (m := re.search(r"(\d+)$", p.stem)) else 999, p.name),
    )
    if not mp4s:
        return []

    _, plan_clips, _ = _load_work_context(work_dir)
    recovered: list[dict] = []
    for idx, mp4 in enumerate(mp4s):
        p = plan_clips[idx] if idx < len(plan_clips) else {}
        recovered.append(
            {
                "file": str(mp4.resolve()),
                "start": p.get("start"),
                "end": p.get("end"),
                "title": p.get("title") or mp4.stem,
                "description": p.get("description") or "",
                "hook": p.get("hook") or "",
                "reason": p.get("reason") or "",
            }
        )
    _log(f"[GrowthStrategist] Recovered {len(recovered)} clip(s) from disk -> {pack_dir}")
    return recovered


def _ensure_mention_and_tags(
    text: str,
    handle: str,
    creator_name: str,
    required_tags: list[str],
    generated_tags: list[str],
    platform_default_tag: str,
) -> str:
    body = text.strip()

    if handle:
        if handle.lower() not in body.lower():
            body = f"{body}\n\nCredit: {handle}".strip()
    elif creator_name and creator_name.lower() not in body.lower():
        body = f"{body}\n\nCredit: {creator_name}".strip()

    all_tags = _clean_tags(required_tags + generated_tags)
    if platform_default_tag and not any(platform_default_tag.lower() == t.lower() for t in all_tags):
        all_tags.append(platform_default_tag)

    missing = [t for t in all_tags if t.lower() not in body.lower()]
    if missing:
        body = f"{body}\n\n{' '.join(missing)}".strip()

    return body


def _print_preview(clips: list[dict], engines_label: str) -> None:
    _log(f"\n================ [GrowthStrategist] GENERATED COPY ({engines_label}) ================")
    for i, c in enumerate(clips, start=1):
        _log(f"\n--- Clip {i}: {Path(c.get('file', f'clip_{i}')).name} ---")
        _log(f"Engine    : {c.get('growth_engine', '')}")
        _log(f"Analysis  : {c.get('content_analysis', '')}")
        _log(f"YT Title  : {c.get('youtube_title', '')}")
        _log(f"YT Desc   :\n{c.get('youtube_description', '')}")
        _log(f"IG Caption:\n{c.get('instagram_caption', '')}")
        _log(f"Pin Cmt   : {c.get('pinned_comment', '')}")
    _log("================================================================================\n")


def optimize_clips_metadata(
    clips: list[dict],
    campaign_brief: dict,
    work_dir: Path | None = None,
    target_platforms: list[str] | None = None,
    use_search: bool = True,
) -> tuple[list[dict], CreatorHandles]:
    """Per-clip deep transcript analysis via Best Gemini -> Lite -> Groq router."""
    load_dotenv(ROOT / ".env")
    if not clips:
        raise RuntimeError("Optimize karne ke liye koi clip nahi mili.")

    disk_brief, plan_clips, segments = _load_work_context(work_dir)
    merged_brief = {**disk_brief, **{k: v for k, v in campaign_brief.items() if v}}

    campaign_name = merged_brief.get("campaign_name") or "Short-Form Clips"
    creator_name = _infer_creator_name(merged_brief.get("creator_name", ""), campaign_name)
    required_tags = _clean_tags(merged_brief.get("required_hashtags") or [])
    forbidden_rules = merged_brief.get("forbidden_rules") or []
    content_rules = merged_brief.get("content_rules") or []

    from concurrent.futures import ThreadPoolExecutor

    # no socials tag => skip search
    rules_text_all = " ".join(content_rules + forbidden_rules).lower()
    if "no social" in rules_text_all:
        use_search = False

    handles = _resolve_creator_handles(
        creator_name=creator_name,
        campaign_name=campaign_name,
        work_dir=work_dir,
        existing_yt_handle=merged_brief.get("youtube_handle", ""),
        existing_ig_handle=merged_brief.get("instagram_handle", ""),
        use_search=use_search,
    )

    updated: list[dict] = [None] * len(clips)  # type: ignore[list-item]
    engines_used: list[str] = []

    def _one(idx: int):
        orig = clips[idx]
        plan_match = plan_clips[idx] if idx < len(plan_clips) else {}
        start = orig.get("start", plan_match.get("start"))
        end = orig.get("end", plan_match.get("end"))
        transcript = _slice_transcript(segments, start, end)

        clip_payload = {
            "clip_index": idx,
            "current_title": orig.get("title", ""),
            "hook": orig.get("hook") or plan_match.get("hook", ""),
            "reason": orig.get("reason") or plan_match.get("reason", ""),
            "spoken_transcript": transcript or "(No transcript available; use title/hook/reason)",
        }

        single_prompt = f"""
You are a senior short-form retention strategist, SEO copywriter, and viral growth editor for YouTube Shorts and Instagram Reels.
Read THIS clip's spoken transcript and engineer custom, high-retention metadata specifically for what is said. NEVER use generic filler.

Campaign: {campaign_name}
Creator: {handles.display_name}
Verified IG Handle: {handles.instagram_handle or 'None (credit by name)'}
Verified YT Handle: {handles.youtube_handle or 'None (credit by name)'}
Campaign Rules: {content_rules or 'None'}
MANDATORY Hashtags (MUST appear verbatim in BOTH YT & IG): {required_tags or 'None'}
Forbidden Rules: {forbidden_rules or 'None'}

Clip Data:
{json.dumps(clip_payload, indent=2, ensure_ascii=False)}

Requirements (set `clip_index` to {idx}):
1. `content_analysis`: 2 crisp sentences on the exact hook, emotional trigger, and why viewers rewatch or comment.
2. `target_keywords`: 4-5 real search phrases viewers type for this clip's topic.
3. `youtube_title`: Max 58 chars. Front-load searchable keyword + strong curiosity gap. Zero ALL-CAPS spam.
4. `youtube_description`:
   - Line 1: Keyword-rich 1-2 sentence takeaway directly referencing the clip's insight.
   - Line 2: Specific comment-bait question tied to the clip.
   - Line 3: `Credit: {handles.youtube_handle or handles.display_name}`
   - Line 4: ALL mandatory hashtags + 4-5 targeted YouTube hashtags (MUST include `#shorts`, creator tag, and topic tags).
5. `youtube_hashtags`: Exact list of 4-6 `#` hashtags used in `youtube_description`.
6. `instagram_caption`:
   - Line 1 (above the fold): Scroll-stopping hook straight from the transcript.
   - Line 2: Actionable takeaway + save/share or debate trigger question.
   - Line 3: `Credit: {handles.instagram_handle or handles.display_name}`
   - Line 4: ALL mandatory hashtags + 6-8 targeted niche/topic/creator hashtags (MUST include `#reels`; NO spam like #fyp/#foryou).
7. `instagram_hashtags`: Exact list of 6-8 `#` hashtags used in `instagram_caption`.
8. `pinned_comment`: 1 sharp, relatable comment to pin right after posting.
9. `applied_tricks`: 2-3 concrete growth tricks used for this clip.
"""

        _log(f"[GrowthStrategist] Analyzing clip {idx + 1}/{len(clips)} (transcript={'yes' if transcript else 'no'})...")
        opt, engine_used = generate_structured(
            single_prompt,
            PlatformClipCopy,
            temperature=0.5,
            use_lite_before_groq=True,
            timeout_ms=60_000,
            system_prompt="You are an elite short-form viral retention strategist and SEO copywriter. Output valid JSON only.",
        )

        yt_tags = _clean_tags(required_tags + opt.youtube_hashtags)
        ig_tags = _clean_tags(required_tags + opt.instagram_hashtags)

        yt_desc = _ensure_mention_and_tags(
            text=opt.youtube_description,
            handle=handles.youtube_handle,
            creator_name=handles.display_name,
            required_tags=required_tags,
            generated_tags=yt_tags,
            platform_default_tag="#shorts",
        )
        ig_caption = _ensure_mention_and_tags(
            text=opt.instagram_caption,
            handle=handles.instagram_handle,
            creator_name=handles.display_name,
            required_tags=required_tags,
            generated_tags=ig_tags,
            platform_default_tag="#reels",
        )

        return idx, {
            **orig,
            "title": opt.youtube_title.strip()[:95],
            "description": yt_desc,
            "youtube_title": opt.youtube_title.strip()[:95],
            "youtube_description": yt_desc,
            "youtube_mention": handles.youtube_handle,
            "youtube_hashtags": yt_tags,
            "instagram_caption": ig_caption,
            "instagram_mention": handles.instagram_handle,
            "instagram_hashtags": ig_tags,
            "creator_name": handles.display_name,
            "target_keywords": opt.target_keywords,
            "content_analysis": opt.content_analysis.strip(),
            "pinned_comment": opt.pinned_comment.strip(),
            "applied_tricks": opt.applied_tricks,
            "growth_optimized": True,
            "growth_engine": engine_used,
        }, engine_used

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_one, i) for i in range(len(clips))]
        for f in futures:
            idx, clip_out, engine_used = f.result()
            updated[idx] = clip_out
            engines_used.append(engine_used)

    updated = [c for c in updated if c is not None]
    _print_preview(updated, ", ".join(dict.fromkeys(engines_used)))
    return updated, handles


def generate_copy_parallel(
    brief: dict,
    clips: list[dict],
    work_dir: str | Path | None = None,
    use_search: bool = True,
    target_platforms: list[str] | None = None,
) -> list[dict]:
    """Parallel copy generation wrapper used by main 4-wave pipeline."""
    wd = Path(work_dir) if work_dir else None
    updated, _ = optimize_clips_metadata(
        clips,
        campaign_brief=brief,
        work_dir=wd,
        target_platforms=target_platforms,
        use_search=use_search,
    )
    return updated


def optimize_plan_file(
    plan_path: Path,
    campaign_brief: dict,
    target_platforms: list[str] | None = None,
) -> Path:
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    clips, _ = optimize_clips_metadata(
        data.get("clips") or [],
        campaign_brief=campaign_brief,
        work_dir=plan_path.parent,
        target_platforms=target_platforms,
    )
    data["clips"] = clips
    plan_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan_path


def optimize_submission_pack(
    pack_path: Path,
    ig_handle: str = "",
    yt_handle: str = "",
    use_search: bool = True,
) -> Path:
    load_dotenv(ROOT / ".env")
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    inferred_work_dir = ROOT / "work" / pack_path.parent.name

    clip_keys = _find_clip_keys(pack)
    raw_clips = pack[clip_keys[0]] if clip_keys else []
    if not raw_clips:
        raw_clips = _recover_clips_from_disk(
            pack_path.parent,
            inferred_work_dir if inferred_work_dir.exists() else None,
        )
    if not raw_clips:
        raise RuntimeError(f"Koi bhi clip nahi mili (keys: {list(pack.keys())}).")

    brief_stub = {
        "campaign_name": pack.get("campaign_name", ""),
        "creator_name": pack.get("creator_name", ""),
        "youtube_handle": yt_handle or pack.get("youtube_handle", ""),
        "instagram_handle": ig_handle or pack.get("instagram_handle", ""),
        "accepted_platforms": pack.get("accepted_platforms", []),
        "required_hashtags": pack.get("required_hashtags", []),
        "forbidden_rules": pack.get("forbidden_rules", []),
    }
    clips, handles = optimize_clips_metadata(
        raw_clips,
        campaign_brief=brief_stub,
        work_dir=inferred_work_dir if inferred_work_dir.exists() else None,
        target_platforms=pack.get("accepted_platforms"),
        use_search=use_search,
    )

    for k in set(clip_keys + ["clips"]):
        pack[k] = clips

    pack["growth_optimized"] = True
    pack["optimized_by_growth_strategist"] = True
    pack["creator_name"] = handles.display_name
    pack["youtube_handle"] = handles.youtube_handle
    pack["instagram_handle"] = handles.instagram_handle

    pack_path.write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"[GrowthStrategist] Saved upgraded pack -> {pack_path}")
    return pack_path


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Deep transcript Growth Strategist (Multi-tier Gemini -> Groq).")
    parser.add_argument("--pack", type=Path, required=True, help="Path to submission_pack.json")
    parser.add_argument("--ig-handle", default="", help="Optional manual Instagram @handle override")
    parser.add_argument("--yt-handle", default="", help="Optional manual YouTube @handle override")
    parser.add_argument("--no-search", action="store_true", help="Skip Gemini Google Search grounding")
    args = parser.parse_args()

    if not args.pack.exists():
        raise SystemExit(f"File nahi mili: {args.pack}")

    optimize_submission_pack(
        args.pack,
        ig_handle=args.ig_handle,
        yt_handle=args.yt_handle,
        use_search=not args.no_search,
    )


if __name__ == "__main__":
    main()
