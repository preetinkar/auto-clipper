"""Agent 2.5 - Deep Transcript Growth Strategist (Gemini + Automatic Groq Fallback).

Features:
- 30s HTTP timeout & fast-fail on 429 quota limits (never hangs silently).
- Zero-quota YouTube @handle extraction via yt-dlp from source_url.
- Deep per-clip spoken transcript analysis -> separate YouTube Shorts & Instagram Reels copy.
- Automatic fallback to Groq (llama-3.3-70b-versatile) when Gemini hits 429 RESOURCE_EXHAUSTED.
- Auto-detects non-empty clip arrays (fixes clips: [] schema mismatch) + disk recovery.

Standalone run:
    python -m agents.growth_strategist --pack "output/<id>/submission_pack.json"
Optional flags:
    python -m agents.growth_strategist --pack "output/<id>/submission_pack.json" --ig-handle "@guillaumedulude"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import yt_dlp
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GROQ_FALLBACK_MODEL = "llama-3.3-70b-versatile"

NON_CHAT_HINTS = (
    "whisper", "tts", "playai", "orpheus", "guard", "safeguard",
    "embed", "rerank", "moderation", "audio", "speech", "compound",
)
PREFERRED_MODEL_HINTS = (
    "llama-4-maverick", "llama-4-scout", "gpt-oss-120b",
    "qwen", "kimi", "llama-3.3", "llama", "deepseek", "gpt-oss-20b",
)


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


class PlatformCopyPlan(BaseModel):
    clips: list[PlatformClipCopy]


def _log(msg: str) -> None:
    print(msg, flush=True)


def _make_gemini_client() -> genai.Client:
    """90-second HTTP timeout taaki 3 transcripts ke analysis par 504 na aaye."""
    try:
        return genai.Client(http_options=types.HttpOptions(timeout=90_000))
    except Exception:
        return genai.Client()


def _is_quota_error(err: Exception) -> bool:
    msg = str(err)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower()


def _generate_gemini(
    client: genai.Client,
    model_name: str,
    contents: str,
    config: types.GenerateContentConfig,
):
    """503/504 spikes par retry karta hai, 429 quota limit par turant fail-fast karta hai."""
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as e:
            last_err = e
            if _is_quota_error(e):
                raise
            msg = str(e)
            if any(code in msg for code in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED")):
                wait_sec = 2 ** attempt
                _log(f"[GrowthStrategist] Gemini transient error ({attempt}/3), retrying in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            raise
    raise last_err or RuntimeError("Gemini call failed.")


def _get_live_groq_models(groq_client: Groq) -> list[str]:
    """Account par currently active Groq chat models fetch karke best-first rank karta hai."""
    env_model = (os.getenv("GROQ_MODEL") or "").strip()
    candidates: list[str] = [env_model] if env_model else []

    try:
        live = groq_client.models.list().data or []
        chat_ids = [
            m.id for m in live
            if getattr(m, "id", None)
            and getattr(m, "active", True)
            and not any(bad in m.id.lower() for bad in NON_CHAT_HINTS)
        ]

        def _rank(mid: str) -> tuple[int, str]:
            low = mid.lower()
            for idx, hint in enumerate(PREFERRED_MODEL_HINTS):
                if hint in low:
                    return (idx, mid)
            return (len(PREFERRED_MODEL_HINTS), mid)

        for mid in sorted(chat_ids, key=_rank):
            if mid not in candidates:
                candidates.append(mid)
    except Exception as e:
        _log(f"[GrowthStrategist] Could not list Groq models ({e}).")

    if not candidates:
        raise RuntimeError("Groq account par koi active chat model nahi mila.")
    return candidates[:4]


def _extract_json_block(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    return txt[start : end + 1] if start != -1 and end != -1 else txt


def _generate_copy_via_groq(prompt: str) -> tuple[PlatformCopyPlan, str]:
    """Account ke live active Groq chat models mein se working model auto-pick karke JSON banwata hai."""
    groq_client = Groq()
    models_to_try = _get_live_groq_models(groq_client)

    schema_instruction = """
Return ONLY a valid JSON object matching this exact schema (no markdown fences, no extra text):
{
  "clips": [
    {
      "clip_index": 0,
      "content_analysis": "2 sentences analyzing hook and emotional trigger",
      "target_keywords": ["keyword 1", "keyword 2", "keyword 3", "keyword 4"],
      "youtube_title": "Punchy SEO title under 58 chars",
      "youtube_description": "Line 1 takeaway\\nLine 2 comment question\\nCredit: @handle\\n#shorts #tag1 #tag2 #tag3",
      "youtube_hashtags": ["#shorts", "#tag1", "#tag2", "#tag3"],
      "instagram_caption": "Line 1 scroll-stopping hook\\nLine 2 save/comment CTA\\nCredit: @handle\\n#reels #tag1 #tag2 #tag3 #tag4 #tag5",
      "instagram_hashtags": ["#reels", "#tag1", "#tag2", "#tag3", "#tag4", "#tag5"],
      "pinned_comment": "Short engaging comment to pin",
      "applied_tricks": ["trick 1", "trick 2"]
    }
  ]
}
"""
    last_err: Exception | None = None
    for model_id in models_to_try:
        _log(f"[GrowthStrategist] Switching to Groq fallback ({model_id})...")
        try:
            completion = groq_client.chat.completions.create(
                model=model_id,
                temperature=0.45,
                response_format={"type": "json_object"},
                timeout=60.0,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an elite short-form viral retention strategist and SEO copywriter. Always output valid JSON matching the requested schema.",
                    },
                    {"role": "user", "content": f"{prompt}\n\n{schema_instruction}"},
                ],
            )
            raw = _extract_json_block(completion.choices[0].message.content or "")
            if not raw:
                raise RuntimeError("Empty JSON response.")
            return PlatformCopyPlan.model_validate_json(raw), model_id
        except Exception as e:
            last_err = e
            _log(f"[GrowthStrategist] Groq model '{model_id}' failed ({str(e)[:120]}), trying next...")

    raise last_err or RuntimeError("Saare live Groq fallback models fail ho gaye.")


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


def _extract_yt_handle_from_source(work_dir: Path | None) -> tuple[str, str]:
    """Zero-quota: analysis_meta.json ke YouTube source_url se yt-dlp ke through official @handle aur IG link nikalta hai."""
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

        _log(f"[GrowthStrategist] Fetching official channel handle via yt-dlp (zero AI quota)...")
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as ydl:
            info = ydl.extract_info(source_url, download=False) or {}

        yt_handle = _normalize_handle(
            info.get("uploader_id") or info.get("uploader_url") or info.get("channel_url") or ""
        )
        # Video description mein aksar creator ka official Instagram link hota hai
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
    client: genai.Client,
    model_name: str,
    creator_name: str,
    campaign_name: str,
    work_dir: Path | None = None,
    existing_yt_handle: str = "",
    existing_ig_handle: str = "",
    use_search: bool = True,
) -> CreatorHandles:
    """Stage 1: yt-dlp (zero quota) + optional Gemini Search se official IG & YT @handles verify karta hai."""
    display = _infer_creator_name(creator_name, campaign_name)
    yt_known = _normalize_handle(existing_yt_handle)
    ig_known = _normalize_handle(existing_ig_handle)

    # 1. Zero-quota check: YouTube source video metadata & description
    if not yt_known or not ig_known:
        yt_from_vid, ig_from_vid = _extract_yt_handle_from_source(work_dir)
        yt_known = yt_known or yt_from_vid
        ig_known = ig_known or ig_from_vid

    # 2. Agar koi handle abhi bhi missing hai toh Gemini Search try karo (429 pe turant skip)
    if use_search and (not yt_known or not ig_known):
        _log(f"[GrowthStrategist] Stage 1: Checking missing handle(s) via Gemini Search for '{display}'...")
        try:
            search_res = _generate_gemini(
                client,
                model_name,
                contents=(
                    f'Find the official Instagram username (instagram.com/<user>) and YouTube handle '
                    f'(youtube.com/@<handle>) for "{display}" ({campaign_name}). '
                    f"Reply with exact URLs/handles only."
                ),
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.0,
                ),
            )
            txt = search_res.text or ""
            if not ig_known:
                m_ig = re.search(r"instagram\.com/([A-Za-z0-9._]+)", txt, re.I)
                if m_ig and m_ig.group(1).lower() not in {"p", "reel", "reels", "explore"}:
                    ig_known = f"@{m_ig.group(1)}"
            if not yt_known:
                m_yt = re.search(r"youtube\.com/@([A-Za-z0-9._-]+)", txt, re.I)
                if m_yt:
                    yt_known = f"@{m_yt.group(1)}"
        except Exception as e:
            _log(f"[GrowthStrategist] Gemini Search skipped (quota/network): {str(e)[:120]}")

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
    return " ".join(l for l in lines if l)[:1800]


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


def _print_preview(clips: list[dict], engine_used: str) -> None:
    _log(f"\n================ [GrowthStrategist] GENERATED COPY ({engine_used}) ================")
    for i, c in enumerate(clips, start=1):
        _log(f"\n--- Clip {i}: {Path(c.get('file', f'clip_{i}')).name} ---")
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
    model_name: str = DEFAULT_GEMINI_MODEL,
    use_search: bool = True,
) -> tuple[list[dict], CreatorHandles]:
    """Deep per-clip transcript analysis -> tailored YT Shorts & IG Reels copy (Gemini + Groq fallback)."""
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

    client = _make_gemini_client()

    # Stage 1: Official Creator Handles (yt-dlp first -> Gemini Search if needed)
    handles = _resolve_creator_handles(
        client=client,
        model_name=model_name,
        creator_name=creator_name,
        campaign_name=campaign_name,
        work_dir=work_dir,
        existing_yt_handle=merged_brief.get("youtube_handle", ""),
        existing_ig_handle=merged_brief.get("instagram_handle", ""),
        use_search=use_search,
    )

    # Stage 2: Load exact spoken transcript for every clip
    enriched_clips = []
    transcripts_found = 0
    for idx, clip in enumerate(clips):
        plan_match = plan_clips[idx] if idx < len(plan_clips) else {}
        start = clip.get("start", plan_match.get("start"))
        end = clip.get("end", plan_match.get("end"))
        transcript = _slice_transcript(segments, start, end)
        if transcript:
            transcripts_found += 1

        enriched_clips.append(
            {
                "clip_index": idx,
                "current_title": clip.get("title", ""),
                "hook": clip.get("hook") or plan_match.get("hook", ""),
                "reason": clip.get("reason") or plan_match.get("reason", ""),
                "spoken_transcript": transcript or "(No transcript available; use title/hook/reason)",
            }
        )

    prompt = f"""
You are a senior short-form retention strategist, SEO copywriter, and viral growth editor for YouTube Shorts and Instagram Reels.
Read EACH clip's actual spoken transcript below and write custom, high-retention metadata specifically tailored to what is said in that clip. NEVER write generic filler captions.

Campaign: {campaign_name}
Creator Name: {handles.display_name}
Verified Instagram Handle: {handles.instagram_handle or 'None (credit creator by name)'}
Verified YouTube Handle: {handles.youtube_handle or 'None (credit creator by name)'}
Campaign Rules: {content_rules or 'None'}
MANDATORY Campaign Hashtags (MUST appear verbatim in BOTH YT & IG): {required_tags or 'None'}
Forbidden Rules: {forbidden_rules or 'None'}

Clips With Spoken Transcripts:
{json.dumps(enriched_clips, indent=2, ensure_ascii=False)}

Requirements for EACH clip (`clip_index` 0 to {len(clips) - 1}):
1. `content_analysis`: 2 crisp sentences explaining the exact hook, emotional trigger, and why viewers will rewatch or comment on THIS clip.
2. `target_keywords`: 4-6 real search phrases viewers type on YouTube/Instagram for this exact clip's topic.
3. `youtube_title`: Max 58 chars. Front-load searchable topic keyword + curiosity gap. Natural English, zero ALL-CAPS spam.
4. `youtube_description`:
   - Line 1: Keyword-rich 1-2 sentence takeaway directly referencing the clip's insight.
   - Line 2: Specific comment-bait question tied directly to the clip's topic.
   - Line 3: Creator credit (`Credit: {handles.youtube_handle}` if handle exists, else `Credit: {handles.display_name}`).
   - Line 4: ALL mandatory campaign hashtags + 4-5 targeted YouTube hashtags (MUST include `#shorts`, creator tag, and specific niche topic tags).
5. `youtube_hashtags`: Exact list of 4-6 hashtags used in `youtube_description` (each starting with `#`).
6. `instagram_caption`:
   - Line 1 (above the fold): Scroll-stopping hook/bold claim straight from the clip's transcript.
   - Line 2: Actionable takeaway + save/share or debate trigger question.
   - Line 3: Creator mention (`Credit: {handles.instagram_handle}` if handle exists, else `Credit: {handles.display_name}`).
   - Line 4: ALL mandatory campaign hashtags + 6-8 targeted niche/topic/creator hashtags (MUST include `#reels` + topic-specific tags; NO spammy #fyp/#foryou).
7. `instagram_hashtags`: Exact list of 6-8 hashtags used in `instagram_caption` (each starting with `#`).
8. `pinned_comment`: 1 sharp, relatable comment to pin right after posting to trigger replies.
9. `applied_tricks`: 2-3 specific growth tricks applied to this clip.
"""

    _log(
        f"[GrowthStrategist] Stage 2-3: Analyzing {len(clips)} clip(s) "
        f"({transcripts_found}/{len(clips)} transcripts loaded)..."
    )

    engine_used = f"Gemini ({model_name})"
    try:
        res = _generate_gemini(
            client,
            model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PlatformCopyPlan,
                temperature=0.5,
            ),
        )
        if not res.text:
            raise RuntimeError("Gemini ne empty response return kiya.")
        plan = PlatformCopyPlan.model_validate_json(res.text)
    except Exception as e:
        _log(f"[GrowthStrategist] Gemini unavailable ({str(e)[:120]}).")
        plan, groq_model = _generate_copy_via_groq(prompt)
        engine_used = f"Groq ({groq_model})"

    if not plan.clips:
        raise RuntimeError("LLM ne 0 optimized clips return kiye — aborting.")

    by_idx = {item.clip_index: item for item in plan.clips}
    updated: list[dict] = []

    for idx, orig in enumerate(clips):
        opt = by_idx.get(idx) or by_idx.get(idx + 1) or (plan.clips[idx] if idx < len(plan.clips) else None)
        if not opt:
            raise RuntimeError(f"Clip {idx} ke liye LLM ne copy return nahi ki.")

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

        updated.append(
            {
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
            }
        )

    _print_preview(updated, engine_used)
    return updated, handles


def optimize_submission_pack(
    pack_path: Path,
    ig_handle: str = "",
    yt_handle: str = "",
    use_search: bool = True,
) -> Path:
    """submission_pack.json ko in-place upgrade karta hai (auto-detects clips key + disk fallback)."""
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
    parser = argparse.ArgumentParser(description="Deep transcript Growth Strategist (Gemini + Groq fallback).")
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