"""Agent 2.5 - Growth Strategist & Viral Copywriter (Search-Grounded).

1. Gemini + Google Search se target niche & platform (YouTube Shorts / Instagram Reels) ke
   latest algorithm tips, hook patterns, aur high-performing hashtags research karta hai
   (7 din ke liye work/growth_cache/ mein cached).
2. Har clip ka title, caption/description, aur hashtags upgrade karta hai — campaign ke
   mandatory hashtags aur forbidden rules ko strictly follow karte hue.

Standalone test on an existing submission pack:
    python -m agents.growth_strategist --pack "output/43c7d7af-dc09-44cd-a88a-72dfc9d61a30/submission_pack.json"
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "work" / "growth_cache"
CACHE_TTL_SEC = 7 * 24 * 3600  # 7 days


class OptimizedClipCopy(BaseModel):
    clip_index: int
    title: str
    creator_mention: str
    description: str
    hashtags: list[str]
    pinned_comment: str
    applied_tricks: list[str]


class OptimizedCopyPlan(BaseModel):
    clips: list[OptimizedClipCopy]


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
                wait_sec = 2 ** attempt
                print(f"[GrowthStrategist] Gemini busy ({attempt}/4), retrying in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            raise
    raise last_err or RuntimeError("Gemini API call failed after retries.")


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "general"


def research_growth_playbook(
    niche_topic: str,
    platforms: list[str],
    model_name: str = "gemini-3.8-flash",
    force_refresh: bool = False,
) -> str:
    """Google Search grounding se latest Shorts/Reels viral tricks aur niche hashtags nikalta hai."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    plat_key = "_".join(sorted(p.lower() for p in platforms)) or "shorts_reels"
    cache_file = CACHE_DIR / f"{_slugify(niche_topic)}__{_slugify(plat_key)}.json"

    if not force_refresh and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if time.time() - float(cached.get("updated_at", 0)) < CACHE_TTL_SEC and cached.get("playbook"):
                print(f"[GrowthStrategist] Using cached growth playbook: {cache_file.name}")
                return cached["playbook"]
        except Exception:
            pass

    client = genai.Client()
    platforms_str = ", ".join(platforms) if platforms else "YouTube Shorts, Instagram Reels"
    print(f"[GrowthStrategist] Searching latest viral tips & hashtags for '{niche_topic}' ({platforms_str})...")

    research_prompt = f"""
Search for current, practical, high-impact growth tactics for {platforms_str} specifically tailored to the niche/topic: "{niche_topic}".

Return a concise, actionable playbook covering ONLY what directly improves views, watch-time, and search discovery:
1. Title / First-line Hook formulas that maximize CTR and stop scrolling without clickbait bans.
2. Caption structure (length, SEO keywords, curiosity loop, comment/save triggers).
3. Optimal hashtag strategy right now (exact count + 8-12 relevant niche and discovery hashtags for "{niche_topic}").
4. Engagement triggers (pinned comment patterns that spark replies).
5. Official Instagram @handle and YouTube @handle of the creator/brand "{niche_topic}" (if publicly verified; otherwise state "None").

Keep it concrete, under 350 words, no generic fluff.
"""
    try:
        res = _generate_with_retry(
            client,
            model_name,
            contents=research_prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.3,
            ),
        )
        playbook = (res.text or "").strip()
    except Exception as e:
        print(f"[GrowthStrategist] Search grounding unavailable ({e}), using built-in best-practice fallback.")
        playbook = (
            "1. Front-load searchable niche keywords + curiosity gap in titles (<55 chars).\n"
            "2. Keep first caption line punchy (visible before 'more' fold) and add 1 natural question CTA for comments.\n"
            "3. Use 4-6 tightly relevant hashtags (mix of niche-specific + broad discovery like #shorts / #reels); avoid hashtag stuffing.\n"
            "4. Use a relatable or mildly polarizing pinned comment to double comment velocity in the first hour."
        )

    cache_file.write_text(
        json.dumps(
            {
                "niche_topic": niche_topic,
                "platforms": platforms,
                "updated_at": time.time(),
                "playbook": playbook,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return playbook


def optimize_clips_metadata(
    clips: list[dict],
    campaign_brief: dict,
    target_platforms: list[str] | None = None,
    model_name: str = "gemini-3.8-flash",
    force_refresh: bool = False,
) -> list[dict]:
    """Clips ke title aur description ko viral SEO + hashtags ke saath upgrade karta hai."""
    if not clips:
        return clips

    campaign_name = campaign_brief.get("campaign_name") or "Short-Form Clips"
    creator = campaign_brief.get("creator_name") or ""
    niche_topic = f"{campaign_name} {creator}".strip()
    platforms = target_platforms or campaign_brief.get("accepted_platforms") or ["YouTube Shorts", "Instagram Reels"]
    required_tags = [
        t if t.startswith("#") else f"#{t}"
        for t in (campaign_brief.get("required_hashtags") or [])
        if str(t).strip()
    ]
    forbidden_rules = campaign_brief.get("forbidden_rules") or []

    playbook = research_growth_playbook(
        niche_topic=niche_topic,
        platforms=platforms,
        model_name=model_name,
        force_refresh=force_refresh,
    )

    clip_summaries = [
        {
            "clip_index": idx,
            "current_title": c.get("title", ""),
            "hook": c.get("hook", ""),
            "reason": c.get("reason", ""),
            "current_description": c.get("description", ""),
        }
        for idx, c in enumerate(clips)
    ]

    prompt = f"""
You are an elite short-form viral growth copywriter optimizing clips for: {', '.join(platforms)}.

Campaign: {campaign_name}
Creator/Brand: {creator or 'Unspecified'}
MANDATORY Campaign Hashtags (EVERY clip description MUST include ALL of these verbatim): {required_tags or 'None'}
Forbidden Rules (NEVER violate): {forbidden_rules or 'None'}

Latest Researched Growth Playbook:
{playbook}

Clips to Optimize:
{json.dumps(clip_summaries, indent=2, ensure_ascii=False)}

Instructions for EACH clip (return exact matching `clip_index`):
1. `title`: Max 58 characters. High-curiosity, searchable niche keyword front-loaded, zero fake clickbait.
2. `creator_mention`: Creator's official @handle from the playbook (e.g. "@drguillaumedulude") or "Credit: {creator}" if no verified handle is found.
3. `description`: Ready-to-paste viral caption structured for maximum reach & watch-time:
   - Line 1: Scroll-stopping curiosity hook / bold takeaway (visible before 'more' fold).
   - Line 2: 1 short SEO-rich value line + natural engagement CTA (e.g. "Save this for later" or a specific question that sparks comments).
   - Line 3: Creator credit/mention (e.g. "Via @handle" or "Credit: Creator Name").
   - Line 4: ALL mandatory campaign hashtags + 5 to 7 targeted hashtags (mix of niche-specific, topic keywords, creator name tag, and #reels / #shorts). NEVER leave hashtags empty.
4. `hashtags`: Exact list of all hashtags used (each starting with '#', minimum 5 hashtags).
5. `pinned_comment`: 1 short, mildly debatable or relatable comment to pin and double comment velocity.
6. `applied_tricks`: 2-3 short bullets stating which growth techniques were applied.
"""

    client = genai.Client()
    print(f"[GrowthStrategist] Optimizing titles, captions & hashtags for {len(clips)} clip(s)...")
    res = _generate_with_retry(
        client,
        model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=OptimizedCopyPlan,
            temperature=0.45,
        ),
    )
    if not res.text:
        return clips

    plan = OptimizedCopyPlan.model_validate_json(res.text)
    by_idx = {item.clip_index: item for item in plan.clips}

    updated: list[dict] = []
    for idx, orig in enumerate(clips):
        opt = by_idx.get(idx)
        if not opt:
            updated.append(orig)
            continue

        desc = opt.description.strip()
        tags_clean = [t if t.startswith("#") else f"#{t}" for t in (opt.hashtags or []) if t.strip()]
        mention = (opt.creator_mention or "").strip()

        if mention and mention.lower() not in desc.lower():
            desc = f"{desc}\n\n{mention}".strip()

        # Hard guard: saare mandatory + generated hashtags description mein hone hi chahiye
        all_required = required_tags + tags_clean
        missing_tags = []
        seen_low = set()
        for t in all_required:
            low = t.lower()
            if low not in seen_low and low not in desc.lower():
                seen_low.add(low)
                missing_tags.append(t)
        if missing_tags:
            desc = f"{desc}\n\n{' '.join(missing_tags)}".strip()

        updated.append(
            {
                **orig,
                "title": opt.title.strip()[:95],
                "creator_mention": mention,
                "description": desc,
                "hashtags": tags_clean,
                "pinned_comment": opt.pinned_comment.strip(),
                "applied_tricks": opt.applied_tricks,
            }
        )

    print("[GrowthStrategist] Copy & hashtag optimization complete.")
    return updated


def optimize_plan_file(
    plan_path: Path,
    campaign_brief: dict,
    target_platforms: list[str] | None = None,
    force_refresh: bool = False,
) -> Path:
    """Analyst ke `*_plan.json` ko in-place upgrade karta hai (editor se pehle call karo)."""
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    data["clips"] = optimize_clips_metadata(
        data.get("clips") or [],
        campaign_brief=campaign_brief,
        target_platforms=target_platforms,
        force_refresh=force_refresh,
    )
    plan_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan_path


def optimize_submission_pack(pack_path: Path, force_refresh: bool = False) -> Path:
    """Existing `submission_pack.json` ke titles/descriptions/hashtags in-place upgrade karta hai."""
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    brief_stub = {
        "campaign_name": pack.get("campaign_name", ""),
        "creator_name": pack.get("creator_name", ""),
        "accepted_platforms": pack.get("accepted_platforms", []),
        "required_hashtags": pack.get("required_hashtags", []),
        "forbidden_rules": pack.get("forbidden_rules", []),
    }
    pack["clips"] = optimize_clips_metadata(
        pack.get("clips") or [],
        campaign_brief=brief_stub,
        target_platforms=pack.get("accepted_platforms"),
        force_refresh=force_refresh,
    )
    pack["optimized_by_growth_strategist"] = True
    pack_path.write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GrowthStrategist] Updated submission pack -> {pack_path}")
    return pack_path


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Optimize clip titles, captions & hashtags via search-grounded growth research.")
    parser.add_argument("--pack", type=Path, required=True, help="Path to submission_pack.json")
    parser.add_argument("--refresh", action="store_true", help="Ignore 7-day cache and search fresh tips")
    args = parser.parse_args()

    if not args.pack.exists():
        raise SystemExit(f"File nahi mili: {args.pack}")

    optimize_submission_pack(args.pack, force_refresh=args.refresh)


if __name__ == "__main__":
    main()
