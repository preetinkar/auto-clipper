"""Unified Auto-Clipper Orchestrator.

Pipeline:
    Scout (or --resume) -> Join -> Source Resolve -> Analyst -> Editor
    -> Normalize Pack -> Source Cleanup -> Growth Strategist -> Publisher -> Submitter

Examples:
    # 1. Existing cached campaign ko dry-run test karo (no re-download/render):
    python main.py --resume 43c7d7af-dc09-44cd-a88a-72dfc9d61a30 --auto-all --dry-run

    # 2. Existing cached campaign ko live publish + submit karo:
    python main.py --resume 43c7d7af-dc09-44cd-a88a-72dfc9d61a30 --auto-publish --auto-submit

    # 3. Naye campaign ke liye full end-to-end autonomous run:
    python main.py --limit 1 --auto-all
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agents.campaign_joiner import join_campaign
from agents.campaign_submitter import submit_published_clips
from agents.growth_strategist import optimize_submission_pack
from agents.publisher import publish_campaign_clips

ROOT = Path(__file__).resolve().parent
WORK_DIR = ROOT / "work"
OUTPUT_DIR = ROOT / "output"

HEAVY_MEDIA_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4a", ".mp3", ".wav", ".aac", ".part", ".ytdl"}


def _log(msg: str) -> None:
    print(msg, flush=True)


def _to_dict(obj: Any) -> dict:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return dict(obj.__dict__)
    return {}


def _campaign_id_from_brief(brief: dict) -> str:
    url = str(brief.get("campaign_url") or brief.get("url") or "")
    m = re.search(r"/campaigns/([A-Za-z0-9_-]+)", url)
    if m:
        return m.group(1)
    if brief.get("campaign_id") or brief.get("id"):
        return str(brief.get("campaign_id") or brief.get("id"))
    slug = re.sub(r"[^a-z0-9]+", "_", str(brief.get("campaign_name") or "campaign").lower()).strip("_")
    return slug[:40] or "campaign"


def _call_compat(fn, kwargs_pool: dict[str, Any]):
    """Function ke actual parameter names dekh kar sirf matching kwargs pass karta hai."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs_pool)
    accepted = {k: v for k, v in kwargs_pool.items() if k in params}
    return fn(**accepted)


# ---------------------------------------------------------------------------
# Stage 1-3 Adapters (tumhare existing scout / resolver / analyst / editor ko call karte hain)
# ---------------------------------------------------------------------------

def _run_scout_stage(limit: int, headless: bool) -> list[dict]:
    import agents.campaign_scout as scout_mod

    if hasattr(scout_mod, "CampaignScout"):
        scout = scout_mod.CampaignScout()
        for method_name in ("scout_campaigns", "run", "fetch_campaigns", "get_campaigns"):
            if hasattr(scout, method_name):
                res = _call_compat(
                    getattr(scout, method_name),
                    {"limit": limit, "max_campaigns": limit, "headless": headless},
                )
                return [_to_dict(b) for b in (res or [])]

    for fn_name in ("scout_campaigns", "run_scout", "run"):
        if hasattr(scout_mod, fn_name):
            res = _call_compat(
                getattr(scout_mod, fn_name),
                {"limit": limit, "max_campaigns": limit, "headless": headless},
            )
            return [_to_dict(b) for b in (res or [])]

    raise RuntimeError("agents/campaign_scout.py mein koi known entrypoint nahi mila.")


def _run_source_resolver_stage(brief: dict, work_dir: Path) -> dict:
    import agents.source_resolver as resolver_mod

    for fn_name in ("resolve_source", "run_source_resolver", "resolve_campaign_source", "run"):
        if hasattr(resolver_mod, fn_name):
            res = _call_compat(
                getattr(resolver_mod, fn_name),
                {"brief": brief, "campaign_brief": brief, "work_dir": work_dir, "output_dir": work_dir},
            )
            return _to_dict(res) if not isinstance(res, (str, Path)) else {"video_path": str(res)}

    raise RuntimeError("agents/source_resolver.py mein koi known entrypoint nahi mila.")


def _run_analyst_stage(brief: dict, source_info: dict, work_dir: Path) -> dict:
    import agents.analyst as analyst_mod

    video_path = str(source_info.get("video_path") or source_info.get("file") or "")
    raw_source_url = str(source_info.get("source_url") or source_info.get("url") or "")
    has_local = bool(video_path and Path(video_path).exists())
    analyst_input = video_path if has_local else raw_source_url

    for fn_name in ("run_analyst", "analyze_video", "analyze_campaign", "run"):
        if hasattr(analyst_mod, fn_name):
            res = _call_compat(
                getattr(analyst_mod, fn_name),
                {
                    "source": analyst_input,
                    "video_source": analyst_input,
                    "video_path": analyst_input,
                    "url": analyst_input,
                    "source_url": analyst_input,
                    "brief": brief,
                    "campaign_brief": brief,
                    "work_dir": work_dir,
                    "workspace": work_dir,
                },
            )
            return _to_dict(res)

    raise RuntimeError("agents/analyst.py mein koi known entrypoint nahi mila.")


def _run_editor_stage(editor_mod, analyst_result: dict, brief: dict, out_dir: Path, work_dir: Path, edit_directives: dict | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    analyst_result = analyst_result if isinstance(analyst_result, dict) else {}
    payload = {
        "analyst_output": analyst_result,
        "analyst_res": analyst_result,
        "plan_path": analyst_result.get("plan_path"),
        "video_path": analyst_result.get("video_path"),
        "words_path": analyst_result.get("words_path"),
        "brief": brief,
        "campaign_brief": brief,
        "output_dir": out_dir,
        "out_dir": out_dir,
        "dest_dir": out_dir,
        "work_dir": work_dir,
        "edit_directives": edit_directives,
        "directives": edit_directives,
    }
    res = _call_compat(editor_mod.run_editor, payload)

    # 1. Agar editor ne paths return kiye hain toh collect karo
    candidates: list[Path] = []
    if isinstance(res, (list, tuple)):
        for item in res:
            if isinstance(item, dict):
                for k in ("file", "path", "output_path", "output_file", "video_path"):
                    val = item.get(k)
                    if val:
                        candidates.append(Path(val))
            elif item:
                candidates.append(Path(item))
    elif isinstance(res, dict):
        for k in ("clips", "rendered_clips", "output_files", "files"):
            vals = res.get(k) or []
            if isinstance(vals, list):
                for item in vals:
                    if isinstance(item, dict):
                        for kk in ("file", "path", "output_path", "output_file", "video_path"):
                            val = item.get(kk)
                            if val:
                                candidates.append(Path(val))
                    elif item:
                        candidates.append(Path(item))

    # 2. Fallback: agar editor ne root work/ ya work_dir/ mein save kiya ho
    slug = str(analyst_result.get("video_id") or "").strip()
    if slug:
        for search_dir in (ROOT / "work", work_dir):
            if search_dir.exists():
                candidates.extend(sorted(search_dir.glob(f"{slug}*short*.mp4")))

    # 3. Clips ko isolated stage folder mein move karo (taaki out_dir ka short1 overwrite na ho)
    stage_dir = work_dir / "rendered"
    stage_dir.mkdir(parents=True, exist_ok=True)

    final_clips: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        p = p.resolve()
        if not p.exists() or p in seen:
            continue
        seen.add(p)
        target = (stage_dir / p.name).resolve()
        if p != target:
            shutil.move(str(p), str(target))
        final_clips.append(target)

    if not final_clips:
        final_clips = sorted(stage_dir.glob("*.mp4"))
    return final_clips


# ---------------------------------------------------------------------------
# Pack Normalization & Safe Source Cleanup
# ---------------------------------------------------------------------------

def _extract_nonempty_clips(pack: dict) -> list[dict]:
    for key in ("clips", "shorts", "rendered_clips", "videos"):
        val = pack.get(key)
        if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
            return val
    return []


def normalize_submission_pack(pack_path: Path, brief: dict, out_dir: Path, work_dir: Path) -> dict:
    """Guarantees consistent `clips` schema aur kabhi existing clips ko [] se overwrite nahi karta."""
    existing: dict = {}
    if pack_path.exists():
        try:
            existing = json.loads(pack_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    clips = _extract_nonempty_clips(existing)

    # Agar pack mein clips missing hon lekin disk par rendered .mp4 files hon toh recover karo
    if not clips:
        mp4s = sorted(
            out_dir.glob("*.mp4"),
            key=lambda p: (int(m.group(1)) if (m := re.search(r"(\d+)$", p.stem)) else 999, p.name),
        )
        plan_clips: list[dict] = []
        plan_files = sorted(work_dir.glob("*_plan.json")) if work_dir.exists() else []
        if plan_files:
            try:
                plan_clips = json.loads(plan_files[0].read_text(encoding="utf-8")).get("clips") or []
            except Exception:
                pass

        for idx, mp4 in enumerate(mp4s):
            p = plan_clips[idx] if idx < len(plan_clips) else {}
            clips.append(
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

    if not clips:
        raise RuntimeError(f"Output folder mein koi rendered clips nahi mili: {out_dir}")

    pack = {
        **existing,
        "campaign_id": brief.get("campaign_id") or out_dir.name,
        "campaign_name": brief.get("campaign_name") or existing.get("campaign_name") or out_dir.name,
        "campaign_url": brief.get("campaign_url") or existing.get("campaign_url") or "",
        "creator_name": existing.get("creator_name") or brief.get("creator_name") or "",
        "accepted_platforms": brief.get("accepted_platforms") or existing.get("accepted_platforms") or ["YouTube Shorts", "Instagram Reels"],
        "required_hashtags": brief.get("required_hashtags") or existing.get("required_hashtags") or [],
        "forbidden_rules": brief.get("forbidden_rules") or existing.get("forbidden_rules") or [],
        "clips": clips,
    }
    pack_path.write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
    return pack


def cleanup_source_media(work_dir: Path, out_dir: Path) -> None:
    """Rendered Shorts verify hone ke baad work/<id>/ se bhari downloaded source media delete karta hai."""
    rendered_ok = [p for p in out_dir.glob("*.mp4") if p.stat().st_size > 100_000]
    if not rendered_ok or not work_dir.exists():
        return

    freed_bytes = 0
    removed_files = 0
    for item in work_dir.iterdir():
        if item.is_file() and item.suffix.lower() in HEAVY_MEDIA_EXTS:
            try:
                size = item.stat().st_size
                item.unlink()
                freed_bytes += size
                removed_files += 1
            except Exception as e:
                _log(f"[Cleanup] Could not delete {item.name}: {e}")

    if removed_files:
        mb = freed_bytes / (1024 * 1024)
        _log(f"[Cleanup] Removed {removed_files} source file(s) from {work_dir.name} (freed {mb:.1f} MB). JSON caches kept.")


# ---------------------------------------------------------------------------
# Single Campaign Lifecycle
# ---------------------------------------------------------------------------

def process_campaign(brief: dict, args: argparse.Namespace) -> None:
    cid = _campaign_id_from_brief(brief)
    campaign_url = str(brief.get("campaign_url") or f"https://contentrewards.com/c/campaigns/{cid}")
    brief["campaign_id"] = cid
    brief["campaign_url"] = campaign_url

    work_dir = WORK_DIR / cid
    out_dir = OUTPUT_DIR / cid
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Brief cache save karo
    brief_file = work_dir / "campaign_brief.json"
    if not brief_file.exists():
        brief_file.write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")

    pack_path = out_dir / "submission_pack.json"
    _log(f"\n==================== CAMPAIGN: {brief.get('campaign_name', cid)} ====================")

    # 0. Pre-Join Geo Eligibility Gate
    geo_rule = str(brief.get("audience_geo_restriction") or "Unspecified")
    is_ww = brief.get("is_worldwide_eligible", True)
    if not is_ww and not getattr(args, "allow_geo_restricted", False):
        _log(
            f"[Main] SKIPPING '{brief.get('campaign_name', cid)}' -> "
            f"Geo-restricted ({geo_rule}). Override ke liye --allow-geo-restricted lagao."
        )
        return False

    # 1. Join Campaign (pehle join karo taaki closed/full campaign pe time waste na ho)
    if args.auto_join:
        join_res = join_campaign(campaign_url, headless=args.headless, dry_run=args.dry_run)
        status = join_res.get("status")
        _log(f"[Main] Join status -> {status}")
        if status == "not_logged_in":
            raise RuntimeError("ContentRewards logged-out hai. Pehle `python setup_login.py` chalao.")
        if status == "not_found" and not args.dry_run:
            _log("[Main] Warning: Join button nahi mila, manually verify kar lena.")

    # 1.5 Post-Join Re-Scrape: agar pre-join page par source/Drive links gated the toh ab unlock hoke mil jayenge
    if args.auto_join and not args.dry_run and not brief.get("source_links") and not brief.get("asset_links") and not brief.get("drive_asset_links"):
        _log("[Main] Source/Drive links pre-join empty the — post-join page refresh kar raha hun...")
        from agents.campaign_scout import scout_campaigns
        refreshed = scout_campaigns(limit=1, headless=args.headless, campaign_url=campaign_url)
        if not refreshed:
            _log("[Main] Post-join guidelines failed eligibility check — skipping.")
            return False
        if refreshed:
            brief.update({k: v for k, v in refreshed[0].items() if v is not None and v != ""})
            brief_file.write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
            if brief.get("skip_reason") or not brief.get("is_auto_clippable", True):
                _log(f"[Main] Post-join guidelines ke baad SKIPPING: {brief.get('skip_reason') or brief.get('clippability_reason')}")
                return False
            _log(
                f"[Main] Post-join links -> YT/Source: {len(brief.get('source_links') or [])} | "
                f"Drive: {len(brief.get('drive_asset_links') or [])}"
            )

    # 2. Source Resolve -> Analyst -> Editor (skip agar --resume aur rendered clips pehle se ready hon)
    existing_mp4s = list(out_dir.glob("*.mp4"))
    if args.resume and existing_mp4s:
        _log(f"[Main] --resume mode: {len(existing_mp4s)} rendered clip(s) mili, skipping download & edit.")
    else:
        source_info = _run_source_resolver_stage(brief, work_dir)
        import agents.editor as editor_mod

        # 3 & 4. Analyst + Editor (supports both single long-form video & multi-file pre-cut folders)
        target_clips = 3
        source_paths = [
            p for p in (source_info.get("video_paths") or [source_info.get("video_path")]) if p and Path(p).exists()
        ]
        if not source_paths:
            source_paths = [str(source_info.get("source_url") or "")]

        campaign_slug = re.sub(r"[^a-z0-9]+", "_", brief.get("campaign_name", "clip").lower()).strip("_")[:24]

        from agents.visual_director import analyze_visual_directives

        # Har source ka analyst result + directives store karo taaki heal re-render bina re-analysis ke ho sake
        source_runs: list[dict] = []

        def _first_pass() -> tuple[list[Path], list[dict], dict]:
            rendered_clips: list[Path] = []
            combined_plan_clips: list[dict] = []
            last_directives: dict = {}
            for src_idx, src_path in enumerate(source_paths, start=1):
                if len(rendered_clips) >= target_clips:
                    break

                src_work_dir = (work_dir / f"src_{src_idx}") if len(source_paths) > 1 else work_dir
                src_work_dir.mkdir(parents=True, exist_ok=True)

                step_source = {
                    **source_info,
                    "video_path": src_path if Path(src_path).exists() else "",
                    "source_url": source_info.get("source_url", "") or src_path,
                }
                _log(f"[Main] Processing source {src_idx}/{len(source_paths)} -> {Path(src_path).name}")

                edit_directives = {}
                if Path(src_path).exists():
                    edit_directives = analyze_visual_directives(brief, src_path, src_work_dir)
                last_directives = edit_directives or {}

                analyst_res = _run_analyst_stage(brief, step_source, src_work_dir)
                new_clips = _run_editor_stage(editor_mod, analyst_res, brief, out_dir, src_work_dir, edit_directives=edit_directives)

                plan_clips: list[dict] = []
                plan_path = Path(analyst_res.get("plan_path", "")) if isinstance(analyst_res, dict) else Path("")
                if plan_path.exists():
                    try:
                        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
                        plan_clips = plan_data.get("clips", []) if isinstance(plan_data, dict) else plan_data
                    except Exception:
                        plan_clips = []

                for idx_in_src, clip_path in enumerate(new_clips):
                    if len(rendered_clips) >= target_clips:
                        clip_path.unlink(missing_ok=True)
                        continue
                    clip_num = len(rendered_clips) + 1
                    final_path = out_dir / f"{campaign_slug}_short{clip_num}.mp4"
                    if clip_path.resolve() != final_path.resolve():
                        if final_path.exists():
                            final_path.unlink()
                        shutil.move(str(clip_path), str(final_path))
                    rendered_clips.append(final_path)

                    meta = dict(plan_clips[idx_in_src]) if idx_in_src < len(plan_clips) else {}
                    meta["file"] = str(final_path)
                    combined_plan_clips.append(meta)

                source_runs.append(
                    {
                        "src_idx": src_idx,
                        "src_work_dir": src_work_dir,
                        "analyst_res": analyst_res,
                        "base_directives": edit_directives or {},
                    }
                )

            return rendered_clips, combined_plan_clips, last_directives

        def _rerender(overrides: dict | None) -> tuple[list[Path], list[dict], dict]:
            rendered_clips: list[Path] = []
            combined_plan_clips: list[dict] = []
            last_directives: dict = {}
            for run in source_runs:
                if len(rendered_clips) >= target_clips:
                    break
                src_work_dir = run["src_work_dir"]
                src_work_dir.mkdir(parents=True, exist_ok=True)
                # stale stage files saaf karo
                stage_dir = src_work_dir / "rendered"
                if stage_dir.exists():
                    for old in stage_dir.glob("*.mp4"):
                        old.unlink(missing_ok=True)

                healed = {**(run.get("base_directives") or {}), **(overrides or {})}
                last_directives = healed
                analyst_res = run["analyst_res"]
                new_clips = _run_editor_stage(editor_mod, analyst_res, brief, out_dir, src_work_dir, edit_directives=healed)

                plan_clips: list[dict] = []
                plan_path = Path(analyst_res.get("plan_path", "")) if isinstance(analyst_res, dict) else Path("")
                if plan_path.exists():
                    try:
                        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
                        plan_clips = plan_data.get("clips", []) if isinstance(plan_data, dict) else plan_data
                    except Exception:
                        plan_clips = []

                for idx_in_src, clip_path in enumerate(new_clips):
                    if len(rendered_clips) >= target_clips:
                        clip_path.unlink(missing_ok=True)
                        continue
                    clip_num = len(rendered_clips) + 1
                    final_path = out_dir / f"{campaign_slug}_short{clip_num}.mp4"
                    if clip_path.resolve() != final_path.resolve():
                        if final_path.exists():
                            final_path.unlink()
                        shutil.move(str(clip_path), str(final_path))
                    rendered_clips.append(final_path)

                    meta = dict(plan_clips[idx_in_src]) if idx_in_src < len(plan_clips) else {}
                    meta["file"] = str(final_path)
                    combined_plan_clips.append(meta)

            return rendered_clips, combined_plan_clips, last_directives

        rendered_clips, combined_plan_clips, last_directives = _first_pass()

        # Stale published_clips.json delete karo taaki purane URLs submit na hon
        stale_pub = out_dir / "published_clips.json"
        if stale_pub.exists():
            stale_pub.unlink()
        # Stale submission_pack.json bhi delete karo taaki GrowthStrategist fresh copy banaye
        stale_pack = out_dir / "submission_pack.json"
        if stale_pack.exists():
            stale_pack.unlink()

        # Visual QA gate: galat rendered clips publish/submit se pehle block karo
        from agents.visual_director import verify_rendered_clip

        def _run_qa(clips, plan, directives) -> tuple[list[Path], list[dict], list[dict]]:
            qa_passed_clips: list[Path] = []
            qa_passed_plan: list[dict] = []
            qa_reports: list[dict] = []
            for clip_path, meta in zip(clips, plan):
                qa = verify_rendered_clip(brief, directives, clip_path, work_dir)
                qa_reports.append(qa)
                if qa.get("passed"):
                    qa_passed_clips.append(clip_path)
                    qa_passed_plan.append(meta)
                else:
                    _log(f"[Main][QA-REJECT] Blocking {clip_path.name} from publish/submit -> {qa.get('issues')}")
                    rej_dir = work_dir / "_qa_rejected"
                    rej_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(clip_path), str(rej_dir / clip_path.name))
            return qa_passed_clips, qa_passed_plan, qa_reports

        qa_passed_clips, qa_passed_plan, qa_reports = _run_qa(rendered_clips, combined_plan_clips, last_directives)

        bad_captions = any(r.get("has_double_captions") for r in qa_reports)
        bad_framing = any(r.get("faces_properly_framed") is False for r in qa_reports)

        if not qa_passed_clips and (bad_captions or bad_framing):
            healed_directives = dict(last_directives)
            if bad_captions and last_directives.get("add_captions", True):
                _log("[Main][QA-HEAL] Double captions detected -> disabling extra captions...")
                healed_directives["add_captions"] = False
                healed_directives["force_no_captions"] = True
            if bad_framing:
                _log("[Main][QA-HEAL] Face crop issue detected -> zooming out vertical panel (min_h_pct=0.76)...")
                healed_directives["min_h_pct"] = 0.76
                healed_directives["top_y_pct"] = 0.44
                healed_directives["bottom_y_pct"] = 0.44
            _log("[Main][QA-HEAL] Re-rendering with healed directives...")
            for p in list(out_dir.glob(f"{campaign_slug}_short*.mp4")):
                p.unlink(missing_ok=True)
            rendered_clips, combined_plan_clips, last_directives = _rerender(healed_directives)
            qa_passed_clips, qa_passed_plan, qa_reports = _run_qa(rendered_clips, combined_plan_clips, last_directives)

        if not qa_passed_clips:
            raise RuntimeError("Saare rendered clips Visual QA mein fail ho gaye — publish/submit aborted.")
        rendered_clips = qa_passed_clips
        combined_plan_clips = qa_passed_plan

        if not rendered_clips:
            raise RuntimeError(f"Output folder mein koi rendered clips nahi mili: {out_dir}")

        # Unified plan file save karo taaki GrowthStrategist ko saari clips ka context mile
        combined_plan_path = work_dir / f"{campaign_slug}_combined_plan.json"
        combined_plan_path.write_text(
            json.dumps({"clips": combined_plan_clips}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        analyst_result = {"plan_path": str(combined_plan_path), "clips": combined_plan_clips}

    # 3. Standardize submission_pack.json
    pack = normalize_submission_pack(pack_path, brief, out_dir, work_dir)

    # 4. Source video cleanup (heavy raw media hatao, JSON caches bacha ke rakho)
    if not args.keep_source and not args.dry_run:
        cleanup_source_media(work_dir, out_dir)

    # 5. Growth Strategist (Multi-tier Gemini -> Groq viral copy, @mentions, hashtags)
    if args.force_optimize or not pack.get("growth_optimized"):
        optimize_submission_pack(pack_path)
    else:
        _log("[Main] submission_pack.json already growth_optimized (use --force-optimize to regenerate).")

    # 6. Publish to YouTube / Instagram (auto-respects Scout's YT/IG routing)
    requested_platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    recommended = [p.strip().lower() for p in (brief.get("recommended_platforms") or []) if p.strip()]
    explicit_platforms_flag = any(arg == "--platforms" or arg.startswith("--platforms=") for arg in sys.argv[1:])

    if recommended and not explicit_platforms_flag:
        requested_platforms = [p for p in requested_platforms if p in recommended]
        _log(f"[Main] Smart platform route ({brief.get('audience_geo', 'Worldwide')}) -> {requested_platforms}")
    published_path = out_dir / "published_clips.json"

    # Safety filter: submission_pack.json mein sirf wahi clips rakho jin ki .mp4 exist karti ho
    pack_file = out_dir / "submission_pack.json"
    if pack_file.exists():
        try:
            pack_data = json.loads(pack_file.read_text(encoding="utf-8"))
            valid_clips = [c for c in (pack_data.get("clips") or []) if c.get("file") and Path(c["file"]).exists()]
            if len(valid_clips) != len(pack_data.get("clips") or []):
                pack_data["clips"] = valid_clips
                pack_file.write_text(json.dumps(pack_data, indent=2, ensure_ascii=False), encoding="utf-8")
                _log(f"[Main] Synced submission_pack.json -> {len(valid_clips)} existing QA-passed clip(s).")
        except Exception as e:
            _log(f"[Main] submission_pack.json sync skipped ({e})")

    if args.auto_publish:
        published = publish_campaign_clips(
            pack_path,
            requested_platforms=requested_platforms,
            headless=args.headless,
            dry_run=args.dry_run,
        )
        _log(f"[Main] Publisher finished for {len(published)} clip(s).")

    # 7. Submit live URLs to Content Rewards
    if args.dry_run and not args.auto_submit:
        _log("[Main][DRY-RUN] Skipping submitter (no live publish in this run).")
    elif args.auto_submit:
        if not published_path.exists():
            _log("[Main] published_clips.json nahi mila — skipping submitter.")
        else:
            sub_res = submit_published_clips(
                campaign_url,
                published_path,
                headless=args.headless,
                dry_run=args.dry_run,
            )
            _log(f"[Main] Submitter results -> {sub_res}")

    return True


def _load_resume_brief(campaign_id: str) -> dict:
    brief_file = WORK_DIR / campaign_id / "campaign_brief.json"
    pack_file = OUTPUT_DIR / campaign_id / "submission_pack.json"

    brief: dict = {"campaign_id": campaign_id}
    if brief_file.exists():
        brief.update(json.loads(brief_file.read_text(encoding="utf-8")))
    elif pack_file.exists():
        brief.update(json.loads(pack_file.read_text(encoding="utf-8")))

    brief.setdefault("campaign_url", f"https://contentrewards.com/c/campaigns/{campaign_id}")
    brief.setdefault("campaign_name", campaign_id)
    return brief


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Unified Whop Content Rewards Auto-Clipper Pipeline.")
    parser.add_argument("--limit", type=int, default=1, help="Kitne campaigns process karne hain")
    parser.add_argument("--resume", default="", help="Cached campaign ID (e.g. 43c7d7af-dc09-44cd-a88a-72dfc9d61a30)")
    parser.add_argument("--platforms", default="youtube,instagram", help="Comma-separated platforms")
    parser.add_argument("--auto-join", action="store_true", help="Automatically join campaign")
    parser.add_argument("--auto-publish", action="store_true", help="Upload clips to YouTube/Instagram")
    parser.add_argument("--auto-submit", action="store_true", help="Submit published links on Content Rewards")
    parser.add_argument("--auto-all", action="store_true", help="Shortcut for --auto-join --auto-publish --auto-submit")
    parser.add_argument("--force-optimize", action="store_true", help="Re-run GrowthStrategist even if already optimized")
    parser.add_argument("--keep-source", action="store_true", help="Do not delete downloaded raw source video")
    parser.add_argument("--headless", action="store_true", help="Run browser agents headless")
    parser.add_argument("--dry-run", action="store_true", help="Test everything without clicking final Join/Publish/Submit")
    parser.add_argument(
        "--allow-geo-restricted",
        action="store_true",
        help="US/UK/EU-only audience wale campaigns ko bhi skip mat karo",
    )
    args = parser.parse_args()

    if args.auto_all:
        args.auto_join = True
        args.auto_publish = True
        args.auto_submit = True

    if args.resume:
        briefs = [_load_resume_brief(args.resume.strip())]
        succeeded = 0
        for brief in briefs:
            if succeeded >= args.limit:
                break
            try:
                ok = process_campaign(brief, args)
                if ok is not False:
                    succeeded += 1
            except Exception as e:
                _log(
                    f"[Main][FAIL] Campaign '{brief.get('campaign_name', 'unknown')}' failed: {e}\n"
                    "[Main] Shifting automatically to next ranked campaign..."
                )
        return

    briefs = _run_scout_stage(limit=max(args.limit * 3, 3), headless=args.headless)
    if not briefs:
        _log("[Main] Scout ko koi eligible campaign nahi mila.")
        return

    succeeded = 0
    for brief in briefs:
        if succeeded >= args.limit:
            break
        try:
            ok = process_campaign(brief, args)
            if ok is not False:
                succeeded += 1
        except Exception as e:
            _log(
                f"[Main][FAIL] Campaign '{brief.get('campaign_name', 'unknown')}' failed: {e}\n"
                "[Main] Shifting automatically to next ranked campaign..."
            )


if __name__ == "__main__":
    main()