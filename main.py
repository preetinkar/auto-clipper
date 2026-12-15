"""Auto Clipper - Main Dispatcher.

Flow:
    1. CampaignScout  -> Whop Content Rewards scan + rules parse (Gemini)
    2. SourceResolver -> Direct link / Channel /videos / YouTube auto-search
    3. Analyst        -> Download + Groq Whisper + Campaign-rule clip plan
    4. Editor         -> Trim + 9:16 face-track crop + word captions
    5. Output Pack    -> Clean Shorts + submission_pack.json in output/<slug>/

Run:
    python setup_login.py                          # One-time Whop login
    python main.py --limit 3                       # Full auto mode
    python main.py --url "https://whop.com/..."    # Single campaign
    python main.py --url "..." --source "YT_URL"   # Manual source override
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent

MEDIA_CLEANUP_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".mp3", ".m4a", ".wav"}


def _cleanup_work_media(work_dir: Path, protected_files: set[Path] | None = None) -> None:
    """Clips render hone ke baad work_dir se heavy source/temp media delete karta hai."""
    keep = {p.resolve() for p in (protected_files or set())}
    deleted_count = 0
    freed_bytes = 0

    for f in work_dir.iterdir():
        if not f.is_file():
            continue
        if f.suffix.lower() not in MEDIA_CLEANUP_EXTS:
            continue
        if f.resolve() in keep:
            continue
        try:
            freed_bytes += f.stat().st_size
            f.unlink()
            deleted_count += 1
        except OSError as e:
            print(f"[Cleanup] Could not delete {f.name}: {e}")

    if deleted_count:
        freed_mb = freed_bytes / (1024 * 1024)
        print(f"[Cleanup] Deleted {deleted_count} temp/source file(s), freed {freed_mb:.1f} MB.")


def main() -> int:
    load_dotenv(ROOT / ".env")

    # Env load hone ke baad agent imports
    from agents.analyst import run_analyst
    from agents.campaign_scout import (
        CampaignScout,
        distribute,
        mark_campaign_processed,
    )
    from agents.editor import run_editor
    from agents.growth_strategist import optimize_plan_file
    from agents.source_resolver import mark_video_processed, resolve_source_video
    from agents.campaign_joiner import join_campaign
    from agents.publisher import publish_campaign_clips
    from agents.campaign_submitter import submit_published_clips

    parser = argparse.ArgumentParser(description="Find Whop clipping campaigns and generate Shorts.")
    parser.add_argument("--url", default=None, help="Specific Whop campaign URL (optional)")
    parser.add_argument("--source", default=None, help="Manual YouTube/Drive URL override (optional)")
    parser.add_argument("--limit", type=int, default=3, help="Max campaigns to scan in auto mode")
    parser.add_argument("--headless", action="store_true", help="Hide browser (may trigger Cloudflare)")
    parser.add_argument("--force", action="store_true", help="Run even if campaign is marked unsuitable")
    parser.add_argument("--include-seen", action="store_true", help="Do not skip already processed campaigns")
    parser.add_argument(
        "--platforms",
        default="youtube,instagram",
        help="Target platforms (comma-separated: youtube, instagram, tiktok)",
    )
    parser.add_argument("--work", default="work", help="Folder for raw downloads & temp files")
    parser.add_argument("--out", default="output", help="Folder for final ready-to-upload Shorts")
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="Do not delete downloaded source video/audio after clips are rendered",
    )
    parser.add_argument("--auto-join", action="store_true", help="Auto join campaign before processing")
    parser.add_argument("--auto-publish", action="store_true", help="Auto publish clips to platforms")
    parser.add_argument("--auto-submit", action="store_true", help="Auto submit published URLs to Whop")
    parser.add_argument("--dry-run", action="store_true", help="Dry run for join/publish/submit")
    args = parser.parse_args()

    work_root = ROOT / args.work
    out_root = ROOT / args.out
    work_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Agent 1: Campaign Scout
    print("1. Scanning Whop Content Rewards campaigns...")
    try:
        allowed_platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
        scout = CampaignScout()
        briefs = scout.find_campaigns(
            limit=args.limit,
            target_url=args.url,
            headless=args.headless,
            skip_processed=(args.url is None and not args.include_seen),
            allowed_platforms=allowed_platforms,
        )
    except FileNotFoundError as error:
        print(f"Error: {error}")
        return 1
    except Exception as error:
        print(f"Scout failed: {error}")
        return 1

    if not briefs:
        print("No campaigns found. Check Whop login or try --include-seen.")
        return 1

    tasks = distribute(briefs, work_root=work_root, only_suitable=not args.force)
    if not tasks:
        print("Koi suitable campaign nahi mila. Rejected reasons:")
        for b in briefs:
            print(f"  - {b.campaign_name}: {b.rejection_reason}")
        return 1

    if args.source and len(tasks) > 1:
        print("Warning: --source sirf 1st campaign par apply hoga (baaki auto-resolve honge).")

    print(f"2. Got {len(tasks)} suitable campaign(s). Starting pipeline...")
    completed = 0

    for idx, task in enumerate(tasks, start=1):
        brief = task.brief
        brief_dict = brief.model_dump()

        print(f"\n================ [{idx}/{len(tasks)}] {brief.campaign_name} ================")
        print(f"URL       : {brief.campaign_url}")
        print(f"Payout    : {brief.payout_summary}")
        print(f"Platforms : {', '.join(brief.accepted_platforms) or 'Unspecified'}")
        print(f"Duration  : {brief.min_duration_sec}s - {brief.max_duration_sec}s")
        print(f"Watermark : {brief.required_overlay_or_watermark}")

        try:
            # 1) Auto join (before source resolve)
            if args.auto_join:
                join_res = join_campaign(brief.campaign_url, headless=args.headless, dry_run=args.dry_run)
                if join_res.get("status") == "not_found":
                    print("[Main] Join button nahi mila, manual check required.")

            # 2. Source Video Resolve (Auto ya manual override)
            if args.source and idx == 1:
                source_video = {
                    "video_id": "",
                    "url": args.source.strip(),
                    "title": "Manual Source Override",
                }
            else:
                source_video = resolve_source_video(brief_dict)

            print(f"[Dispatcher] Source Video: {source_video['title']} ({source_video['url']})")

            # 3. Agent 2: Analyst (work/<slug>/ ke andar download + transcribe + plan)
            analyst_output = run_analyst(
                source_url=source_video["url"],
                campaign_brief=brief_dict,
                workspace=str(task.work_dir),
                target_platforms=allowed_platforms,
            )

            optimize_plan_file(
                Path(analyst_output["plan_path"]),
                campaign_brief=brief_dict,
                target_platforms=allowed_platforms,
            )

            # 4. Agent 3: Editor (9:16 face-track crop + captions)
            shorts = run_editor(analyst_output, workspace=str(task.work_dir))
            if not shorts:
                print("[Dispatcher] Koi valid clip generate nahi hui, skipping output.")
                continue

            # 5. Final clips aur submission pack ko clean output/<slug>/ folder mein move karo
            campaign_out_dir = out_root / brief.slug
            campaign_out_dir.mkdir(parents=True, exist_ok=True)

            final_items = []
            for item in shorts:
                src_file = Path(item["file"])
                dst_file = campaign_out_dir / src_file.name
                shutil.move(str(src_file), str(dst_file))
                final_items.append({**item, "file": str(dst_file)})

            pack_path = campaign_out_dir / "submission_pack.json"
            submission_pack = {
                "campaign_name": brief.campaign_name,
                "campaign_url": brief.campaign_url,
                "payout_summary": brief.payout_summary,
                "accepted_platforms": brief.accepted_platforms,
                "allows_youtube_shorts": brief.allows_youtube_shorts,
                "allows_instagram_reels": brief.allows_instagram_reels,
                "source_video_url": source_video["url"],
                "required_hashtags": brief.required_hashtags,
                "watermark_note": brief.required_overlay_or_watermark,
                "submission_instructions": brief.submission_instructions,
                "generated_shorts": final_items,
            }
            pack_path.write_text(
                json.dumps(submission_pack, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            # Success ke baad hi processed mark karo
            if source_video.get("video_id"):
                mark_video_processed(source_video["video_id"])
            mark_campaign_processed(brief.campaign_url)

            # 3) Publish + Submit
            if args.auto_publish:
                published = publish_campaign_clips(
                    pack_path,
                    requested_platforms=allowed_platforms,
                    headless=args.headless,
                    dry_run=args.dry_run,
                )
                if args.auto_submit and published:
                    submit_published_clips(
                        brief.campaign_url,
                        pack_path.parent / "published_clips.json",
                        headless=args.headless,
                        dry_run=args.dry_run,
                    )

            # Sirf tab delete karo jab final clips successfully output mein ban chuke hon
            if not args.keep_source and final_items:
                protected = {Path(c["file"]).resolve() for c in final_items if c.get("file")}
                _cleanup_work_media(task.work_dir, protected_files=protected)

            print(f"[Done] {len(final_items)} Short(s) ready in: {campaign_out_dir}")
            completed += 1

        except Exception as error:
            print(f"[Error] Campaign '{brief.campaign_name}' failed: {error}")
            print("        Moving to next campaign...")
            continue

    print(f"\nFinished: {completed}/{len(tasks)} campaign(s) completed.")
    return 0 if completed > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
    