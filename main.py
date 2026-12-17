"""Auto-Clipper orchestrator.

    python main.py --auto-all --loop               # full autonomous run, campaign after campaign
    python main.py --auto-all --limit 1            # one campaign, then stop
    python main.py --resume <campaign_id> --auto-publish --auto-submit
    python main.py --resume <campaign_id> --dry-run    # render + QA + copy, post nothing

Every step is cached by input hash and recorded in output/<id>/manifest.json,
so rerunning the same command is always safe.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from agents import media
from agents.analyst import plan_clips, transcribe, words_in
from agents.campaign_joiner import join_campaign
from agents.campaign_submitter import (_collect_pending_links, _ledger_path_for,
                                       _load_submitted_ledger, submit_published_clips)
from agents.compliance import load_spec, missing_spoken
from agents.editor import RENDER_VERSION, render_clip
from agents.growth_strategist import write_copy
from agents.llm_router import LLMUnavailable
from agents.publisher import publish_clips
from agents.source_resolver import resolve_source
from agents.state import Manifest, UploadLog, atomic_write, read_json
from agents.visual_director import (analyze_visual_directives, fetch_guideline_pdf,
                                    guideline_notes, verify_rendered_clip)

ROOT = Path(__file__).resolve().parent
WORK_DIR, OUTPUT_DIR = ROOT / "work", ROOT / "output"


def log(msg: str) -> None:
    print(msg, flush=True)


def campaign_id(brief: dict) -> str:
    m = re.search(r"/campaigns/([A-Za-z0-9_-]+)", str(brief.get("campaign_url") or ""))
    return m.group(1) if m else str(brief.get("campaign_id") or "campaign")


def analyze_source(path: str, brief, spec, work_dir: Path, guidance: str) -> list[dict]:
    """Vision and transcription run side by side; planning needs both."""
    log(f"[Main] Analysing {Path(path).name} ...")
    info = media.probe(path)
    cache = work_dir / "cache" / media.fingerprint(path)
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        directives_job = pool.submit(analyze_visual_directives, brief, path, cache, guidance)
        transcript_job = pool.submit(transcribe, path, info, cache, spec)
        directives, (words, sentences) = directives_job.result(), transcript_job.result()
    directives["add_captions"] = spec.captions_policy != "forbidden"
    plans = plan_clips(path, info, words, sentences, brief, spec, directives, cache)
    return [{**p, "source": path, "source_fp": media.fingerprint(path), "directives": directives,
             "words": words_in(words, p["segments"])} for p in plans]


def render_and_check(cid: str, job: dict, brief: dict, out_dir: Path, work_dir: Path, manifest: Manifest) -> None:
    """Render (if needed), QA, and try one targeted fix. Each clip is independent."""
    entry = manifest.clips[cid]
    path = Path(entry["file"])

    def cached() -> bool:
        return path.exists() and bool(entry.get("render")) and entry.get("file_fp") == media.fingerprint(path)

    if cached() and entry["status"] in ("qa_passed", "qa_failed"):
        return  # verdict already recorded for exactly this file
    directives = dict(job["directives"])
    for attempt in (1, 2):
        if not cached():
            started = time.time()
            info = render_clip(job["source"], job["segments"], job["words"], directives, path, work_dir / "render")
            manifest.update(cid, render=info, file_fp=media.fingerprint(path))
            log(f"[Editor] {path.name} rendered in {time.time() - started:.0f}s")
        qa = verify_rendered_clip(brief, path, entry["render"])
        status = {"pass": "qa_passed", "fail": "qa_failed", "defer": "qa_deferred"}[qa["verdict"]]
        manifest.update(cid, qa=qa, status=status)
        log(f"[QA] {path.name}: {qa['verdict']} {qa.get('issues') or ''}")
        if qa["verdict"] != "fail" or attempt == 2:
            return
        if qa.get("has_double_captions"):
            directives["add_captions"] = False
        elif qa.get("faces_properly_framed") is False:
            directives["layout_mode"] = "full_frame_blur_bg"  # whole frame visible: nothing can be cropped
        else:
            return
        path.unlink(missing_ok=True)


def usable_sources(brief: dict, work_dir: Path) -> list[str]:
    """Resolve footage, drop broken files, and try ONE fresh download to repair them."""
    def resolve() -> list[Path]:
        source = resolve_source(brief, work_dir)
        found = source.get("video_paths") or [source.get("video_path")]
        return sorted(Path(p) for p in found if p and Path(p).is_file())

    paths = resolve()
    bad = [p for p in paths if not media.is_complete(p)]
    marker = work_dir / "redownload_tried.json"
    signature = sorted(f"{p.name}:{p.stat().st_size}" for p in bad)
    if bad and read_json(marker, None) != signature:
        log(f"[Main] Broken/cut-off video(s): {[p.name for p in bad]}. Downloading again once...")
        atomic_write(marker, signature)
        aside = work_dir / "_broken"
        shutil.rmtree(aside, ignore_errors=True)
        aside.mkdir()
        cached = [work_dir / n for n in ("extracted_assets", "drive_assets")] + list(work_dir.glob("source*.*"))
        moved = [p for p in cached if p.exists()]
        names = {p.name for p in paths}
        for p in moved:
            p.rename(aside / p.name)
        try:
            fresh = resolve()
        except Exception as e:
            log(f"[Main] Re-download failed: {e}")
            fresh = []
        if names <= {p.name for p in fresh}:  # never swap in different footage
            paths = fresh
        else:
            for p in moved:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
                (aside / p.name).rename(p)
        bad = [p for p in paths if not media.is_complete(p)]
    for p in bad:
        log(f"[Main] Skipping broken source: {p.name}")
    good = [str(p) for p in paths if p not in bad]
    if not good:
        raise RuntimeError("No complete video file to work with.")
    return good


def build_clips(brief: dict, spec, work_dir: Path, out_dir: Path, manifest: Manifest, max_clips: int) -> None:
    paths = usable_sources(brief, work_dir)
    guidance = guideline_notes(brief, work_dir, fetch_guideline_pdf(brief, work_dir))

    failed: set[str] = set()

    def safe_analyze(path):
        try:
            return analyze_source(path, brief, spec, work_dir, guidance)
        except Exception as e:
            log(f"[Main] Source {Path(path).name} skipped this run: {e}")
            failed.add(media.fingerprint(path))
            return []

    with ThreadPoolExecutor(min(3, len(paths))) as pool:
        per_source = list(pool.map(safe_analyze, paths))
    # Round-robin so one long source cannot take every slot.
    jobs = [plans[i] for i in range(6) for plans in per_source if i < len(plans)][:max_clips]

    slug = re.sub(r"[^a-z0-9]+", "_", str(brief.get("campaign_name", "clip")).lower()).strip("_")[:24] or "clip"
    todo = {}
    for job in jobs:
        cid = media.digest(RENDER_VERSION, job["source_fp"], job["segments"], job["directives"], spec.model_dump())
        if manifest.overlaps_posted(job["source_fp"], job["segments"], cid):
            log(f"[Main] Skipping '{job['title']}': same footage was already posted.")
            continue
        entry = manifest.clips.setdefault(cid, {
            "file": str(out_dir / f"{slug}_{cid}.mp4"), "title": job["title"], "hook": job["hook"],
            "source_fp": job["source_fp"], "segments": job["segments"], "status": "planned", "publish": {}})
        entry["transcript"] = " ".join(w["word"] for w in job["words"])
        missing = missing_spoken(spec, job["words"])
        if missing:
            entry["status"] = "non_compliant"
            log(f"[Main] Blocking '{job['title']}': never says {missing}")
        elif not manifest.is_posted(entry):
            todo[cid] = job

    # Clips from an older plan/rules must never reach the publisher.
    current = set(todo)
    for cid, entry in manifest.clips.items():
        if cid not in current and not manifest.is_posted(entry) and entry["source_fp"] not in failed:
            entry["status"] = "superseded"
    manifest.save()

    media.encoder_args()  # probe once, before threads start
    with ThreadPoolExecutor(media.render_workers()) as pool:
        futures = {cid: pool.submit(render_and_check, cid, job, brief, out_dir, work_dir, manifest)
                   for cid, job in todo.items()}
        for cid, future in futures.items():
            try:
                future.result()
            except Exception as e:
                manifest.clips[cid]["status"] = "error"
                log(f"[Main] Clip '{manifest.clips[cid]['title']}' failed: {e}")
    manifest.save()


def target_platforms(brief: dict, args) -> list[str]:
    platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    routed = [p.lower() for p in brief.get("recommended_platforms") or []]
    explicit = any(a.startswith("--platforms") for a in sys.argv[1:])
    return [p for p in platforms if p in routed] if routed and not explicit else platforms


def process_campaign(brief: dict, args) -> bool:
    cid = campaign_id(brief)
    url = brief.setdefault("campaign_url", f"https://contentrewards.com/c/campaigns/{cid}")
    brief["campaign_id"] = cid
    work_dir, out_dir = WORK_DIR / cid, OUTPUT_DIR / cid
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"\n===== {brief.get('campaign_name', cid)} =====")

    if brief.get("skip_reason") or brief.get("is_auto_clippable") is False:
        log(f"[Main] Skipping: {brief.get('skip_reason') or 'not auto-clippable'}")
        return False

    if args.auto_join:
        status = join_campaign(url, headless=args.headless, dry_run=args.dry_run).get("status")
        if status == "not_logged_in":
            raise RuntimeError("Content Rewards is logged out. Run `python setup_login.py`.")
        if status == "not_found" and not args.dry_run:
            log("[Main] Could not confirm the join; skipping rather than posting for an unjoined campaign.")
            return False
        has_links = any(brief.get(k) for k in ("source_links", "asset_links", "drive_asset_links"))
        if not has_links and not args.dry_run:
            from agents.campaign_scout import scout_campaigns
            fresh = scout_campaigns(limit=1, headless=args.headless, campaign_url=url)
            if not fresh:
                return False
            brief.update({k: v for k, v in fresh[0].items() if v not in (None, "")})
    atomic_write(work_dir / "campaign_brief.json", brief)

    spec = load_spec(brief, work_dir)
    manifest = Manifest(out_dir)
    build_clips(brief, spec, work_dir, out_dir, manifest, args.max_clips)

    ready = {k: c for k, c in manifest.clips.items()
             if c["status"] == "qa_passed" and Path(c["file"]).exists()
             and c["file_fp"] == media.fingerprint(c["file"])}
    need_copy = {k: c for k, c in ready.items() if not c.get("copy")}
    if need_copy:
        for k, copy in write_copy(brief, spec, need_copy).items():
            manifest.clips[k]["copy"] = copy
        manifest.save()
    atomic_write(out_dir / "submission_pack.json", {
        "campaign_id": cid, "campaign_url": url, "growth_optimized": True,
        "clips": [{"file": c["file"], **c["copy"]} for c in ready.values()]})
    if not ready:
        log("[Main] No clip passed every gate; nothing to publish.")
        return False

    platforms = target_platforms(brief, args)
    if args.dry_run or not args.auto_publish:
        for c in ready.values():
            log(f"[Main] Ready (not posted) -> {Path(c['file']).name} -> {platforms}\n{c['copy']['youtube_description']}\n")
        if not args.dry_run:
            log("[Main] Nothing was posted: add --auto-all (or --auto-publish --auto-submit) to post.")
        return True

    if manifest.data.get("legacy_published") and not args.allow_legacy_republish:
        log("[Main] This campaign has uploads from the old pipeline that can't be matched to footage. "
            "Not posting (use --allow-legacy-republish after checking your channel).")
    else:
        publish_clips(manifest, list(ready), platforms, UploadLog(OUTPUT_DIR / "_upload_log.json"),
                      headless=args.headless)

    records = manifest.published_records()
    published = out_dir / "published_clips.json"
    if records:
        atomic_write(published, records)
    if args.auto_submit and records:
        log(f"[Main] Submit -> {submit_published_clips(url, published, headless=args.headless)}")
    if args.cleanup and all(manifest.is_posted(c) for c in ready.values()):
        for sub in ("extracted_assets", "drive_assets"):
            shutil.rmtree(work_dir / sub, ignore_errors=True)
        for f in work_dir.glob("source*.*"):
            f.unlink(missing_ok=True)
    return True


def handle(brief: dict, args) -> None:
    """One campaign; its failure never stops the run."""
    try:
        process_campaign(brief, args)
    except LLMUnavailable as e:
        log(f"[Main] AI providers unavailable for this campaign, progress is cached: {e}")
    except Exception as e:
        log(f"[Main][FAIL] {brief.get('campaign_name')}: {type(e).__name__}: {e}")


def retry_leftovers(args, quota: UploadLog) -> set[str]:
    """Finish earlier campaigns: clips held by the daily limit or an outage, and unsubmitted links."""
    handled = set()
    for path in sorted(OUTPUT_DIR.glob("*/manifest.json")):
        cid = path.parent.name
        try:
            brief = read_json(WORK_DIR / cid / "campaign_brief.json", None)
            if brief is None:
                continue
            manifest = Manifest(path.parent)
            targets = [p for p in target_platforms(brief, args) if quota.allowed(p)]
            blocked = manifest.data.get("legacy_published") and not args.allow_legacy_republish
            waiting = not blocked and targets and any(
                c["status"] == "qa_deferred" or (c["status"] == "qa_passed" and any(
                    c["publish"].get(p, {}).get("status") not in ("uploading", "unknown", "published")
                    for p in targets))
                for c in manifest.clips.values())
            if waiting:
                handled.add(cid)
                handle(brief, args)
                continue
            published = path.parent / "published_clips.json"
            if args.auto_submit and published.exists() and manifest.published_records():
                ledger_path = _ledger_path_for(published)
                url = brief.get("campaign_url") or f"https://contentrewards.com/c/campaigns/{cid}"
                if _collect_pending_links(published, _load_submitted_ledger(ledger_path, url))[0]:
                    log(f"[Main] Submit (retry) {cid} -> "
                        f"{submit_published_clips(url, published, headless=args.headless)}")
        except Exception as e:
            log(f"[Main] Could not finish earlier campaign {cid}: {e}")
    return handled


def run(args) -> None:
    from agents.campaign_scout import scout_campaigns

    publishing = args.auto_publish and not args.dry_run
    quota = UploadLog(OUTPUT_DIR / "_upload_log.json")
    seen: set[str] = set()
    while True:
        if publishing:
            seen |= retry_leftovers(args, quota)
            wanted = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
            if args.loop and not any(quota.allowed(p) for p in wanted):
                log(f"[Main] Daily upload limit reached. Checking again in {args.wait_minutes} min.")
                time.sleep(args.wait_minutes * 60)
                seen.clear()
                continue
        try:
            briefs = scout_campaigns(limit=args.limit, headless=args.headless, seen=seen)
        except Exception as e:
            if not args.loop:
                raise
            log(f"[Main] Scout failed: {e}")
            briefs = []
        for number, brief in enumerate(briefs, 1):
            log(f"\n[Main] Campaign {number}/{len(briefs)} of this round")
            seen.add(campaign_id(brief))
            handle(brief, args)
        if not args.loop:
            return
        if not briefs:
            log(f"[Main] No new campaigns. Waiting {args.wait_minutes} min (Ctrl+C to stop).")
            time.sleep(args.wait_minutes * 60)
            seen.clear()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description="Content Rewards auto-clipper")
    p.add_argument("--limit", type=int, default=4, help="campaigns per round")
    p.add_argument("--loop", action="store_true", help="keep going through new campaigns until Ctrl+C")
    p.add_argument("--wait-minutes", type=int, default=60, help="pause when there is nothing new to do")
    p.add_argument("--max-clips", type=int, default=6, help="clips per campaign")
    p.add_argument("--resume", default="", help="campaign id")
    p.add_argument("--platforms", default="youtube,instagram")
    for flag in ("auto-join", "auto-publish", "auto-submit", "auto-all", "headless", "dry-run",
                 "cleanup", "allow-legacy-republish"):
        p.add_argument(f"--{flag}", action="store_true")
    for old_flag in ("force-optimize", "keep-source", "allow-geo-restricted"):
        p.add_argument(f"--{old_flag}", action="store_true", help=argparse.SUPPRESS)  # old commands keep working
    args = p.parse_args()
    if args.auto_all:
        args.auto_join = args.auto_publish = args.auto_submit = True

    try:
        if args.resume:
            cid = args.resume.strip()
            brief = read_json(WORK_DIR / cid / "campaign_brief.json", None)
            if brief is None:
                sys.exit(f"No cached brief: work/{cid}/campaign_brief.json")
            handle(brief, args)
        else:
            run(args)
    except KeyboardInterrupt:
        log("\n[Main] Stopped. Progress is saved; run the same command to continue.")


if __name__ == "__main__":
    main()
