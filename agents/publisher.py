"""Agent 5 - Multi-Platform Publisher (YouTube Shorts + Instagram Reels).

Uses a dedicated Playwright `social_profile/` (run `--login` once to sign in to YouTube & Instagram).
Standalone login:
    python -m agents.publisher --login
Standalone publish:
    python -m agents.publisher --pack "output/<slug>/submission_pack.json" --platforms youtube,instagram --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from playwright.sync_api import BrowserContext, Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SOCIAL_PROFILE_DIR = ROOT / "social_profile"


def setup_social_login(profile_dir: Path = SOCIAL_PROFILE_DIR) -> None:
    """YouTube Studio aur Instagram login ek baar save karne ke liye."""
    profile_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            str(profile_dir),
            headless=False,
            no_viewport=True,
            ignore_default_args=["--enable-automation"],
            args=["--disable-blink-features=AutomationControlled", "--start-maximized"],
        )
        p1 = context.pages[0] if context.pages else context.new_page()
        p1.goto("https://studio.youtube.com", wait_until="domcontentloaded")
        p2 = context.new_page()
        p2.goto("https://www.instagram.com/", wait_until="domcontentloaded")

        input("\nDono tabs mein YouTube aur Instagram login kar lo, phir YAHAN Enter dabao...")
        context.close()
    print(f"[Publisher] Social login saved to {profile_dir}")


def _resolve_target_platforms(pack: dict, requested: list[str] | None) -> list[str]:
    """Campaign rules aur user preference ka intersection nikalta hai."""
    accepted = [p.lower() for p in (pack.get("accepted_platforms") or [])]
    wanted = [p.strip().lower() for p in (requested or ["youtube", "instagram"]) if p.strip()]

    targets: list[str] = []
    for plat in wanted:
        if plat == "youtube":
            if not accepted or pack.get("allows_youtube_shorts", True) or any("youtube" in a for a in accepted):
                targets.append("youtube")
        elif plat == "instagram":
            if not accepted or pack.get("allows_instagram_reels", True) or any("instagram" in a for a in accepted):
                targets.append("instagram")
    return targets


def _upload_youtube_short(
    context: BrowserContext,
    video_path: Path,
    title: str,
    description: str,
    dry_run: bool = False,
) -> str:
    """YouTube Studio mein Short upload karke public URL return karta hai."""
    page = context.new_page()
    try:
        # Direct upload shortcut: Studio khol kar seedha upload dialog open karta hai
        page.goto("https://www.youtube.com/upload", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(5000)

        current_url = page.url.lower()
        if "accounts.google.com" in current_url or "signin" in current_url:
            raise RuntimeError(
                f"YouTube logged-out hai (landed on {page.url}). Pehle `python -m agents.publisher --login` chalao."
            )

        file_input = page.locator("input[type='file']")

        # Fallback: agar upload dialog auto-open nahi hua toh Create/Upload button click karo
        if file_input.count() == 0:
            upload_btn = page.locator(
                "#upload-icon, #create-icon, ytcp-button#create-icon, button[aria-label='Create'], button:has-text('Create')"
            )
            if upload_btn.count() == 0:
                raise RuntimeError(
                    f"Upload/Create button nahi mila (URL: {page.url} | Title: {page.title()}). "
                    "Check karo YouTube channel bana hua hai aur Welcome popup band hai."
                )
            upload_btn.first.click(timeout=15000)
            page.wait_for_timeout(1200)

            menu_upload = page.locator("tp-yt-paper-item#text-item-0, tp-yt-paper-item:has-text('Upload videos')")
            if menu_upload.count() > 0 and menu_upload.first.is_visible():
                menu_upload.first.click(timeout=15000)
                page.wait_for_timeout(1500)

        # File select
        file_input.first.set_input_files(str(video_path.resolve()))
        page.wait_for_timeout(5000)

        # Title & Description fill
        textboxes = page.locator("div#textbox[contenteditable='true']")
        textboxes.nth(0).wait_for(state="visible", timeout=20000)
        textboxes.nth(0).click()
        page.keyboard.press("Control+A")
        page.keyboard.type(title[:95], delay=15)

        if textboxes.count() > 1:
            textboxes.nth(1).click()
            page.keyboard.press("Control+A")
            page.keyboard.type(description[:4500], delay=5)

        # Made for kids = No
        not_for_kids = page.locator("tp-yt-paper-radio-button[name='VIDEO_MADE_FOR_KIDS_NOT_MFK']")
        if not_for_kids.count() > 0:
            not_for_kids.first.click()

        # Draft video URL yahin side panel mein mil jata hai
        link_el = page.locator("a.style-scope.ytcp-video-info[href*='youtu'], a[href*='youtu.be']")
        video_url = ""
        if link_el.count() > 0:
            video_url = (link_el.first.get_attribute("href") or "").strip()

        # Next -> Next -> Next -> Visibility
        for _ in range(3):
            page.locator("#next-button").click(timeout=15000)
            page.wait_for_timeout(1200)

        # Public select karo
        page.locator("tp-yt-paper-radio-button[name='PUBLIC']").click(timeout=15000)
        page.wait_for_timeout(1000)

        if dry_run:
            print(f"[Publisher][YT][DRY-RUN] Ready to publish: {video_url or title}")
            return video_url or "DRY_RUN_YOUTUBE_URL"

        page.locator("#done-button").click(timeout=15000)
        page.wait_for_timeout(5000)

        if not video_url:
            share_link = page.locator("a[href*='youtu.be'], a[href*='youtube.com/shorts']")
            if share_link.count() > 0:
                video_url = (share_link.first.get_attribute("href") or "").strip()

        print(f"[Publisher][YT] Published -> {video_url}")
        return video_url
    finally:
        page.close()


def _upload_instagram_reel(
    context: BrowserContext,
    video_path: Path,
    caption: str,
    dry_run: bool = False,
) -> str:
    """Instagram Web pe Reel upload karke latest profile Reel URL return karta hai."""
    page = context.new_page()
    try:
        page.goto("https://www.instagram.com/", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(4000)

        # Sidebar Create button
        page.locator("svg[aria-label='New post'], a:has-text('Create'), span:has-text('Create')").first.click(timeout=20000)
        page.wait_for_timeout(1500)

        # File input
        page.locator("input[type='file']").first.set_input_files(str(video_path.resolve()))
        page.wait_for_timeout(4000)

        # "Video posts are now shared as reels" popup dismiss if present
        ok_btn = page.get_by_role("button", name=re.compile(r"^ok$", re.I))
        if ok_btn.count() > 0 and ok_btn.first.is_visible():
            ok_btn.first.click()
            page.wait_for_timeout(1000)

        # Next (Crop) -> Next (Cover/Trim)
        for _ in range(2):
            page.get_by_role("button", name=re.compile(r"^next$", re.I)).first.click(timeout=20000)
            page.wait_for_timeout(2000)

        # Caption box
        caption_box = page.locator("div[aria-label='Write a caption...'], div[role='textbox']").first
        caption_box.click(timeout=15000)
        page.keyboard.type(caption[:2100], delay=10)
        page.wait_for_timeout(1000)

        if dry_run:
            print(f"[Publisher][IG][DRY-RUN] Ready to share Reel: {video_path.name}")
            return "DRY_RUN_INSTAGRAM_URL"

        page.get_by_role("button", name=re.compile(r"^share$", re.I)).first.click(timeout=20000)
        # Upload confirmation ka wait karo (max 90s)
        page.get_by_text(re.compile(r"your reel has been shared|post shared", re.I)).wait_for(timeout=90000)
        page.wait_for_timeout(3000)

        # Profile ke Reels tab se newest Reel URL uthao
        profile_link = page.locator("a[href^='/'][role='link']:has(span:text-is('Profile'))")
        reel_url = ""
        if profile_link.count() > 0:
            profile_href = profile_link.first.get_attribute("href")
            if profile_href:
                page.goto(f"https://www.instagram.com{profile_href.rstrip('/')}/reels/", wait_until="domcontentloaded")
                page.wait_for_timeout(4000)
                first_reel = page.locator("a[href*='/reel/']").first
                if first_reel.count() > 0:
                    href = first_reel.get_attribute("href") or ""
                    reel_url = f"https://www.instagram.com{href}" if href.startswith("/") else href

        print(f"[Publisher][IG] Published -> {reel_url}")
        return reel_url
    finally:
        page.close()


def publish_campaign_clips(
    pack_path: Path,
    requested_platforms: list[str] | None = None,
    profile_dir: Path = SOCIAL_PROFILE_DIR,
    headless: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    """Submission pack ke saare clips target platforms par upload karke URLs save karta hai."""
    if not (profile_dir / "Default").exists():
        raise FileNotFoundError(
            "Social login nahi mila. Pehle `python -m agents.publisher --login` chalao."
        )

    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    targets = _resolve_target_platforms(pack, requested_platforms)
    if not targets:
        print("[Publisher] Koi matching upload platform nahi mila.")
        return []

    clips = pack.get("clips") or []
    # submission_pack uses "generated_shorts", but support both
    if not clips:
        clips = pack.get("generated_shorts") or []
    published_records: list[dict] = []

    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            str(profile_dir),
            headless=headless,
            viewport={"width": 1280, "height": 900},
            ignore_default_args=["--enable-automation"],
            args=["--disable-blink-features=AutomationControlled"],
        )
        try:
            for clip in clips:
                video_file = Path(clip["file"])
                if not video_file.exists():
                    print(f"[Publisher] Missing video file, skipping: {video_file}")
                    continue

                title = clip.get("title") or video_file.stem
                desc = clip.get("description") or title
                urls_by_platform: dict[str, str] = {}

                if "youtube" in targets:
                    try:
                        urls_by_platform["youtube"] = _upload_youtube_short(
                            context, video_file, title, desc, dry_run=dry_run
                        )
                    except Exception as e:
                        print(f"[Publisher][YT] Upload failed for {video_file.name}: {e}")

                if "instagram" in targets:
                    try:
                        urls_by_platform["instagram"] = _upload_instagram_reel(
                            context, video_file, f"{title}\n\n{desc}", dry_run=dry_run
                        )
                    except Exception as e:
                        print(f"[Publisher][IG] Upload failed for {video_file.name}: {e}")

                published_records.append(
                    {
                        "file": str(video_file),
                        "title": title,
                        "urls": urls_by_platform,
                    }
                )
                time.sleep(3)
        finally:
            context.close()

    out_path = pack_path.parent / "published_clips.json"
    out_path.write_text(json.dumps(published_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Publisher] Saved published URLs -> {out_path}")
    return published_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload rendered clips to YouTube / Instagram.")
    parser.add_argument("--login", action="store_true", help="Save YouTube + Instagram login once")
    parser.add_argument("--pack", type=Path, help="Path to submission_pack.json")
    parser.add_argument("--platforms", default="youtube,instagram")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.login:
        setup_social_login()
        return

    if not args.pack or not args.pack.exists():
        raise SystemExit("--pack path required hai (ya pehle --login chalao).")

    platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    publish_campaign_clips(args.pack, requested_platforms=platforms, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
