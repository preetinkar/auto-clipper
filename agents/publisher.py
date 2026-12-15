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


def _wait_for_youtube_upload_and_processing(page: Page, timeout_sec: int = 360) -> None:
    """Tab tak wait karta hai jab tak YouTube upload, processing, aur checks complete na ho jayein."""
    progress_loc = page.locator(
        "ytcp-video-upload-progress span.progress-label, span.progress-label.style-scope.ytcp-video-upload-progress"
    )
    deadline = time.time() + timeout_sec
    last_status = ""
    sd_checks_done_since: float | None = None

    while time.time() < deadline:
        status = ""
        try:
            if progress_loc.count() > 0:
                status = (progress_loc.first.inner_text() or "").strip().replace("\n", " ")
        except Exception:
            pass

        if status and status != last_status:
            print(f"[Publisher][YT] Progress: {status}")
            last_status = status

        low = status.lower()
        still_uploading = "uploading" in low or "upload will" in low
        still_checking = "checking" in low or "checks running" in low
        still_processing = "processing" in low and "finished processing" not in low

        # Case 1: Upload + Processing + Checks sab 100% done
        if status and not still_uploading and not still_checking and not still_processing:
            if any(
                k in low
                for k in ("checks complete", "no issues found", "finished processing", "upload complete")
            ):
                print("[Publisher][YT] Upload & processing fully complete.")
                return

        # Case 2: Upload 100% done + Checks complete, sirf HD processing background mein atak rahi ho (>90s)
        if not still_uploading and ("checks complete" in low or "no issues found" in low):
            if sd_checks_done_since is None:
                sd_checks_done_since = time.time()
            elif time.time() - sd_checks_done_since >= 90:
                print("[Publisher][YT] Upload + SD + Checks complete (HD finishes server-side). Proceeding.")
                return

        page.wait_for_timeout(3000)

    raise TimeoutError(f"YouTube upload/processing {timeout_sec}s mein complete nahi hua. Last status: '{last_status}'")


YT_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:youtu\.be/|youtube\.com/shorts/|youtube\.com/watch\?v=)[A-Za-z0-9_-]{11}"
)


def _extract_youtube_url(page: Page) -> str:
    """Upload dialog ya publish share modal se live YouTube/Shorts URL nikalta hai."""
    selectors = [
        "#share-url",
        "a[href*='youtube.com/shorts/']",
        "a[href*='youtu.be/']",
        "span.video-url-fadeable a",
        "ytcp-video-info a[href*='youtu']",
    ]
    for sel in selectors:
        loc = page.locator(sel)
        count = min(loc.count(), 5)
        for i in range(count):
            el = loc.nth(i)
            for attr in ("href", "value"):
                val = (el.get_attribute(attr) or "").strip()
                m = YT_URL_RE.search(val)
                if m:
                    return m.group(0)
            try:
                txt = (el.inner_text() or "").strip()
                m = YT_URL_RE.search(txt)
                if m:
                    return m.group(0)
            except Exception:
                pass

    # Regex fallback: poore page HTML/text se video link uthao
    try:
        body_text = page.locator("body").inner_text(timeout=3000)
        m = YT_URL_RE.search(body_text)
        if m:
            return m.group(0)
    except Exception:
        pass
    return ""


def _upload_youtube_short(
    context: BrowserContext,
    video_path: Path,
    title: str,
    description: str,
    dry_run: bool = False,
) -> str:
    """YouTube Studio mein Short upload karta hai aur full processing + publish confirm hone par hi tab close karta hai."""
    page = context.new_page()
    try:
        page.goto("https://www.youtube.com/upload", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(5000)

        current_url = page.url.lower()
        if "accounts.google.com" in current_url or "signin" in current_url:
            raise RuntimeError(
                f"YouTube logged-out hai (landed on {page.url}). Pehle `python -m agents.publisher --login` chalao."
            )

        file_input = page.locator("input[type='file']")
        if file_input.count() == 0:
            upload_btn = page.locator(
                "#upload-icon, #create-icon, ytcp-button#create-icon, button[aria-label='Create'], button:has-text('Create')"
            )
            if upload_btn.count() == 0:
                raise RuntimeError(
                    f"Upload/Create button nahi mila (URL: {page.url} | Title: {page.title()})."
                )
            upload_btn.first.click(timeout=15000)
            page.wait_for_timeout(1200)

            menu_upload = page.locator("tp-yt-paper-item#text-item-0, tp-yt-paper-item:has-text('Upload videos')")
            if menu_upload.count() > 0 and menu_upload.first.is_visible():
                menu_upload.first.click(timeout=15000)
                page.wait_for_timeout(1500)

        # 1. File select
        file_input.first.set_input_files(str(video_path.resolve()))
        page.wait_for_timeout(4000)

        # 2. Title & Description fill
        textboxes = page.locator("div#textbox[contenteditable='true']")
        textboxes.nth(0).wait_for(state="visible", timeout=25000)
        textboxes.nth(0).click()
        page.keyboard.press("Control+A")
        page.keyboard.type(title[:95], delay=15)

        if textboxes.count() > 1:
            textboxes.nth(1).click()
            page.keyboard.press("Control+A")
            page.keyboard.type(description[:4500], delay=5)

        # 3. Made for kids = No
        not_for_kids = page.locator("tp-yt-paper-radio-button[name='VIDEO_MADE_FOR_KIDS_NOT_MFK']")
        if not_for_kids.count() > 0:
            not_for_kids.first.click()

        video_url = _extract_youtube_url(page)

        # 4. Next -> Next -> Next -> Visibility
        for _ in range(3):
            page.locator("#next-button").click(timeout=15000)
            page.wait_for_timeout(1200)

        # 5. Public select karo
        page.locator("tp-yt-paper-radio-button[name='PUBLIC']").click(timeout=15000)
        page.wait_for_timeout(1000)

        if dry_run:
            print(f"[Publisher][YT][DRY-RUN] Form verified (not clicking Publish): {video_url or title}")
            return video_url or "DRY_RUN_YOUTUBE_URL"

        # 6. Publish click karne se PEHLE full upload + processing + checks complete hone do
        print(f"[Publisher][YT] Waiting for full upload & processing: {video_path.name}...")
        _wait_for_youtube_upload_and_processing(page, timeout_sec=360)

        # 7. Publish click karo aur reliable confirmation ka wait karo
        done_btn = page.locator("#done-button")
        done_btn.wait_for(state="visible", timeout=15000)
        done_btn.click()

        print("[Publisher][YT] Publish clicked, confirming publish & capturing URL...")
        deadline = time.time() + 60.0
        confirmed = False

        while time.time() < deadline:
            if not video_url:
                video_url = _extract_youtube_url(page)

            # Check A: Share URL ya visible close/published text dikh gaya
            share_visible = page.locator(
                "#share-url, a[href*='youtube.com/shorts/'], a[href*='youtu.be/']"
            )
            published_text = page.get_by_text(
                re.compile(r"video published|short published|share a link", re.I)
            )
            if (published_text.count() > 0 and published_text.first.is_visible()) or (
                share_visible.count() > 0 and share_visible.first.is_visible() and not done_btn.is_visible()
            ):
                confirmed = True
                break

            # Check B: Publish button + upload modal band ho gaya (publish complete)
            if not done_btn.is_visible():
                page.wait_for_timeout(2000)
                if not video_url:
                    video_url = _extract_youtube_url(page)
                confirmed = True
                break

            page.wait_for_timeout(1500)

        if not video_url:
            video_url = _extract_youtube_url(page)

        # Last-resort fallback: agar Studio direct content list pe aa gaya ho toh newest video ka ID uthao
        if not video_url:
            first_row_link = page.locator("a#video-title[href*='/video/']").first
            if first_row_link.count() > 0:
                href = first_row_link.get_attribute("href") or ""
                m_id = re.search(r"/video/([A-Za-z0-9_-]{11})", href)
                if m_id:
                    video_url = f"https://youtube.com/shorts/{m_id.group(1)}"

        if not confirmed and not video_url:
            raise TimeoutError("YouTube publish confirmation aur URL dono nahi mile.")

        print(f"[Publisher][YT] Confirmed Published -> {video_url}")
        return video_url
    finally:
        page.close()


def _upload_instagram_reel(
    context: BrowserContext,
    video_path: Path,
    caption: str,
    dry_run: bool = False,
) -> str:
    """Instagram Web pe Reel upload karta hai aur full share/processing complete hone par hi tab close karta hai."""
    page = context.new_page()
    try:
        page.goto("https://www.instagram.com/", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(4000)

        if "accounts/login" in page.url.lower():
            raise RuntimeError(
                "Instagram logged-out hai. Pehle `python -m agents.publisher --login` chalao."
            )

        # Sidebar Create button
        page.locator("svg[aria-label='New post'], a:has-text('Create'), span:has-text('Create')").first.click(timeout=20000)
        page.wait_for_timeout(1500)

        # File select
        page.locator("input[type='file']").first.set_input_files(str(video_path.resolve()))
        page.wait_for_timeout(3000)

        # "Video posts are now shared as reels" popup dismiss if present
        ok_btn = page.get_by_role("button", name=re.compile(r"^ok$", re.I))
        if ok_btn.count() > 0 and ok_btn.first.is_visible():
            ok_btn.first.click()
            page.wait_for_timeout(1000)

        # Video preview load hone aur Next button ready hone ka wait karo
        next_btn = page.get_by_role("button", name=re.compile(r"^next$", re.I)).first
        next_btn.wait_for(state="visible", timeout=60000)
        next_btn.click()
        page.wait_for_timeout(2000)

        # Second Next (Cover/Trim)
        next_btn = page.get_by_role("button", name=re.compile(r"^next$", re.I)).first
        next_btn.wait_for(state="visible", timeout=30000)
        next_btn.click()
        page.wait_for_timeout(2000)

        # Caption box
        caption_box = page.locator("div[aria-label='Write a caption...'], div[role='textbox']").first
        caption_box.wait_for(state="visible", timeout=20000)
        caption_box.click()
        page.keyboard.type(caption[:2100], delay=10)
        page.wait_for_timeout(1000)

        if dry_run:
            print(f"[Publisher][IG][DRY-RUN] Form verified (not clicking Share): {video_path.name}")
            return "DRY_RUN_INSTAGRAM_URL"

        # Share click karo
        share_btn = page.get_by_role("button", name=re.compile(r"^share$", re.I)).first
        share_btn.click(timeout=20000)
        print(f"[Publisher][IG] Uploading & processing Reel: {video_path.name} (waiting up to 5 min)...")

        # Full upload + IG server processing complete hone tak poll karo
        done_text = page.get_by_text(
            re.compile(r"your reel has been shared|reel shared|your post has been shared|post shared", re.I)
        )
        done_icon = page.locator("img[alt*='checkmark' i], svg[aria-label*='checkmark' i]")
        sharing_heading = page.get_by_text(re.compile(r"^sharing$", re.I))

        deadline = time.time() + 300.0
        confirmed = False
        while time.time() < deadline:
            if (done_text.count() > 0 and done_text.first.is_visible()) or (
                done_icon.count() > 0 and done_icon.first.is_visible()
            ):
                confirmed = True
                break
            if sharing_heading.count() > 0 and sharing_heading.first.is_visible():
                print("[Publisher][IG] Still uploading/processing on Instagram...")
            page.wait_for_timeout(4000)

        if not confirmed:
            raise TimeoutError(
                f"Instagram Reel upload confirmation 300s mein nahi aaya ({video_path.name})."
            )

        print("[Publisher][IG] Reel upload & processing confirmed! Settling before fetching URL...")
        page.wait_for_timeout(5000)

        # Close share modal if close button is visible
        close_modal = page.locator("svg[aria-label='Close']")
        if close_modal.count() > 0 and close_modal.first.is_visible():
            close_modal.first.click()
            page.wait_for_timeout(1500)

        # Profile ke Reels tab se newest Reel URL uthao
        profile_link = page.locator("a[href^='/'][role='link']:has(span:text-is('Profile'))")
        reel_url = ""
        if profile_link.count() > 0:
            profile_href = profile_link.first.get_attribute("href")
            if profile_href:
                page.goto(f"https://www.instagram.com{profile_href.rstrip('/')}/reels/", wait_until="domcontentloaded")
                page.wait_for_timeout(5000)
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
