"""Agent 6 - Whop / Content Rewards Clip Submitter.

Standalone test:
    python -m agents.campaign_submitter --url "https://contentrewards.com/c/campaigns/..." --published "output/<slug>/published_clips.json" --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from playwright.sync_api import Frame, Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT / "browser_profile"

OPEN_SUBMIT_RE = re.compile(
    r"(submit|submit clip|submit post|submit video|add submission|upload clip)", re.I
)
FINAL_SUBMIT_RE = re.compile(
    r"^(submit|submit clip|submit post|confirm|send|done)$", re.I
)


def _iter_frames(page: Page) -> list[Frame]:
    return [f for f in page.frames if (f.url or "").startswith("http")]


def _submit_single_url(
    page: Page,
    campaign_url: str,
    platform: str,
    post_url: str,
    dry_run: bool = False,
) -> bool:
    page.goto(campaign_url, wait_until="domcontentloaded", timeout=45000)
    page.wait_for_timeout(4500)

    target_frame: Frame | None = None
    for frame in _iter_frames(page):
        btn = frame.get_by_role("button", name=OPEN_SUBMIT_RE)
        if btn.count() > 0 and btn.first.is_visible():
            print(f"[Submitter] Opening submission form ('{btn.first.inner_text().strip()}')...")
            btn.first.click()
            target_frame = frame
            page.wait_for_timeout(2500)
            break

    if target_frame is None:
        print("[Submitter] Submit button nahi mila. Visible buttons:")
        for frame in _iter_frames(page):
            try:
                btns = [t.strip().replace("\n", " ") for t in frame.locator("button").all_inner_texts() if t.strip()]
                if btns:
                    print(f"  Frame ({frame.url[:60]}): {btns[:20]}")
            except Exception:
                pass
        return False

    # Agar modal mein platform selector (YouTube / Instagram) ho toh click karo
    plat_btn = target_frame.get_by_role("button", name=re.compile(platform, re.I))
    if plat_btn.count() > 0 and plat_btn.first.is_visible():
        plat_btn.first.click()
        page.wait_for_timeout(1000)

    # URL input field dhundho
    url_input = target_frame.locator(
        "input[type='url'], input[placeholder*='http' i], input[placeholder*='link' i], input[placeholder*='url' i], input[type='text']"
    )
    if url_input.count() == 0:
        print("[Submitter] URL input field nahi mila.")
        return False

    url_input.first.click()
    url_input.first.fill(post_url)
    page.wait_for_timeout(1000)

    if dry_run:
        print(f"[Submitter][DRY-RUN] Filled ({platform}): {post_url}")
        return True

    confirm_btn = target_frame.get_by_role("button", name=FINAL_SUBMIT_RE)
    if confirm_btn.count() == 0:
        print("[Submitter] Final Submit button nahi mila.")
        return False

    confirm_btn.last.click()
    page.wait_for_timeout(4000)
    print(f"[Submitter] Submitted ({platform}) -> {post_url}")
    return True


def submit_published_clips(
    campaign_url: str,
    published_path: Path,
    profile_dir: Path = PROFILE_DIR,
    headless: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    if not (profile_dir / "Default").exists():
        raise FileNotFoundError("Saved Whop login nahi mila. Pehle `python setup_login.py` chalao.")

    records = json.loads(published_path.read_text(encoding="utf-8"))
    log_path = published_path.parent / "submitted_urls.json"
    already_submitted: set[str] = set()
    if log_path.exists():
        already_submitted = set(json.loads(log_path.read_text(encoding="utf-8")))

    results: list[dict] = []

    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            str(profile_dir),
            channel="chrome",
            headless=headless,
            viewport={"width": 1280, "height": 900},
            ignore_default_args=["--enable-automation"],
            args=["--disable-blink-features=AutomationControlled"],
        )
        try:
            page = context.pages[0] if context.pages else context.new_page()
            for rec in records:
                for platform, post_url in (rec.get("urls") or {}).items():
                    if not post_url or post_url in already_submitted:
                        continue
                    if post_url.startswith("DRY_RUN_"):
                        if not dry_run:
                            continue
                        post_url = (
                            "https://youtube.com/shorts/DRY_RUN_TEST"
                            if platform == "youtube"
                            else "https://www.instagram.com/reel/DRY_RUN_TEST/"
                        )
                    ok = _submit_single_url(page, campaign_url, platform, post_url, dry_run=dry_run)
                    results.append({"platform": platform, "url": post_url, "submitted": ok})
                    if ok and not dry_run:
                        already_submitted.add(post_url)
                        log_path.write_text(
                            json.dumps(sorted(already_submitted), indent=2), encoding="utf-8"
                        )
        finally:
            context.close()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit published clip links to Whop campaign.")
    parser.add_argument("--url", required=True, help="Campaign URL")
    parser.add_argument("--published", type=Path, required=True, help="Path to published_clips.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(submit_published_clips(args.url, args.published, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
