"""Agent 4 - Whop / Content Rewards Campaign Joiner.

Standalone test:
    python -m agents.campaign_joiner --url "https://contentrewards.com/c/campaigns/..." --dry-run
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from playwright.sync_api import Frame, Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT / "browser_profile"

ALREADY_JOINED_RE = re.compile(
    r"\b(submit|joined|leave campaign|my submissions|upload clip)\b", re.I
)
JOIN_BUTTON_RE = re.compile(
    r"^(join|join campaign|join now|participate|enter campaign|start clipping|apply)$",
    re.I,
)


def _iter_frames(page: Page) -> list[Frame]:
    return [f for f in page.frames if (f.url or "").startswith("http")]


def _dump_buttons(page: Page) -> None:
    print("[Joiner][Debug] Visible buttons on page:")
    for frame in _iter_frames(page):
        try:
            texts = frame.locator("button, a[role='button']").all_inner_texts()
            cleaned = [t.strip().replace("\n", " ") for t in texts if t.strip()]
            if cleaned:
                print(f"  Frame ({frame.url[:60]}): {cleaned[:20]}")
        except Exception:
            continue


def join_campaign(
    campaign_url: str,
    profile_dir: Path = PROFILE_DIR,
    headless: bool = False,
    dry_run: bool = False,
) -> dict:
    """Campaign join karta hai. Returns status: already_joined | joined | dry_run | not_found."""
    if not (profile_dir / "Default").exists():
        raise FileNotFoundError("Saved Whop login nahi mila. Pehle `python setup_login.py` chalao.")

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
            print(f"[Joiner] Opening campaign: {campaign_url}")
            page.goto(campaign_url, wait_until="domcontentloaded", timeout=45000)
            page.wait_for_timeout(4500)

            # 0. Login check: agar Sign in / Log in button dikh raha hai toh aage mat badho
            login_re = re.compile(r"^(log\s*in|sign\s*in|sign\s*in\s*with\s*whop|continue\s*with\s*whop)$", re.I)
            for frame in _iter_frames(page):
                login_btn = frame.get_by_role("button", name=login_re)
                login_link = frame.get_by_role("link", name=login_re)
                if (login_btn.count() > 0 and login_btn.first.is_visible()) or (
                    login_link.count() > 0 and login_link.first.is_visible()
                ):
                    print("[Joiner] ContentRewards logged-out hai! Pehle `python setup_login.py` mein Tab 2 login karo.")
                    return {"status": "not_logged_in", "button": ""}

            # 1. Check agar already joined ho (Submit button visible hai)
            for frame in _iter_frames(page):
                already = frame.get_by_role("button", name=ALREADY_JOINED_RE)
                if already.count() > 0 and already.first.is_visible():
                    label = already.first.inner_text().strip()
                    print(f"[Joiner] Already joined (found '{label}').")
                    return {"status": "already_joined", "button": label}

            # 2. Join button dhundho
            for frame in _iter_frames(page):
                btn = frame.get_by_role("button", name=JOIN_BUTTON_RE)
                if btn.count() > 0 and btn.first.is_visible():
                    label = btn.first.inner_text().strip()
                    if dry_run:
                        print(f"[Joiner][DRY-RUN] Would click '{label}'")
                        return {"status": "dry_run", "button": label}

                    print(f"[Joiner] Clicking '{label}'...")
                    btn.first.click()
                    page.wait_for_timeout(3000)

                    # Agar terms/confirmation modal khule toh Confirm/Accept click karo
                    confirm = frame.get_by_role(
                        "button", name=re.compile(r"(confirm|accept|agree|continue|join)", re.I)
                    )
                    if confirm.count() > 0 and confirm.last.is_visible():
                        confirm.last.click()
                        page.wait_for_timeout(3000)

                    print("[Joiner] Campaign joined successfully.")
                    return {"status": "joined", "button": label}

            _dump_buttons(page)
            return {"status": "not_found", "button": ""}
        finally:
            context.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Join a Whop Content Rewards campaign.")
    parser.add_argument("--url", required=True, help="Campaign URL")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Detect button without clicking")
    args = parser.parse_args()
    print(join_campaign(args.url, headless=args.headless, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
