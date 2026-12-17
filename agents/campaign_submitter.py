"""Agent 6 - Whop / Content Rewards Clip Submitter.

Standalone test:
    python -m agents.campaign_submitter --url "https://contentrewards.com/c/campaigns/..." --published "output/<slug>/published_clips.json" --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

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


def _normalize_submit_url(url: str) -> str:
    """Query tracking params (?igsh=, ?si=) hata kar canonical URL key banata hai (ID case-sensitive)."""
    raw = (url or "").strip()
    if not raw or raw.startswith("dry-run://"):
        return ""
    if "://" not in raw:
        raw = f"https://{raw}"

    parsed = urlsplit(raw)
    host = parsed.netloc.lower().removeprefix("www.").removeprefix("m.")
    path = parsed.path.rstrip("/")

    if host == "youtu.be" and path.lstrip("/"):
        vid = path.lstrip("/").split("/")[0]
        return f"https://youtube.com/shorts/{vid}"

    if host == "youtube.com":
        parts = [p for p in path.split("/") if p]
        if len(parts) >= 2 and parts[0] == "shorts":
            return f"https://youtube.com/shorts/{parts[1]}"
        if path == "/watch":
            vid = (parse_qs(parsed.query).get("v") or [""])[0]
            if vid:
                return f"https://youtube.com/shorts/{vid}"

    return f"https://{host}{path}"


def _ledger_path_for(published_path: Path) -> Path:
    return published_path.parent / "submitted_urls.json"


def _load_submitted_ledger(ledger_path: Path, campaign_url: str) -> dict:
    if ledger_path.exists():
        try:
            data = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("submitted"), dict):
                return data
        except Exception:
            pass
    return {"campaign_url": campaign_url, "submitted": {}}


def _record_submitted_url(
    ledger_path: Path,
    ledger: dict,
    url: str,
    platform: str,
    clip_file: str = "",
    note: str = "submitted",
) -> None:
    """Har single link submit hote hi turant disk par persist karta hai."""
    norm = _normalize_submit_url(url)
    if not norm:
        return
    ledger.setdefault("submitted", {})[norm] = {
        "raw_url": url.strip(),
        "platform": platform,
        "clip_file": Path(clip_file).name if clip_file else "",
        "status": note,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")


def _collect_pending_links(published_path: Path, ledger: dict) -> tuple[list[dict], list[dict]]:
    """published_clips.json se pending aur already-submitted links alag-alag nikalta hai."""
    raw = json.loads(published_path.read_text(encoding="utf-8"))
    records = raw.get("clips", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])

    submitted_map = ledger.get("submitted") or {}
    pending: list[dict] = []
    skipped: list[dict] = []
    seen_in_batch: set[str] = set()

    for rec in records:
        clip_file = str(rec.get("file") or "")
        urls = rec.get("urls") or {}
        for platform, url in urls.items():
            norm = _normalize_submit_url(str(url or ""))
            if not norm or norm in seen_in_batch:
                continue
            seen_in_batch.add(norm)

            item = {"platform": platform, "url": str(url).strip(), "norm": norm, "clip_file": clip_file}
            if norm in submitted_map:
                skipped.append(item)
            else:
                pending.append(item)

    return pending, skipped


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

    error_re = re.compile(r"already (been )?submitted|duplicate|invalid (link|url)|failed to submit|not eligible|something went wrong")
    success_re = re.compile(r"submitted successfully|submission received|pending review|under review|clip submitted")

    def body_text() -> str:
        return " ".join(target_frame.locator("body").inner_text().lower().split())

    # The page may already contain these words (rules, past submissions): only NEW ones count.
    before = body_text()
    errors_before = len(list(error_re.finditer(before)))
    success_before = len(list(success_re.finditer(before)))
    confirm_btn.last.click()
    accepted = False
    for _ in range(15):
        page.wait_for_timeout(1000)
        text = body_text()
        errors = [m.group(0) for m in error_re.finditer(text)]
        if len(errors) > errors_before:
            found = errors[-1]
            raise RuntimeError("duplicate: already submitted" if "submitted" in found or found == "duplicate"
                               else f"Content Rewards rejected it: {found}")
        if len(list(success_re.finditer(text))) > success_before or not url_input.first.is_visible():
            accepted = True
            break
    if not accepted:
        shot = ROOT / "work" / "submit_unconfirmed.png"
        shot.parent.mkdir(exist_ok=True)
        page.screenshot(path=str(shot))
        raise RuntimeError(f"No confirmation from Content Rewards (see {shot}); will retry next run.")
    print(f"[Submitter] Submitted ({platform}) -> {post_url}")
    return True


def submit_published_clips(
    campaign_url: str,
    published_path: Path,
    profile_dir: Path = PROFILE_DIR,
    headless: bool = False,
    dry_run: bool = False,
) -> dict:
    if not (profile_dir / "Default").exists():
        raise FileNotFoundError("Saved Whop login nahi mila. Pehle `python setup_login.py` chalao.")

    published_path = Path(published_path)
    ledger_path = _ledger_path_for(published_path)
    ledger = _load_submitted_ledger(ledger_path, campaign_url)

    pending, skipped = _collect_pending_links(published_path, ledger)

    for s in skipped:
        print(f"[Submitter][SKIP] Already submitted ({s['platform']}): {s['url']}")

    if not pending:
        print(f"[Submitter] Koi naya link pending nahi hai ({len(skipped)} skipped). Browser launch skipped.")
        return {"submitted": 0, "skipped": len(skipped), "failed": 0}

    print(f"[Submitter] {len(pending)} new link(s) to submit, {len(skipped)} already-submitted skipped.")

    submitted_count = 0
    failed_count = 0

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
            for item in pending:
                url = item["url"]
                platform = item["platform"]
                clip_file = item["clip_file"]
                try:
                    post_url = url
                    if post_url.startswith("DRY_RUN_"):
                        if not dry_run:
                            continue
                        post_url = (
                            "https://youtube.com/shorts/DRY_RUN_TEST"
                            if platform == "youtube"
                            else "https://www.instagram.com/reel/DRY_RUN_TEST/"
                        )
                    # --- Yahan tumhara existing Whop/CR modal fill & submit code rahega ---
                    # Example: _submit_single_link(page, url, dry_run=dry_run)
                    ok = _submit_single_url(page, campaign_url, platform, post_url, dry_run=dry_run)

                    if not ok:
                        raise RuntimeError("Submission returned False")

                    if not dry_run:
                        _record_submitted_url(ledger_path, ledger, url, platform, clip_file)
                        print(f"[Submitter] Recorded in ledger ({platform}): {url}")
                    submitted_count += 1

                except Exception as e:
                    err_low = str(e).lower()
                    # Agar CR khud bole ki link pehle se submitted hai, toh ledger mein mark karke aage badho
                    if any(k in err_low for k in ("already submitted", "already exists", "duplicate")):
                        if not dry_run:
                            _record_submitted_url(ledger_path, ledger, url, platform, clip_file, note="already_on_platform")
                        print(f"[Submitter][SKIP] Platform confirmed duplicate ({platform}): {url}")
                        skipped.append(item)
                    else:
                        failed_count += 1
                        print(f"[Submitter][FAIL] ({platform}) {url}: {e}")
        finally:
            context.close()

    return {"submitted": submitted_count, "skipped": len(skipped), "failed": failed_count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit published clip links to Whop campaign.")
    parser.add_argument("--url", required=True, help="Campaign URL")
    parser.add_argument("--published", type=Path, required=True, help="Path to published_clips.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(submit_published_clips(args.url, args.published, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
