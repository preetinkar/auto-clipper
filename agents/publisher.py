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


def _inspect_and_clear_yt_blocker(page: Page, target_box, timeout_sec: float = 12.0) -> None:
    """YouTube overlays dismiss karta hai; agar daily limit / verify popup ho toh exact text + screenshot deta hai."""
    dismiss_re = re.compile(r"^(got it|dismiss|not now|skip|ok|continue|close)$", re.I)
    debug_png = Path(__file__).resolve().parent.parent / "work" / "yt_blocker_debug.png"
    deadline = time.time() + timeout_sec
    top_el = "unknown"

    while time.time() < deadline:
        # 1. Hard YouTube account/upload blockers detect karo
        body_low = " ".join((page.locator("body").inner_text(timeout=3000) or "").split()).lower()
        for hard_err in ("daily upload limit", "reached the limit", "verify your account", "verify your phone"):
            if hard_err in body_low:
                debug_png.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(debug_png))
                raise RuntimeError(
                    f"YouTube ne upload block kiya ('{hard_err}'). Screenshot check karo -> {debug_png}"
                )

        # 2. Visible popup/tooltip buttons dismiss karo
        popups = page.locator(
            "tp-yt-paper-dialog[aria-hidden='false'], "
            "ytcp-feature-discovery-dialog, "
            "ytcp-confirmation-dialog, "
            "ytcp-dialog:not(#dialog), "
            "tp-yt-iron-dropdown:not([aria-hidden='true'])"
        )
        clicked = False
        for i in range(min(popups.count(), 5)):
            dlg = popups.nth(i)
            if not dlg.is_visible():
                continue
            btn = dlg.get_by_role("button", name=dismiss_re).first
            if btn.count() > 0 and btn.is_visible():
                snippet = " ".join((dlg.inner_text() or "").split())[:120]
                print(f"[Publisher][YT] Dismissing popup: {snippet}")
                btn.click(force=True)
                page.wait_for_timeout(600)
                clicked = True
                break

        # 3. Check karo ki target_box ke exact center par abhi kaunsa element baitha hai
        top_el = target_box.evaluate("""el => {
            const r = el.getBoundingClientRect();
            const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
            if (!hit) return 'none';
            if (el === hit || el.contains(hit)) return 'CLEAR';
            return `${hit.tagName.toLowerCase()}.${(hit.className || '').toString()} | text=${(hit.innerText || '').trim().slice(0, 120)}`;
        }""")
        if top_el == "CLEAR":
            return

        if not clicked:
            page.wait_for_timeout(500)

    debug_png.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(debug_png))
    print(f"[Publisher][YT] Blocker still on top of textbox -> {top_el} (saved: {debug_png})")


def _set_yt_textbox_text(page: Page, box, text: str, multiline: bool = False) -> str:
    """YouTube contenteditable box mein safely text dalta hai — kabhi scrim par force-click karke blur nahi karta."""
    box.wait_for(state="visible", timeout=25000)
    box.scroll_into_view_if_needed()
    _inspect_and_clear_yt_blocker(page, box, timeout_sec=10.0)

    # Attempt 1: Normal click + keyboard typing
    try:
        box.click(timeout=4000)
        page.wait_for_timeout(200)
        page.keyboard.press("Control+A")
        page.keyboard.press("Backspace")
        page.wait_for_timeout(150)

        if multiline:
            lines = text.replace("\r\n", "\n").split("\n")
            for idx_line, line in enumerate(lines):
                if line:
                    page.keyboard.insert_text(line)
                    page.wait_for_timeout(100)
                if idx_line < len(lines) - 1:
                    page.keyboard.press("Enter")
                    page.wait_for_timeout(60)
        else:
            page.keyboard.insert_text(text)

        page.wait_for_timeout(400)
        actual = (box.inner_text() or "").strip()
        if actual:
            return actual
    except Exception as e:
        print(f"[Publisher][YT] Standard click blocked ({str(e)[:90]}), using JS execCommand fallback...")

    # Attempt 2: Ghost scrim bypass (JS focus + execCommand — NO force-click)
    box.evaluate(
        """(el, val) => {
            el.focus();
            const sel = window.getSelection();
            const range = document.createRange();
            range.selectNodeContents(el);
            sel.removeAllRanges();
            sel.addRange(range);
            document.execCommand('delete', false, null);
            document.execCommand('insertText', false, val);
            el.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: val }));
        }""",
        text.replace("\r\n", "\n"),
    )
    page.wait_for_timeout(500)
    return (box.inner_text() or "").strip()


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

        if dry_run:
            if "#" in description and not re.search(r"#\w+", description):
                raise RuntimeError("YouTube description mein valid hashtags missing hain.")
            print(
                f"[Publisher][YT][DRY-RUN] Quota-safe check OK (no Studio upload): "
                f"{video_path.name} | Title='{title[:50]}' | Desc={len(description)}c"
            )
            return f"dry-run://youtube/{video_path.stem}"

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

        # 2. Title & Description fill (scrim-safe + hashtag verification)
        title_box = page.locator(
            "#title-textarea div#textbox[contenteditable='true'], "
            "div#textbox[aria-label*='title' i]"
        ).first
        desc_box = page.locator(
            "#description-textarea div#textbox[contenteditable='true'], "
            "div#textbox[aria-label*='Tell viewers' i]"
        ).first

        actual_yt_title = _set_yt_textbox_text(page, title_box, title[:95], multiline=False)
        actual_yt_desc = _set_yt_textbox_text(page, desc_box, description[:4500], multiline=True)

        if "#" in description and "#" not in actual_yt_desc:
            raise RuntimeError(
                f"YouTube description box mein hashtags verify nahi hue (aborting). Box text: {actual_yt_desc[:120]!r}"
            )
        print(
            f"[Publisher][YT] Title ({len(actual_yt_title)}c) & Description "
            f"({len(actual_yt_desc)}c, hashtags OK) verified."
        )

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


def _build_instagram_caption(clip: dict, pack: dict) -> str:
    """Gemini ke dedicated Instagram caption + verified creator @mention + hashtags ready karta hai."""
    caption = (clip.get("instagram_caption") or "").strip()
    if not caption:
        title = (clip.get("title") or "").strip()
        desc = (clip.get("description") or "").strip()
        caption = f"{title}\n\n{desc}".strip() if title and title.lower() not in desc.lower()[:120] else (desc or title)

    mention = (clip.get("instagram_mention") or pack.get("instagram_handle") or "").strip()
    creator = (clip.get("creator_name") or pack.get("creator_name") or "").strip()
    if mention and mention.lower() not in caption.lower():
        caption = f"{caption}\n\nCredit: {mention}"
    elif creator and creator.lower() not in caption.lower():
        caption = f"{caption}\n\nCredit: {creator}"

    raw_tags: list[str] = []
    raw_tags.extend(pack.get("required_hashtags") or [])
    raw_tags.extend(clip.get("instagram_hashtags") or clip.get("hashtags") or [])
    if not raw_tags:
        raw_tags = ["#reels", "#clips", "#explore"]

    missing_tags: list[str] = []
    seen: set[str] = set()
    for t in raw_tags:
        tag = str(t).strip()
        if not tag:
            continue
        if not tag.startswith("#"):
            tag = f"#{tag}"
        if tag.lower() not in seen and tag.lower() not in caption.lower():
            seen.add(tag.lower())
            missing_tags.append(tag)

    if missing_tags:
        caption = f"{caption}\n\n{' '.join(missing_tags[:10])}"

    return caption[:2150].strip()


def _select_instagram_original_crop(page: Page) -> None:
    """Instagram ke default 1:1 crop ko switch karke Original (9:16 vertical) select karta hai."""
    crop_btn = page.locator(
        "button:has(svg[aria-label='Select crop']), svg[aria-label='Select crop']"
    ).first
    crop_btn.wait_for(state="visible", timeout=20000)
    crop_btn.click()
    page.wait_for_timeout(1200)

    # 'Original' ya '9:16' option select karo
    for label in ("Original", "9:16"):
        opt = page.locator(
            f"div[role='button']:has-text('{label}'), button:has-text('{label}'), span:text-is('{label}')"
        ).first
        if opt.count() > 0 and opt.is_visible():
            opt.click()
            page.wait_for_timeout(1200)
            print(f"[Publisher][IG] Crop set to '{label}' (9:16 vertical).")
            return

    raise RuntimeError("Instagram crop menu mein 'Original' / '9:16' option nahi mila (1:1 upload abort kar raha hun).")


def _fill_instagram_caption(page: Page, caption_box, caption: str) -> str:
    """Lexical caption box mein bina Escape dabaye safely caption, @mention aur hashtags fill & verify karta hai."""
    caption_box.wait_for(state="visible", timeout=20000)
    caption_box.click()
    page.wait_for_timeout(400)

    page.keyboard.press("Control+A")
    page.keyboard.press("Backspace")
    page.wait_for_timeout(250)

    lines = caption.replace("\r\n", "\n").split("\n")
    for idx, line in enumerate(lines):
        if line:
            page.keyboard.insert_text(line)
            page.wait_for_timeout(120)
        if idx < len(lines) - 1:
            page.keyboard.press("Shift+Enter")
            page.wait_for_timeout(80)

    page.wait_for_timeout(700)
    actual_text = (caption_box.inner_text() or "").strip()

    # Fallback agar insert_text Lexical box mein register na hua ho
    if "#" not in actual_text and "#" in caption:
        print("[Publisher][IG] Retrying caption via clipboard paste...")
        caption_box.click()
        page.keyboard.press("Control+A")
        page.keyboard.press("Backspace")
        page.evaluate("(txt) => navigator.clipboard.writeText(txt)", caption)
        page.keyboard.press("Control+V")
        page.wait_for_timeout(900)
        actual_text = (caption_box.inner_text() or "").strip()

    if "#" not in actual_text:
        raise RuntimeError(
            f"Instagram caption box mein hashtags verify nahi hue (aborting Share). Box text: {actual_text[:120]!r}"
        )

    expected_handles = re.findall(r"@[A-Za-z0-9._]+", caption)
    missing_handles = [h for h in expected_handles if h.lower() not in actual_text.lower()]
    if missing_handles:
        raise RuntimeError(
            f"Instagram caption box mein creator mention ({missing_handles}) verify nahi hua (aborting Share)."
        )

    print(
        f"[Publisher][IG] Caption verified ({len(actual_text)} chars) | "
        f"Mentions: {expected_handles or ['Name credit']} | Hashtags OK"
    )
    return actual_text


def _upload_instagram_reel(
    context: BrowserContext,
    video_path: Path,
    caption: str,
    dry_run: bool = False,
) -> str:
    """Instagram Web pe Reel upload karta hai aur full share/processing complete hone par hi tab close karta hai."""
    if dry_run:
        print(f"[Publisher][IG][DRY-RUN] Skipped browser upload: {video_path.name}")
        return "DRY_RUN_INSTAGRAM_URL"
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

        # Video preview load hone aur Next button ready hone ka wait karo, phir 1:1 ko Original (9:16) mein switch karo
        next_btn = page.get_by_role("button", name=re.compile(r"^next$", re.I)).first
        next_btn.wait_for(state="visible", timeout=60000)
        _select_instagram_original_crop(page)

        next_btn.click()
        page.wait_for_timeout(2000)

        # Second Next (Cover/Trim)
        next_btn = page.get_by_role("button", name=re.compile(r"^next$", re.I)).first
        next_btn.wait_for(state="visible", timeout=30000)
        next_btn.click()
        page.wait_for_timeout(2000)

        # Caption box (verified with hashtags + @mentions)
        caption_box = page.locator("div[aria-label='Write a caption...'], div[role='textbox']").first
        verified_caption = _fill_instagram_caption(page, caption_box, caption)
        page.wait_for_timeout(800)

        if dry_run:
            print(f"[Publisher][IG][DRY-RUN] Form verified (not clicking Share): {video_path.name}")
            return "DRY_RUN_INSTAGRAM_URL"

        # Safety: agar kabhi 'Discard post?' popup dikh jaye toh pehle Cancel dabao
        discard_dlg = page.locator("div[role='dialog']:has-text('Discard post')").first
        if discard_dlg.count() > 0 and discard_dlg.is_visible():
            cancel_btn = discard_dlg.get_by_role("button", name=re.compile(r"^cancel$", re.I)).first
            if cancel_btn.count() > 0 and cancel_btn.is_visible():
                cancel_btn.click()
                page.wait_for_timeout(500)

        share_btn = page.locator(
            "div[role='dialog'] div[role='button']:text-is('Share'), "
            "div[role='dialog'] button:text-is('Share')"
        ).first
        share_btn.wait_for(state="visible", timeout=20000)
        share_btn.click()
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



YT_ID_RE = re.compile(r"(?:youtu\.be/|youtube\.com/shorts/|youtube\.com/watch\?v=|/video/)([A-Za-z0-9_-]{11})")


def _extract_yt_id(url: str) -> str:
    m = YT_ID_RE.search(url or "")
    return m.group(1) if m else ""


def _type_multiline(page: Page, text: str) -> None:
    """Contenteditable box mein emojis aur line breaks cleanly paste karta hai."""
    lines = text.replace("\r\n", "\n").split("\n")
    for idx, line in enumerate(lines):
        if line:
            page.keyboard.insert_text(line)
        if idx < len(lines) - 1:
            page.keyboard.press("Enter")


def _get_recent_studio_video_ids(page: Page, max_count: int = 12) -> list[str]:
    """YouTube Studio -> Content -> Shorts tab se latest uploaded video IDs nikalta hai."""
    page.goto("https://studio.youtube.com", wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(4500)

    if "accounts.google.com" in page.url.lower() or "signin" in page.url.lower():
        raise RuntimeError("YouTube logged-out hai. Pehle `python -m agents.publisher --login` chalao.")

    # Left sidebar -> Content
    content_nav = page.locator("#menu-item-1, a[href*='/videos']").first
    content_nav.wait_for(state="visible", timeout=20000)
    content_nav.click()
    page.wait_for_timeout(3500)

    # Shorts tab pe switch karo (agar visible ho)
    shorts_tab = page.locator("#video-list-shorts-tab, tp-yt-paper-tab:has-text('Shorts')").first
    if shorts_tab.count() > 0 and shorts_tab.is_visible():
        shorts_tab.click()
        page.wait_for_timeout(3000)

    ids: list[str] = []
    links = page.locator("a[href*='/video/']")
    for i in range(min(links.count(), 60)):
        href = links.nth(i).get_attribute("href") or ""
        vid = _extract_yt_id(href)
        if vid and vid not in ids:
            ids.append(vid)
        if len(ids) >= max_count:
            break
    return ids


def _edit_youtube_video_details(
    page: Page,
    video_id: str,
    title: str,
    description: str,
    dry_run: bool = False,
) -> str:
    """Ek existing YouTube video ka Title aur Description update karke Save karta hai."""
    edit_url = f"https://studio.youtube.com/video/{video_id}/edit"
    if f"/video/{video_id}/edit" not in page.url:
        page.goto(edit_url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(3500)

    textboxes = page.locator("div#textbox[contenteditable='true']")
    textboxes.nth(0).wait_for(state="visible", timeout=20000)

    # Title update
    textboxes.nth(0).click()
    page.keyboard.press("Control+A")
    page.keyboard.press("Backspace")
    page.keyboard.insert_text(title[:95])
    page.wait_for_timeout(400)

    # Description update
    if textboxes.count() > 1:
        textboxes.nth(1).click()
        page.keyboard.press("Control+A")
        page.keyboard.press("Backspace")
        _type_multiline(page, description[:4500])
        page.wait_for_timeout(600)

    short_url = f"https://youtube.com/shorts/{video_id}"
    if dry_run:
        print(f"[Publisher][YT-Edit][DRY-RUN] Ready to save ({short_url}) -> '{title[:60]}'")
        return short_url

    save_btn = page.locator("ytcp-button#save, #save").first
    save_btn.wait_for(state="visible", timeout=15000)
    if (save_btn.get_attribute("aria-disabled") or "").lower() == "true":
        print(f"[Publisher][YT-Edit] Already up-to-date -> {short_url}")
        return short_url

    save_btn.click()
    # Save complete hone ka wait (Save button wapas disabled ya toast dikhne tak)
    deadline = time.time() + 25.0
    while time.time() < deadline:
        if (save_btn.get_attribute("aria-disabled") or "").lower() == "true":
            break
        toast = page.get_by_text(re.compile(r"changes saved", re.I))
        if toast.count() > 0 and toast.first.is_visible():
            break
        page.wait_for_timeout(1000)

    print(f"[Publisher][YT-Edit] Updated & Saved -> {short_url}")
    return short_url


def update_youtube_captions(
    pack_path: Path,
    profile_dir: Path = SOCIAL_PROFILE_DIR,
    headless: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    """Existing uploaded YouTube Shorts ke Title/Description update karta hai aur URLs published_clips.json mein save karta hai."""
    if not (profile_dir / "Default").exists():
        raise FileNotFoundError("Social login nahi mila. Pehle `python -m agents.publisher --login` chalao.")

    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    clips = pack.get("clips") or []
    out_path = pack_path.parent / "published_clips.json"

    # Purane published_clips.json ko preserve karo (taaki Instagram URLs na udein)
    existing_by_file: dict[str, dict] = {}
    if out_path.exists():
        try:
            for rec in json.loads(out_path.read_text(encoding="utf-8")):
                existing_by_file[str(Path(rec.get("file", "")))] = rec
        except Exception:
            pass

    target_by_filename = {Path(c["file"]).name.lower(): c for c in clips if c.get("file")}
    matched_ids: dict[str, str] = {}

    # 1. Pehle existing published_clips.json se koi already known YT URL uthao
    for c in clips:
        rec = existing_by_file.get(str(Path(c["file"]))) or {}
        vid = _extract_yt_id((rec.get("urls") or {}).get("youtube", ""))
        if vid:
            matched_ids[Path(c["file"]).name.lower()] = vid

    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            str(profile_dir),
            headless=headless,
            viewport={"width": 1280, "height": 900},
            ignore_default_args=["--enable-automation"],
            args=["--disable-blink-features=AutomationControlled"],
        )
        try:
            page = context.new_page()

            # 2. Jin clips ka URL missing hai, unhe Studio ke recent Shorts mein filename se dhundho
            missing = [fn for fn in target_by_filename if fn not in matched_ids]
            if missing:
                print(f"[Publisher][YT-Edit] Searching YouTube Studio for {len(missing)} uploaded clip(s)...")
                recent_ids = _get_recent_studio_video_ids(page, max_count=max(10, len(clips) * 3))
                for vid in recent_ids:
                    if len(matched_ids) == len(target_by_filename):
                        break
                    if vid in matched_ids.values():
                        continue
                    page.goto(f"https://studio.youtube.com/video/{vid}/edit", wait_until="domcontentloaded", timeout=60000)
                    page.wait_for_timeout(3000)
                    body_low = (page.locator("body").inner_text(timeout=5000) or "").lower()
                    for fn in list(missing):
                        if fn in body_low:
                            matched_ids[fn] = vid
                            missing.remove(fn)
                            print(f"[Publisher][YT-Edit] Matched {fn} -> https://youtube.com/shorts/{vid}")
                            break

            # 3. Har matched clip ka naya title + description save karo
            updated_records: list[dict] = []
            for c in clips:
                file_path = Path(c["file"])
                fn = file_path.name.lower()
                rec = existing_by_file.get(str(file_path)) or {
                    "file": str(file_path),
                    "title": c.get("title") or file_path.stem,
                    "urls": {},
                }
                rec["title"] = c.get("title") or rec.get("title")
                rec.setdefault("urls", {})

                vid = matched_ids.get(fn)
                if not vid:
                    print(f"[Publisher][YT-Edit] Studio mein match nahi mila: {file_path.name}")
                    updated_records.append(rec)
                    continue

                try:
                    yt_url = _edit_youtube_video_details(
                        page,
                        video_id=vid,
                        title=c.get("title") or file_path.stem,
                        description=c.get("description") or c.get("title") or "",
                        dry_run=dry_run,
                    )
                    rec["urls"]["youtube"] = yt_url
                except Exception as e:
                    print(f"[Publisher][YT-Edit] Failed for {file_path.name}: {e}")

                updated_records.append(rec)
        finally:
            context.close()

    if not dry_run:
        out_path.write_text(json.dumps(updated_records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Publisher][YT-Edit] Updated published URLs -> {out_path}")
    return updated_records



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
    clips = pack.get("clips") or []

    # Guard: agar pack abhi tak GrowthStrategist se optimize nahi hua, toh pehle Gemini se upgrade karo
    if not pack.get("growth_optimized") or not all(
        c.get("youtube_description") and c.get("instagram_caption") for c in clips
    ):
        print("[Publisher] Pack abhi Gemini GrowthStrategist se optimized nahi hai — auto-optimizing now...")
        from agents.growth_strategist import optimize_submission_pack

        optimize_submission_pack(pack_path)
        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        clips = pack.get("clips") or []

    targets = _resolve_target_platforms(pack, requested_platforms)
    if not targets:
        print("[Publisher] Koi matching upload platform nahi mila.")
        return []

    clips = pack.get("clips") or []
    # submission_pack uses "generated_shorts", but support both
    if not clips:
        clips = pack.get("generated_shorts") or []

    out_path = pack_path.parent / "published_clips.json"
    existing_by_file: dict[str, dict] = {}
    if out_path.exists():
        try:
            for rec in json.loads(out_path.read_text(encoding="utf-8")):
                existing_by_file[str(Path(rec.get("file", "")))] = rec
        except Exception:
            pass

    yt_limit_hit = False

    published_records: list[dict] = []

    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            str(profile_dir),
            headless=headless,
            viewport={"width": 1280, "height": 900},
            ignore_default_args=["--enable-automation"],
            args=["--disable-blink-features=AutomationControlled"],
            permissions=["clipboard-read", "clipboard-write"],
        )
        try:
            for clip in clips:
                video_file = Path(clip["file"])
                if not video_file.exists():
                    print(f"[Publisher] Missing video file, skipping: {video_file}")
                    continue

                yt_title = clip.get("youtube_title") or clip.get("title") or video_file.stem
                yt_desc = clip.get("youtube_description") or clip.get("description") or yt_title

                prev_urls = {
                    k: v
                    for k, v in (existing_by_file.get(str(video_file), {}).get("urls") or {}).items()
                    if v and not str(v).startswith("dry-run://")
                }
                urls_by_platform: dict[str, str] = dict(prev_urls)

                if "youtube" in targets and not yt_limit_hit:
                    if urls_by_platform.get("youtube") and not dry_run:
                        print(f"[Publisher][YT] Already published, skipping: {video_file.name}")
                    else:
                        try:
                            urls_by_platform["youtube"] = _upload_youtube_short(
                                context, video_file, yt_title, yt_desc, dry_run=dry_run
                            )
                        except Exception as e:
                            print(f"[Publisher][YT] Upload failed for {video_file.name}: {e}")
                            if "daily upload limit" in str(e).lower():
                                yt_limit_hit = True
                                print("[Publisher][YT] Daily limit hit — baaki clips ke liye YouTube skip kar raha hun.")

                if "instagram" in targets:
                    if urls_by_platform.get("instagram") and not dry_run:
                        print(f"[Publisher][IG] Already published, skipping: {video_file.name}")
                    else:
                        try:
                            ig_caption = _build_instagram_caption(clip, pack)
                            urls_by_platform["instagram"] = _upload_instagram_reel(
                                context, video_file, ig_caption, dry_run=dry_run
                            )
                        except Exception as e:
                            print(f"[Publisher][IG] Upload failed for {video_file.name}: {e}")

                published_records.append(
                    {
                        "file": str(video_file),
                        "title": yt_title,
                        "urls": urls_by_platform,
                    }
                )
                time.sleep(3)
        finally:
            context.close()

    out_path = pack_path.parent / "published_clips.json"
    if not dry_run:
        out_path.write_text(json.dumps(published_records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Publisher] Saved published URLs -> {out_path}")
    else:
        print("[Publisher][DRY-RUN] Skipped writing published_clips.json.")
    return published_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload rendered clips to YouTube / Instagram.")
    parser.add_argument("--login", action="store_true", help="Save YouTube + Instagram login once")
    parser.add_argument("--pack", type=Path, help="Path to submission_pack.json")
    parser.add_argument("--platforms", default="youtube,instagram")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--update-youtube",
        action="store_true",
        help="Re-upload kiye bina already uploaded YouTube Shorts ke title/caption update karo",
    )
    args = parser.parse_args()

    if args.login:
        setup_social_login()
        return

    if not args.pack or not args.pack.exists():
        raise SystemExit("--pack path required hai (ya pehle --login chalao).")

    if args.update_youtube:
        update_youtube_captions(args.pack, dry_run=args.dry_run)
        return

    platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    publish_campaign_clips(args.pack, requested_platforms=platforms, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
