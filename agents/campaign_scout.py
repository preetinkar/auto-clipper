"""Agent 1 - Lean Campaign Scout (Logged-in Profile + Drive/Docs Reader + Smart YT/IG Routing).

Standalone test on one campaign:
    python -m agents.campaign_scout --url "https://contentrewards.com/c/campaigns/43c7d7af-dc09-44cd-a88a-72dfc9d61a30"
Discover campaigns from feed:
    python -m agents.campaign_scout --limit 3
"""

from __future__ import annotations

import argparse
import json
import os
import html
import re
import urllib.request
from urllib.parse import parse_qs, unquote, urlsplit
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from playwright.sync_api import BrowserContext, Page, sync_playwright
from pydantic import BaseModel, Field

from agents.llm_router import generate_structured

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DISCOVER_URL = os.getenv("CR_DISCOVER_URL", "https://contentrewards.com/c/discover").strip()

GUIDELINE_DOMAINS = (
    "docs.google.com",
    "drive.google.com",
    "notion.site",
    "notion.so",
)

NOISE_DOMAINS = (
    "contentrewards.com",
    "whop.com",
    "fonts.googleapis.com",
    "support.google.com",
    "policies.google.com",
    "accounts.google.com",
    "play.google.com",
    "apps.apple.com",
    "w3.org",
    "schema.org",
)

CLOUD_ASSET_DOMAINS = (
    "dropbox.com",
    "drive.google.com",
    "frame.io",
    "f.io",
    "mega.nz",
    "onedrive.live.com",
    "1drv.ms",
    "sharepoint.com",
    "box.com",
    "wetransfer.com",
    "we.tl",
    "pcloud.link",
    "gofile.io",
    "mediafire.com",
    "icloud.com",
)

VIDEO_SOURCE_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "twitch.tv",
    "kick.com",
    "vimeo.com",
    "loom.com",
    "rumble.com",
    "spotify.com",
)


def _is_useful_external_url(url: str) -> bool:
    u = (url or "").strip()
    if not u.startswith(("http://", "https://")):
        return False
    host = urlsplit(u).netloc.lower()
    if not host or any(nd in host for nd in NOISE_DOMAINS):
        return False
    return True


def _extract_plain_urls(text: str) -> list[str]:
    """Agar doc/page mein kisi ne plain text URL paste kiya ho (bina <a href> ke), use bhi pakadta hai."""
    raw = re.findall(r"https?://[^\s<>\"'\)\]]+", text or "")
    out: list[str] = []
    seen: set[str] = set()
    for u in raw:
        clean = u.rstrip(".,;:!?")
        if _is_useful_external_url(clean) and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


MAX_BUDGET_PCT_SPENT = float(os.getenv("SCOUT_MAX_PCT_SPENT", "80"))
MIN_REMAINING_BUDGET_USD = float(os.getenv("SCOUT_MIN_REMAINING_USD", "300"))
MAX_MIN_VIEWS_REQUIRED = int(os.getenv("SCOUT_MAX_MIN_VIEWS", "25000"))
MIN_POOL_SLOTS = int(os.getenv("SCOUT_MIN_POOL_SLOTS", "20"))


class CampaignBrief(BaseModel):
    campaign_name: str
    campaign_url: str
    creator_name: str = ""
    accepted_platforms: list[str] = Field(default_factory=list)
    audience_geo: Literal["Worldwide", "US/UK/EU Only", "India Only", "Other Non-English"] = "Worldwide"
    audience_geo_notes: str = "Unspecified"
    content_language: str = "en"
    is_auto_clippable: bool = True
    clippability_reason: str = ""
    # --- Budget & Payout Viability Fields ---
    total_budget_usd: float = 0.0
    paid_out_usd: float = 0.0
    remaining_budget_usd: float = 0.0
    budget_pct_spent: float = -1.0   # -1 = page par mention nahi hai
    rpm_usd: float = 0.0             # payout per 1,000 views in USD
    min_views_required: int = 0      # minimum views to qualify for payout
    days_remaining: int = -1         # -1 = ongoing until budget runs out
    # --- Rules & Sources ---
    required_hashtags: list[str] = Field(default_factory=list)
    content_rules: list[str] = Field(default_factory=list)
    forbidden_rules: list[str] = Field(default_factory=list)
    external_guideline_links: list[str] = Field(default_factory=list)
    only_provided_footage: bool = False  # True agar rules bole "Use ONLY provided footage"
    asset_links: list[str] = Field(default_factory=list)  # Dropbox, Drive, Frame.io, Mega, OneDrive, direct video links
    drive_asset_links: list[str] = Field(default_factory=list)
    source_links: list[str] = Field(default_factory=list)
    # --- Scout Computed Fields ---
    recommended_platforms: list[str] = Field(default_factory=list)
    viability_score: int = 0
    viability_notes: str = ""
    skip_reason: str = ""
    guideline_text: str = ""  # raw external rules, used by the compliance spec


def _log(msg: str) -> None:
    print(msg, flush=True)


def _resolve_profile_dir() -> Path:
    """Env ya existing project profile directory auto-detect karta hai."""
    env_dir = (os.getenv("PLAYWRIGHT_PROFILE_DIR") or os.getenv("BROWSER_PROFILE_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)

    for name in ("browser_profile", "whop_profile", "user_data", "playwright_profile", "chrome_profile"):
        candidate = ROOT / name
        if candidate.exists():
            return candidate
    return ROOT / "browser_profile"


def _normalize_accepted_platforms(raw_platforms: list[str]) -> set[str]:
    out: set[str] = set()
    for p in raw_platforms or []:
        low = str(p).lower()
        if "youtube" in low or "yt" in low or "shorts" in low:
            out.add("youtube")
        if "instagram" in low or "ig" in low or "reels" in low:
            out.add("instagram")
    return out


def _apply_platform_routing(brief: CampaignBrief) -> CampaignBrief:
    """YT = Worldwide + US/UK/EU | IG = India + Worldwide | Non-English/Non-Indian = Skip."""
    if not brief.is_auto_clippable:
        brief.recommended_platforms = []
        brief.viability_score = 0
        brief.skip_reason = f"Not auto-clippable (UGC/custom video): {brief.clippability_reason or 'Requires custom recording'}"
        return brief
    lang = (brief.content_language or "en").strip().lower()
    is_english = lang.startswith("en")
    is_indian_lang = lang in {"hi", "hinglish", "hindi", "mr", "ta", "te", "kn", "bn", "gu", "pa"}

    # 1. Language/region compatibility check
    if brief.audience_geo == "Other Non-English" or (not is_english and not is_indian_lang):
        brief.recommended_platforms = []
        brief.skip_reason = f"Unsupported language/region ({brief.audience_geo}, lang={brief.content_language})"
        return brief

    # 2. Account-level optimal platforms
    if brief.audience_geo == "US/UK/EU Only":
        ideal = ["youtube"]  # IG skip: Indian IP geo-lock se Tier-1 payout reject hota hai
    elif brief.audience_geo == "India Only" or is_indian_lang:
        ideal = ["instagram"]  # YT skip: Global/US English audience graph clean rakhne ke liye
    else:
        ideal = ["youtube", "instagram"]  # Worldwide English: dono platforms se views/payout

    # 3. Campaign ke accepted platforms ke saath intersect karo
    accepted = _normalize_accepted_platforms(brief.accepted_platforms)
    if accepted:
        final_platforms = [p for p in ideal if p in accepted]
    else:
        final_platforms = ideal

    brief.recommended_platforms = final_platforms
    if not final_platforms:
        brief.skip_reason = (
            f"Platform mismatch: geo='{brief.audience_geo}' needs {ideal}, "
            f"but campaign accepts {brief.accepted_platforms}"
        )
    return brief


def _apply_viability_score(brief: CampaignBrief) -> CampaignBrief:
    """Budget drain risk, min-views achievability aur RPM ke basis par filter & 0-100 score deta hai."""
    if brief.skip_reason:
        brief.viability_score = 0
        return brief

    # 1. Missing budget math derive karo
    if brief.total_budget_usd > 0:
        if brief.paid_out_usd > 0 and brief.remaining_budget_usd <= 0:
            brief.remaining_budget_usd = round(max(0.0, brief.total_budget_usd - brief.paid_out_usd), 2)
        if brief.budget_pct_spent < 0 and brief.paid_out_usd >= 0 and brief.remaining_budget_usd > 0:
            brief.budget_pct_spent = round(
                ((brief.total_budget_usd - brief.remaining_budget_usd) / brief.total_budget_usd) * 100.0, 1
            )
        elif brief.budget_pct_spent >= 0 and brief.remaining_budget_usd <= 0:
            brief.remaining_budget_usd = round(brief.total_budget_usd * max(0.0, 1.0 - brief.budget_pct_spent / 100.0), 2)

    # 2. Hard Reject Gates (high risk of budget draining before payout)
    if brief.budget_pct_spent >= MAX_BUDGET_PCT_SPENT:
        brief.skip_reason = f"Budget almost finished ({brief.budget_pct_spent:.1f}% spent)"
        brief.viability_score = 0
        return brief

    if 0 < brief.remaining_budget_usd < MIN_REMAINING_BUDGET_USD:
        brief.skip_reason = f"Remaining budget too low (${brief.remaining_budget_usd:,.0f})"
        brief.viability_score = 0
        return brief

    if brief.min_views_required > MAX_MIN_VIEWS_REQUIRED:
        brief.skip_reason = f"Min views threshold too high ({brief.min_views_required:,} > {MAX_MIN_VIEWS_REQUIRED:,})"
        brief.viability_score = 0
        return brief

    if 0 <= brief.days_remaining < 3:
        brief.skip_reason = f"Deadline too close ({brief.days_remaining} day(s) left)"
        brief.viability_score = 0
        return brief

    pool_slots: float | None = None
    if brief.remaining_budget_usd > 0 and brief.rpm_usd > 0 and brief.min_views_required > 0:
        views_left_in_pool = (brief.remaining_budget_usd / brief.rpm_usd) * 1000.0
        pool_slots = views_left_in_pool / brief.min_views_required
        if pool_slots < MIN_POOL_SLOTS:
            brief.skip_reason = (
                f"Pool too tight: only ~{pool_slots:.0f} min-payout slots left "
                f"(${brief.remaining_budget_usd:,.0f} @ ${brief.rpm_usd}/1k)"
            )
            brief.viability_score = 0
            return brief

    # 3. Viability Score (0-100)
    notes: list[str] = []

    # A. Budget Runway (35 pts)
    if brief.budget_pct_spent >= 0:
        pct_left = max(0.0, 100.0 - brief.budget_pct_spent)
        runway_pts = int(round((pct_left / 100.0) * 25))
    else:
        runway_pts = 15  # unknown progress bar -> neutral
    if brief.remaining_budget_usd >= 15_000:
        runway_pts += 10
    elif brief.remaining_budget_usd >= 5_000:
        runway_pts += 8
    elif brief.remaining_budget_usd >= 1_500:
        runway_pts += 5
    elif brief.remaining_budget_usd > 0:
        runway_pts += 2
    else:
        runway_pts += 4  # unknown exact dollars
    notes.append(
        f"runway={runway_pts}/35"
        + (f" (${brief.remaining_budget_usd:,.0f} left)" if brief.remaining_budget_usd > 0 else "")
    )

    # B. Min-Views Achievability (35 pts)
    mv = brief.min_views_required
    if mv <= 1_000:
        view_pts = 35
    elif mv <= 5_000:
        view_pts = 28
    elif mv <= 10_000:
        view_pts = 20
    else:
        view_pts = 10
    notes.append(f"min_views={mv:,} ({view_pts}/35)")

    # C. RPM Quality (15 pts)
    rpm = brief.rpm_usd
    if rpm >= 3.0:
        rpm_pts = 15
    elif rpm >= 1.5:
        rpm_pts = 12
    elif rpm >= 0.5:
        rpm_pts = 8
    elif rpm > 0:
        rpm_pts = 4
    else:
        rpm_pts = 7
    notes.append(f"rpm=${rpm:.2f}/1k ({rpm_pts}/15)")

    # D. Source & Platform Readiness (15 pts)
    has_direct_source = bool(brief.source_links or brief.asset_links or brief.drive_asset_links)
    exec_pts = (10 if has_direct_source else 3) + (5 if len(brief.recommended_platforms) >= 2 else 2)
    notes.append(f"exec={exec_pts}/15")

    if pool_slots is not None:
        notes.append(f"~{pool_slots:,.0f} slots")

    brief.viability_score = min(100, runway_pts + view_pts + rpm_pts + exec_pts)
    brief.viability_notes = " | ".join(notes)
    return brief


# ---------------------------------------------------------------------------
# External Guidelines Reader (Google Docs / Sheets / Drive / Notion)
# ---------------------------------------------------------------------------

def _extract_links(page: Page) -> tuple[list[str], list[str], list[str]]:
    """Page se (guideline_links, asset_links, source_links) alag nikalta hai."""
    raw_links = page.evaluate(
        """() => Array.from(document.querySelectorAll('a[href]'))
            .map(a => a.href)
            .filter(Boolean)"""
    ) or []

    guideline_links: list[str] = []
    asset_links: list[str] = []
    source_links: list[str] = []
    seen: set[str] = set()

    for url in raw_links:
        if url in seen or not _is_useful_external_url(url):
            continue
        seen.add(url)
        low = url.lower()
        if any(dom in low for dom in ("docs.google.com", "notion.site", "notion.so")):
            guideline_links.append(url)
        elif any(dom in low for dom in CLOUD_ASSET_DOMAINS) or re.search(r"\.(mp4|mov|mkv|webm|zip)(\?|$)", low):
            asset_links.append(url)
        elif any(dom in low for dom in VIDEO_SOURCE_DOMAINS):
            source_links.append(url)

    return guideline_links[:6], asset_links[:10], source_links[:10]


def _fetch_google_doc_or_sheet(url: str) -> str:
    """Public Google Doc/Sheet ko direct text/csv export URL se bina browser ke padhta hai."""
    m_doc = re.search(r"docs\.google\.com/document/d/([A-Za-z0-9_-]+)", url)
    m_sheet = re.search(r"docs\.google\.com/spreadsheets/d/([A-Za-z0-9_-]+)", url)
    if m_doc:
        export_url = f"https://docs.google.com/document/d/{m_doc.group(1)}/export?format=txt"
    elif m_sheet:
        export_url = f"https://docs.google.com/spreadsheets/d/{m_sheet.group(1)}/export?format=csv"
    else:
        return ""

    try:
        req = urllib.request.Request(export_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text" in ctype or "csv" in ctype:
                return resp.read(120_000).decode("utf-8", errors="ignore").strip()
    except Exception:
        pass
    return ""


def _extract_google_doc_hyperlinks(url: str) -> list[str]:
    """Google Doc ke HTML export se SAARE useful clickable links (Dropbox, Drive, Frame.io, YT, etc.) nikalta hai."""
    m_doc = re.search(r"docs\.google\.com/document/d/([A-Za-z0-9_-]+)", url)
    if not m_doc:
        return []

    html_url = f"https://docs.google.com/document/d/{m_doc.group(1)}/export?format=html"
    try:
        req = urllib.request.Request(html_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw_html = resp.read(400_000).decode("utf-8", errors="ignore")
    except Exception:
        return []

    found: list[str] = []
    seen: set[str] = set()
    for raw_href in re.findall(r'href=["\']([^"\']+)["\']', raw_html, flags=re.I):
        href = html.unescape(raw_href).strip()
        if "google.com/url?" in href:
            q_vals = parse_qs(urlsplit(href).query).get("q")
            if q_vals:
                href = unquote(q_vals[0])

        if _is_useful_external_url(href) and href not in seen:
            seen.add(href)
            found.append(href)

    return found[:20]


def _read_external_guidelines(context: BrowserContext, urls: list[str]) -> tuple[str, list[str]]:
    """External links ka text + Google Docs ke andar chhupe Drive/YouTube hyperlinks dono return karta hai."""
    chunks: list[str] = []
    discovered_links: list[str] = []

    for url in urls:
        _log(f"[Scout] Reading external link -> {url}")
        text = _fetch_google_doc_or_sheet(url)
        doc_links = _extract_google_doc_hyperlinks(url)
        if doc_links:
            _log(f"[Scout] Found {len(doc_links)} embedded link(s) inside Google Doc.")
            discovered_links.extend(doc_links)

        if not text:
            tab = context.new_page()
            try:
                tab.goto(url, wait_until="domcontentloaded", timeout=25000)
                tab.wait_for_timeout(3500)
                text = (tab.locator("body").inner_text(timeout=6000) or "").strip()
            except Exception as e:
                _log(f"[Scout] External link read skipped ({str(e)[:80]})")
            finally:
                tab.close()

        if text:
            chunks.append(f"=== EXTERNAL LINK: {url} ===\n{text[:4500]}")

    return "\n\n".join(chunks), list(dict.fromkeys(discovered_links))


# ---------------------------------------------------------------------------
# Campaign Scraping & LLM Parsing
# ---------------------------------------------------------------------------

def _already_processed_ids() -> set[str]:
    out_root = ROOT / "output"
    if not out_root.exists():
        return set()
    return {
        p.name
        for p in out_root.iterdir()
        if p.is_dir() and ((p / "published_clips.json").exists() or (p / "submitted_urls.json").exists())
    }


def _parse_dollar(val: str, suffix: str = "") -> float:
    num = float(val.replace(",", ""))
    s = (suffix or "").lower()
    if s == "k":
        return num * 1_000.0
    if s == "m":
        return num * 1_000_000.0
    return num


def _quick_card_prescore(card_text: str) -> tuple[bool, float, str]:
    """0-LLM Stage-A filter: Discover card text se dead campaigns drop aur baki pre-rank karta hai."""
    txt = " ".join((card_text or "").split())
    low = txt.lower()

    # 1. % spent check (e.g. "88% paid", "92% used", "100%")
    pct_match = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", txt)
    pct_spent = float(pct_match.group(1)) if pct_match else -1.0
    if pct_spent >= MAX_BUDGET_PCT_SPENT:
        return False, -1.0, f"card {pct_spent:.0f}% spent"

    # 2. Dollar pairs (e.g. "$12,900 / $80,000" or "$21k / $100k")
    remaining_usd = 0.0
    pair = re.search(
        r"\$\s*([\d,]+(?:\.\d+)?)\s*([kKmM]?)\s*(?:/|of)\s*\$\s*([\d,]+(?:\.\d+)?)\s*([kKmM]?)",
        txt,
    )
    if pair:
        paid = _parse_dollar(pair.group(1), pair.group(2))
        total = _parse_dollar(pair.group(3), pair.group(4))
        if total > 0:
            remaining_usd = max(0.0, total - paid)
            derived_pct = (paid / total) * 100.0
            if derived_pct >= MAX_BUDGET_PCT_SPENT:
                return False, -1.0, f"card {derived_pct:.0f}% spent"
            if 0 < remaining_usd < MIN_REMAINING_BUDGET_USD:
                return False, -1.0, f"card ${remaining_usd:.0f} left"
            if pct_spent < 0:
                pct_spent = derived_pct

    # 3. RPM check (e.g. "$2.25 / 1K", "$1.50 per 1,000")
    rpm = 0.0
    rpm_match = re.search(r"\$\s*(\d+(?:\.\d+)?)\s*(?:/|per)\s*(?:1\s*k|1,?000)", low)
    if rpm_match:
        rpm = float(rpm_match.group(1))

    # 4. Fast pre-rank score (higher = inspect first in Stage B)
    score = 0.0
    score += (100.0 - pct_spent) * 0.35 if pct_spent >= 0 else 15.0
    score += min(rpm, 5.0) * 8.0
    if remaining_usd >= 20_000:
        score += 20.0
    elif remaining_usd >= 5_000:
        score += 14.0
    elif remaining_usd >= 1_000:
        score += 8.0

    # Clipping campaigns boost, obvious UGC/app-promo slight penalty
    if any(k in low for k in ("clipping", "clips", "podcast", "stream", "youtube")):
        score += 6.0
    if any(k in low for k in ("ugc", "screen record", "app demo", "product review")):
        score -= 10.0

    return True, round(score, 1), f"pre={score:.1f} rpm=${rpm:.2f} left=${remaining_usd:,.0f}"


def _discover_campaign_urls(page: Page, discover_url: str, target_scan: int, max_scrolls: int = 20,
                            seen: set | None = None) -> list[str]:
    """Poore Discover page ko bottom tak scroll karke saare cards pre-score karta hai aur top candidates return karta hai."""
    _log(f"[Scout] Opening Discover feed -> {discover_url}")
    page.goto(discover_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(3500)

    if "discover" not in (page.url or "").lower():
        nav_discover = page.locator(
            "a:has-text('Discover'), button:has-text('Discover'), [role='tab']:has-text('Discover')"
        ).first
        if nav_discover.count() > 0 and nav_discover.is_visible():
            _log("[Scout] Clicking 'Discover' navigation tab...")
            nav_discover.click()
            page.wait_for_timeout(3500)

    # Full-page scroll loop (tab tak jab tak naye cards load hona band na ho jayein)
    prev_count = 0
    stale_rounds = 0
    for step in range(1, max_scrolls + 1):
        # Agar page par "Load more" / "Show more" button ho toh click karo
        load_more = page.get_by_role("button", name=re.compile(r"load more|show more|see more", re.I)).first
        if load_more.count() > 0 and load_more.is_visible():
            try:
                load_more.click(timeout=2000)
                page.wait_for_timeout(1200)
            except Exception:
                pass

        page.evaluate("() => window.scrollBy(0, Math.max(window.innerHeight * 1.4, 1400))")
        page.wait_for_timeout(850)

        curr_count = page.evaluate(
            """() => new Set(
                Array.from(document.querySelectorAll('a[href*="/campaigns/"]'))
                    .map(a => a.href.split('?')[0].replace(/\\/$/, ''))
                    .filter(h => /\\/campaigns\\/[A-Za-z0-9_-]{8,}/.test(h))
            ).size"""
        ) or 0

        if curr_count > prev_count:
            prev_count = curr_count
            stale_rounds = 0
        else:
            stale_rounds += 1
            if stale_rounds >= 3:
                _log(f"[Scout] Reached end of Discover page at scroll {step} ({curr_count} total unique campaigns).")
                break

    # Har card ka URL + sirf usi single card ka text extract karo (starting carousel tak limited nahi)
    cards = page.evaluate(
        """() => {
            const byUrl = new Map();
            const links = Array.from(document.querySelectorAll('a[href*="/campaigns/"]'));
            for (const a of links) {
                const url = (a.href || '').split('?')[0].replace(/\\/$/, '');
                if (!/\\/campaigns\\/[A-Za-z0-9_-]{8,}/.test(url)) continue;

                // Single card container dhundho (jisme sirf yahi 1 campaign link ho)
                let box = a;
                let cur = a;
                for (let d = 0; d < 4 && cur && cur.parentElement; d++) {
                    const p = cur.parentElement;
                    const distinct = new Set(
                        Array.from(p.querySelectorAll('a[href*="/campaigns/"]'))
                            .map(x => (x.href || '').split('?')[0].replace(/\\/$/, ''))
                    );
                    if (distinct.size === 1) {
                        box = p;
                        cur = p;
                    } else {
                        break;
                    }
                }
                const text = (box.innerText || a.innerText || '').trim();
                const prev = byUrl.get(url);
                if (!prev || text.length > prev.length) {
                    byUrl.set(url, text);
                }
            }
            return Array.from(byUrl.entries()).map(([url, text]) => ({ url, text }));
        }"""
    ) or []

    done_ids = _already_processed_ids() | (seen or set())
    ranked_cards: list[tuple[float, str, str]] = []
    pre_skipped = 0

    for idx, card in enumerate(cards):
        url = card["url"]
        m = re.search(r"/campaigns/([A-Za-z0-9_-]+)", url)
        cid = m.group(1) if m else ""
        if cid and cid in done_ids:
            continue

        keep, pre_score, note = _quick_card_prescore(card.get("text", ""))
        if not keep:
            pre_skipped += 1
            continue

        # Slight tie-breaker without locking to top carousel
        ranked_cards.append((pre_score, url, note))

    ranked_cards.sort(key=lambda x: x[0], reverse=True)
    _log(
        f"[Scout] Full Discover scanned: {len(cards)} total | "
        f"{pre_skipped} pre-filtered (exhausted/low budget) | "
        f"{len(done_ids)} already processed | "
        f"Deep-inspecting top {min(target_scan, len(ranked_cards))} across full page."
    )

    return [url for _, url, _ in ranked_cards[:target_scan]]


def _inspect_campaign(context: BrowserContext, page: Page, campaign_url: str) -> CampaignBrief:
    _log(f"[Scout] Inspecting campaign -> {campaign_url}")
    page.goto(campaign_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(3500)

    # Collapsed description / "Read more" expand karne ki koshish
    for label in ("Read more", "Show more", "View details", "Requirements"):
        btn = page.get_by_role("button", name=re.compile(label, re.I)).first
        if btn.count() > 0 and btn.is_visible():
            try:
                btn.click(timeout=2000)
                page.wait_for_timeout(600)
            except Exception:
                pass

    page_text = (
        page.evaluate(
            "() => (document.querySelector('main') || document.body).innerText || ''"
        )
        or ""
    ).strip()
    guideline_links, page_asset_links, page_source_links = _extract_links(page)
    external_text, doc_links = _read_external_guidelines(context, guideline_links)

    # Plain-text pasted URLs bhi add karo (page + doc dono se)
    all_extra_links = list(dict.fromkeys(doc_links + _extract_plain_urls(page_text) + _extract_plain_urls(external_text)))

    auto_assets = list(page_asset_links)
    auto_sources = list(page_source_links)
    for u in all_extra_links:
        low = u.lower()
        if any(dom in low for dom in CLOUD_ASSET_DOMAINS) or re.search(r"\.(mp4|mov|mkv|webm|zip)(\?|$)", low):
            auto_assets.append(u)
        elif any(dom in low for dom in VIDEO_SOURCE_DOMAINS):
            auto_sources.append(u)

    auto_assets = list(dict.fromkeys(auto_assets))
    auto_sources = list(dict.fromkeys(auto_sources))

    prompt = f"""
Extract a structured CampaignBrief from this Whop Content Rewards campaign page AND its linked external guidelines.

Campaign URL: {campaign_url}
External Guideline Links: {guideline_links}
All Discovered Asset / Footage Links: {auto_assets}
All Discovered Video / Channel Links: {auto_sources}
All Other Links Found in Doc: {all_extra_links[:15]}

=== CAMPAIGN PAGE TEXT ===
{page_text[:6500]}

=== LINKED EXTERNAL GUIDELINES (DRIVE / DOCS / NOTION) ===
{external_text or 'None'}

Classification rules:
1. `accepted_platforms`: Extract exact platforms accepted (e.g., ["YouTube Shorts", "Instagram Reels", "TikTok"]).
2. `audience_geo`:
   - "US/UK/EU Only" if rules require Tier-1 / US / UK / Canada / Australia / Europe audience or ban Indian/Asian views.
   - "India Only" if specifically targeting Indian audience or Indian/Hindi creators.
   - "Other Non-English" if targeting Spanish/French/German/Arabic/etc. audiences.
   - "Worldwide" if no strict geo restriction is mentioned.
3. `audience_geo_notes`: Exact geo quote or requirement found (or "Worldwide / Unspecified").
4. `content_language`: ISO code like "en", "hi", "hinglish", "es".
5. `drive_asset_links`: Any Google Drive folders/files containing raw footage, clips, or logos.
6. `external_guideline_links`: Google Docs/Sheets/Notion/Drive links with campaign rules.
7. `source_links`: Any YouTube channels, playlists, or source video URLs found on the page or inside the guidelines.
8. `total_budget_usd`, `paid_out_usd`, `remaining_budget_usd`, `budget_pct_spent`:
   - Extract exact budget numbers from strings like "$42,500 / $100,000 paid out", "65% paid", or "$25,000 budget".
   - If not shown on the page, leave USD values as 0 and `budget_pct_spent` as -1.
9. `rpm_usd`: Payout per 1,000 views in USD (e.g. "$1.50 / 1K views" -> 1.5, "$300 per 1M views" -> 0.3).
10. `min_views_required`: Minimum views needed per video/clip to qualify for payout (e.g. "10,000 views minimum" -> 10000; 0 if none stated).
11. `days_remaining`: Days left before campaign end date if explicitly shown, else -1.
12. `source_links`: ONLY YouTube channels/playlists/videos (NOT Instagram or TikTok profile links).
13. `creator_name`: Extract the actual brand, streamer, or creator running the campaign (e.g., "CoreBoys", "TJR", "Reddit"). NEVER use the logged-in user's profile name or sidebar handle.
14. Do NOT populate `viability_score` or `viability_notes` — leave them as 0 and "".
15. `is_auto_clippable` & `clippability_reason`:
    - Set `is_auto_clippable = true` ONLY if the campaign is standard clipping from existing long-form creator content (podcasts, Twitch/Kick/YouTube streams, interviews, YouTube channels, or a provided raw video/Google Drive footage folder).
    - Set `is_auto_clippable = false` if the campaign requires filming original UGC, recording your own app/website screen-recordings (e.g., "show the new Reddit Reviews feature in action", product demos, tutorials), or making custom brand commercials from scratch without raw creator videos.
16. `asset_links`: Put ALL raw footage / clip folder / cloud download links here regardless of host (Dropbox, Google Drive, Frame.io, OneDrive, Mega, Box, WeTransfer, direct .mp4/.zip URLs). NEVER put guideline Google Docs/Notion links here.
17. `only_provided_footage`: Set `true` if rules strictly state "Use ONLY the provided footage", "Do not use any clip from outside this brief", or similar; else `false`.
"""

    brief, engine = generate_structured(
        prompt,
        CampaignBrief,
        temperature=0.1,
        use_lite_before_groq=True,
        system_prompt="You extract strict, accurate campaign rules and geo restrictions into JSON.",
    )
    brief.campaign_url = campaign_url
    brief.guideline_text = external_text[:12000]
    brief.external_guideline_links = list(dict.fromkeys(brief.external_guideline_links + guideline_links))
    brief.asset_links = list(dict.fromkeys([u for u in brief.asset_links if _is_useful_external_url(u)] + auto_assets))
    brief.drive_asset_links = [u for u in brief.asset_links if "drive.google.com" in u.lower()]
    brief.source_links = list(dict.fromkeys([u for u in brief.source_links if _is_useful_external_url(u)] + auto_sources))
    brief = _apply_platform_routing(brief)
    brief = _apply_viability_score(brief)

    _log(
        f"[Scout] Parsed '{brief.campaign_name}' via {engine} | "
        f"Score: {brief.viability_score}/100 ({brief.viability_notes or 'skipped'}) | "
        f"Geo: {brief.audience_geo} | Route: {brief.recommended_platforms or 'SKIP'}"
    )
    return brief


def scout_campaigns(
    limit: int = 1,
    headless: bool = False,
    campaign_url: str = "",
    discover_url: str = DEFAULT_DISCOVER_URL,
    scan_count: int = 6,
    seen: set | None = None,
) -> list[dict]:
    """Scans fresh Discover campaigns, filters dead/high-threshold ones, ranks by viability_score."""
    load_dotenv(ROOT / ".env")
    profile_dir = _resolve_profile_dir()
    _log(f"[Scout] Using logged-in profile -> {profile_dir}")

    eligible: list[CampaignBrief] = []
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            channel="chrome",
            headless=headless,
            viewport={"width": 1366, "height": 900},
        )
        context.route("**/*", lambda r: r.abort() if r.request.resource_type in ("image", "media", "font") else r.continue_())
        page = context.pages[0] if context.pages else context.new_page()
        try:
            target_scan = 1 if campaign_url else max(scan_count, limit * 3)
            urls = [campaign_url.strip()] if campaign_url else _discover_campaign_urls(page, discover_url, target_scan, seen=seen)
            if not urls:
                _log("[Scout] Koi campaign URL nahi mila (confirm login via setup_login.py).")
                return []

            for url in urls[:target_scan]:
                try:
                    brief = _inspect_campaign(context, page, url)
                except Exception as e:
                    _log(f"[Scout] Could not inspect {url}: {str(e)[:150]}")
                    continue
                if seen is not None:
                    seen.add(url.rstrip("/").split("/")[-1].split("?")[0])
                if brief.skip_reason:
                    _log(f"[Scout][SKIP] {brief.campaign_name} -> {brief.skip_reason}")
                    continue
                eligible.append(brief)
        finally:
            context.close()

    eligible.sort(key=lambda b: b.viability_score, reverse=True)
    if eligible:
        _log("\n[Scout] Ranked Eligible Campaigns:")
        for rank, b in enumerate(eligible, start=1):
            _log(f"  #{rank} [{b.viability_score}/100] {b.campaign_name} | {b.viability_notes} | Route={b.recommended_platforms}")

    if seen is not None:  # eligible but over this round's limit: offer them again next round
        seen.difference_update(b.campaign_url.rstrip("/").split("/")[-1].split("?")[0] for b in eligible[limit:])
    return [b.model_dump() for b in eligible[:limit]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Lean Campaign Scout with Drive/Docs reader & YT/IG routing.")
    parser.add_argument("--url", default="", help="Inspect a single campaign URL directly")
    parser.add_argument("--limit", type=int, default=1, help="Max eligible campaigns to return")
    parser.add_argument("--headless", action="store_true", help="Run browser headless")
    args = parser.parse_args()

    results = scout_campaigns(limit=args.limit, headless=args.headless, campaign_url=args.url)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
