"""Agent 1 - Campaign Scout & Rule Parser.

Saved Whop Chrome profile se Content Rewards campaigns scan karta hai
(including embedded app iframes jaise contentrewards.com),
unke rules + source links Gemini se parse karta hai, aur har campaign ko
apne isolated work_dir mein Task bana kar distribute karta hai.

Standalone test:
    python -m agents.campaign_scout --limit 3
    python -m agents.campaign_scout --url "https://contentrewards.com/c/campaigns/..."
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from google import genai
from google.genai import types
from playwright.sync_api import Page, sync_playwright
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT / "browser_profile"
DEFAULT_REWARDS_URL = "https://whop.com/contentrewards/exp_rcUANsVWH01aPZ/app/"
PROCESSED_CAMPAIGNS_FILE = ROOT / "processed_campaigns.txt"

ALLOWED_CAMPAIGN_HOSTS = {
    "whop.com",
    "www.whop.com",
    "contentrewards.com",
    "www.contentrewards.com",
}
IGNORED_FRAME_KEYWORDS = ("cloudflare", "recaptcha", "hcaptcha", "stripe", "doubleclick")


class CampaignBrief(BaseModel):
    campaign_name: str
    campaign_url: str
    creator_name: str
    youtube_handle: str
    is_suitable: bool
    suitability_score: int = Field(ge=1, le=10, description="Suitability score from 1 to 10")
    rejection_reason: str
    allows_youtube_shorts: bool
    allows_instagram_reels: bool
    accepted_platforms: list[str]  # e.g. ["YouTube Shorts", "Instagram Reels", "TikTok"]
    payout_summary: str
    budget_status: str
    min_duration_sec: int
    max_duration_sec: int
    max_clips: int  # 0 if unlimited / not specified
    source_urls: list[str]
    content_rules: list[str]
    forbidden_rules: list[str]
    # --- Naye geo & external link fields ---
    audience_geo_restriction: str = "Unspecified"  # e.g. "US/UK/EU only", "Worldwide", "Tier-1 only"
    is_worldwide_eligible: bool = True             # False agar strict US/UK/EU/Tier-1 audience mandatory ho
    external_guideline_links: list[str] = []       # Google Docs / Notion / Drive doc links
    drive_asset_links: list[str] = []              # Google Drive folders/files jahan source clips pade hon
    required_hashtags: list[str]
    required_overlay_or_watermark: str
    deadline: str
    submission_instructions: str

    @property
    def slug(self) -> str:
        path = urlparse(self.campaign_url).path.strip("/")
        tail = path.split("/")[-1] if path else self.campaign_name
        cleaned = re.sub(r"[^a-z0-9_-]+", "-", tail.lower()).strip("-")
        return cleaned[:40] or "campaign"


class _CandidateList(BaseModel):
    campaign_urls: list[str]


GUIDELINE_DOMAINS = (
    "docs.google.com",
    "drive.google.com",
    "notion.site",
    "notion.so",
)


def _extract_external_links(page) -> list[str]:
    """Campaign page ke saare Google Docs / Drive / Notion URLs nikalta hai."""
    try:
        raw_links = page.evaluate(
            """() => Array.from(document.querySelectorAll('a[href]'))
                .map(a => a.href)
                .filter(Boolean)"""
        )
    except Exception:
        raw_links = []
    out: list[str] = []
    seen: set[str] = set()
    for url in raw_links or []:
        low = str(url).lower()
        if any(dom in low for dom in GUIDELINE_DOMAINS) and url not in seen:
            seen.add(url)
            out.append(url)
    return out[:6]


def _fetch_google_doc_text(url: str) -> str:
    """Public Google Doc ya Sheet ko direct text/csv export karke padhta hai."""
    m_doc = re.search(r"docs\.google\.com/document/d/([A-Za-z0-9_-]+)", url)
    m_sheet = re.search(r"docs\.google\.com/spreadsheets/d/([A-Za-z0-9_-]+)", url)
    export_url = ""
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
                return resp.read(150_000).decode("utf-8", errors="ignore").strip()
    except Exception:
        pass
    return ""


def _read_external_guidelines(context, urls: list[str]) -> str:
    """Drive / Docs / Notion links ka text collect karke LLM ke liye combine karta hai."""
    chunks: list[str] = []
    for url in urls:
        text = _fetch_google_doc_text(url)

        # Agar Google Drive folder/viewer, Notion, ya private Doc ho toh logged-in browser tab mein padho
        if not text:
            tab = context.new_page()
            try:
                tab.goto(url, wait_until="domcontentloaded", timeout=25000)
                tab.wait_for_timeout(3500)
                text = (tab.locator("body").inner_text(timeout=5000) or "").strip()
            except Exception as e:
                print(f"[Scout] Could not read external link {url}: {str(e)[:80]}")
            finally:
                tab.close()

        if text:
            chunks.append(f"--- EXTERNAL LINK: {url} ---\n{text[:4000]}")

    return "\n\n".join(chunks)


@dataclass
class Task:
    """Ek campaign ka complete work order + uska dedicated folder."""

    brief: CampaignBrief
    work_dir: Path
    brief_path: Path


def get_processed_campaigns() -> set[str]:
    if not PROCESSED_CAMPAIGNS_FILE.exists():
        return set()
    return {
        line.strip().rstrip("/")
        for line in PROCESSED_CAMPAIGNS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def mark_campaign_processed(campaign_url: str) -> None:
    normalized = campaign_url.strip().rstrip("/")
    if not normalized or normalized in get_processed_campaigns():
        return
    with PROCESSED_CAMPAIGNS_FILE.open("a", encoding="utf-8") as f:
        f.write(f"{normalized}\n")


class CampaignScout:
    """Agent 1: Whop Content Rewards browse, rule extraction, aur task distribution."""

    def __init__(
        self,
        profile_dir: Path = PROFILE_DIR,
        model_name: str = "gemini-3.8-flash",
    ) -> None:
        self.profile_dir = Path(profile_dir)
        self.model_name = model_name
        self._genai_client: genai.Client | None = None

    @property
    def genai_client(self) -> genai.Client:
        if self._genai_client is None:
            self._genai_client = genai.Client()
        return self._genai_client
    
    def _generate_with_retry(
        self,
        contents: str,
        config: types.GenerateContentConfig,
    ):
        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                return self.genai_client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_err = e
                msg = str(e)
                if "503" in msg or "UNAVAILABLE" in msg or "429" in msg:
                    wait_sec = 2 ** attempt  # 2s, 4s, 8s, 16s
                    print(f"[CampaignScout] Gemini busy ({attempt}/4), retrying in {wait_sec}s...")
                    time.sleep(wait_sec)
                    continue
                raise
        raise last_err or RuntimeError("Gemini API call failed after retries.")

    def find_campaigns(
        self,
        limit: int = 5,
        target_url: str | None = None,
        headless: bool = False,
        skip_processed: bool = True,
        allowed_platforms: list[str] | None = None,
    ) -> list[CampaignBrief]:
        """Saved Whop login se campaigns inspect karke structured briefs return karta hai."""
        if not (self.profile_dir / "Default").exists():
            raise FileNotFoundError(
                "Saved Whop login nahi mila. Pehle ek baar `python setup_login.py` chalao."
            )

        platforms = [p.lower() for p in (allowed_platforms or ["youtube", "instagram"])]
        processed = get_processed_campaigns() if skip_processed else set()
        briefs: list[CampaignBrief] = []

        with sync_playwright() as pw:
            context = pw.chromium.launch_persistent_context(
                str(self.profile_dir),
                channel="chrome",
                headless=headless,
                no_viewport=True,
                ignore_default_args=["--enable-automation"],
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--disable-gpu",
                    "--start-maximized",
                ],
            )
            try:
                page = context.pages[0] if context.pages else context.new_page()

                urls_to_check: list[str] = []

                if target_url:
                    urls_to_check = [target_url.strip()]
                else:
                    print(f"[CampaignScout] Opening hub: {DEFAULT_REWARDS_URL}")
                    page.goto(DEFAULT_REWARDS_URL, wait_until="domcontentloaded", timeout=45000)
                    listing_data = self._extract_page_content(page)
                    print(f"[CampaignScout] Landed URL : {listing_data['url']}")
                    print(
                        f"[CampaignScout] Page Title : {listing_data['title']} "
                        f"| Frames: {listing_data['frame_count']} | Total Links: {len(listing_data['links'])}"
                    )

                    raw_urls = self._pick_candidate_urls(listing_data, max_candidates=limit * 2)
                    if not raw_urls:
                        print("[Debug] Koi campaign link nahi mila. Page links:")
                        for l in listing_data["links"]:
                            print(f"  - {l['text']}: {l['href']}")
                        print(f"[Debug] Text preview:\n{listing_data['text'][:600]}")

                    urls_to_check = [
                        u for u in raw_urls if u.strip().rstrip("/") not in processed
                    ][:limit]
                    print(f"[CampaignScout] Inspecting {len(urls_to_check)} campaign(s)...")

                for idx, url in enumerate(urls_to_check, start=1):
                    print(f"[CampaignScout] ({idx}/{len(urls_to_check)}) Reading: {url}")
                    brief = self._read_campaign(page, url, platforms, context)
                    if brief:
                        briefs.append(brief)
                        print(
                            f"   -> {brief.campaign_name} | Suitable: {brief.is_suitable} "
                            f"| Score: {brief.suitability_score}/10 | Payout: {brief.payout_summary}"
                        )
                    if idx < len(urls_to_check):
                        time.sleep(1.5)
            finally:
                context.close()

        briefs.sort(key=lambda b: (b.is_suitable, b.suitability_score), reverse=True)
        return briefs

    @staticmethod
    def _extract_page_content(page: Page) -> dict:
        """Main page + saare embedded iframes load hone ka smart wait karke text aur links nikalta hai."""
        try:
            page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass  # WebSocket / live feed pages pe networkidle timeout normal hai

        # Sidebar khud ~300 chars ka hota hai; tab tak wait karo jab tak main panel ya iframe render na ho jaye
        deadline = time.time() + 15.0
        while time.time() < deadline:
            total_text_len = 0
            for f in page.frames:
                f_url = (f.url or "").lower()
                if not f_url.startswith("http") or any(k in f_url for k in IGNORED_FRAME_KEYWORDS):
                    continue
                try:
                    total_text_len += f.evaluate(
                        "() => document.body ? (document.body.innerText || '').trim().length : 0"
                    )
                except Exception:
                    pass

            if total_text_len > 650:
                break
            page.wait_for_timeout(1000)

        # Mouse ko right-hand main panel pe rakh kar scroll karo (taaki sidebar nahi, campaign list scroll ho)
        page.mouse.move(750, 450)
        page.mouse.wheel(0, 2500)
        page.wait_for_timeout(1500)

        js_extract = r"""
        () => {
            const h1 = document.querySelector("h1");
            const heading = h1 ? (h1.innerText || "").trim() : "";
            const text = document.body ? (document.body.innerText || "").trim() : "";
            const html = document.documentElement ? document.documentElement.innerHTML : "";
            const seen = new Set();
            const links = [];

            const addLink = (href, label = "") => {
                if (!href || !href.startsWith("http") || seen.has(href)) return;
                seen.add(href);
                links.push({
                    text: (label || "").trim().replace(/\s+/g, " ").slice(0, 100),
                    href
                });
            };

            for (const a of document.querySelectorAll("a[href]")) {
                addLink(a.href || "", a.innerText || "");
            }

            // Plain text, HTML, aur Next.js escaped JSON se direct campaign URLs pakdo
            const unescapedHtml = html.replace(/\\\//g, "/");
            const regex = /https?:\/\/(?:www\.)?contentrewards\.com\/c\/campaigns\/[a-zA-Z0-9_-]+/g;
            for (const src of [text, html, unescapedHtml]) {
                const matches = src.match(regex) || [];
                for (const m of matches) addLink(m, "Campaign URL");
            }

            return {
                title: heading || document.title || "",
                url: window.location.href,
                text: text.slice(0, 18000),
                links: links.slice(0, 200)
            };
        }
        """

        all_texts: list[str] = []
        all_links: list[dict] = []
        seen_hrefs: set[str] = set()
        main_title = ""
        readable_frames = 0

        for frame in page.frames:
            f_url = (frame.url or "").lower()
            if not f_url.startswith("http"):
                continue
            if any(k in f_url for k in IGNORED_FRAME_KEYWORDS):
                continue

            try:
                data = frame.evaluate(js_extract)
            except Exception:
                continue

            readable_frames += 1
            if not main_title and data.get("title"):
                main_title = data["title"]

            frame_text = (data.get("text") or "").strip()
            if frame_text:
                all_texts.append(f"[FRAME: {data.get('url', f_url)}]\n{frame_text}")

            for link in data.get("links", []):
                href = link.get("href", "")
                if href and href not in seen_hrefs:
                    seen_hrefs.add(href)
                    all_links.append(link)

        return {
            "title": main_title or page.title() or "",
            "url": page.url,
            "frame_count": readable_frames,
            "text": "\n\n".join(all_texts)[:26000],
            "links": all_links[:250],
        }

    def _pick_candidate_urls(self, listing_data: dict, max_candidates: int = 10) -> list[str]:
        """Direct campaign URLs (contentrewards.com/c/campaigns/...) pehle pick karta hai."""
        direct_campaigns: list[str] = []
        seen: set[str] = set()

        for l in listing_data["links"]:
            href = l["href"].strip()
            parsed = urlparse(href)
            if parsed.netloc in {"contentrewards.com", "www.contentrewards.com"} and "/c/campaigns/" in parsed.path:
                clean = href.split("?")[0].rstrip("/")
                if clean not in seen:
                    seen.add(clean)
                    direct_campaigns.append(clean)

        if direct_campaigns:
            return direct_campaigns[:max_candidates]

        # Gemini call hone se PEHLE debug print taaki 503 pe bhi exact page data dikh jaye
        print("[Debug] Direct campaign URLs nahi mile. Text preview:")
        print(listing_data["text"][:800])
        print("[Debug] Sample links:", [l["href"] for l in listing_data["links"][:15]])

        # Fallback: Gemini se baaki whop.com / contentrewards.com links filter karwao
        candidate_links = [
            l
            for l in listing_data["links"]
            if urlparse(l["href"]).netloc in ALLOWED_CAMPAIGN_HOSTS
            and l["href"].rstrip("/") != listing_data["url"].rstrip("/")
        ]
        if not candidate_links:
            return []

        links_str = "\n".join(f"- {l['text'] or 'Card'}: {l['href']}" for l in candidate_links)
        prompt = f"""
From the links below, return up to {max_candidates} URLs that are individual clipping / content-reward campaign detail pages.

Rules:
- Strongly prefer URLs containing '/c/campaigns/' or specific bounty detail pages.
- Exclude user profiles, sidebar navigation, login, signup, settings, terms, privacy, and hub/home pages.
- Preserve exact URLs from the list.

Links:
{links_str}
"""
        res = self._generate_with_retry(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_CandidateList,
                temperature=0.0,
            ),
        )
        if not res.text:
            return []
        data = json.loads(res.text)
        return data.get("campaign_urls", [])[:max_candidates]

    def _read_campaign(
        self,
        page: Page,
        url: str,
        allowed_platforms: list[str],
        context=None,
    ) -> CampaignBrief | None:
        """Ek campaign page khol kar Gemini se strict CampaignBrief banata hai."""
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            page_data = self._extract_page_content(page)
            external_links = _extract_external_links(page)
            external_text = ""
            if context is not None and external_links:
                external_text = _read_external_guidelines(context, external_links)
            return self._parse_rules_with_gemini(
                page_data, allowed_platforms, external_links, external_text
            )
        except Exception as e:
            print(f"   -> Skipped ({url}): {e}")
            return None

    def _parse_rules_with_gemini(
        self,
        page_data: dict,
        allowed_platforms: list[str],
        external_links: list[str] | None = None,
        external_text: str = "",
    ) -> CampaignBrief:
        label_map = {
            "youtube": "YouTube Shorts",
            "instagram": "Instagram Reels",
            "tiktok": "TikTok",
        }
        target_str = " OR ".join(label_map.get(p, p) for p in allowed_platforms)
        links_str = "\n".join(
            f"- {l['text'] or 'Link'}: {l['href']}" for l in page_data["links"]
        )
        prompt = f"""
You are a Campaign Scout & Operations Manager for an automated short-form clipping agency ({target_str}).
Read the scraped Content Rewards campaign page below and extract EVERY rule accurately.

Rules for extraction:
1. `is_suitable = true` ONLY if:
   - Campaign is active (not ended / budget not 100% depleted).
   - Accepts AT LEAST ONE of our target platforms: {target_str} (or does not restrict platforms).
   - Provides EITHER a usable source footage link (YouTube/Google Drive/Dropbox) OR clearly names a creator, streamer, film, brand, or channel whose existing videos can be clipped (any category: gaming, streams, vlogs, films, comedy, commentary, tutorials, music, brands, or podcasts). Set `is_suitable = false` ONLY if it strictly requires filming original self-shot UGC with no clippable source footage.
2. Fill `accepted_platforms` with all platforms accepted by the campaign (e.g. ["YouTube Shorts", "Instagram Reels", "TikTok"]).
3. Set `allows_youtube_shorts = true` if YouTube/Shorts is accepted (or unrestricted), and `allows_instagram_reels = true` if Instagram/Reels is accepted (or unrestricted).
4. `suitability_score` MUST be an integer strictly between 1 and 10 (NEVER out of 100).
5. Always fill `creator_name` with the creator/podcast/brand name, and `youtube_handle` (e.g. "@CreatorHandle") if visible, else "".
6. Extract duration strictly in seconds (convert minutes to seconds, e.g. 1 min = 60). Default to `min_duration_sec = 30`, `max_duration_sec = 60` if not stated.
7. Set `max_clips = 0` if no submission limit is mentioned.
8. Put ONLY actual source footage URLs (YouTube videos/channels, Google Drive, Dropbox, direct media folders) in `source_urls`. Ignore whop.com/contentrewards.com navigation, terms, and generic footers.
9. Put ONLY real required post hashtags in `required_hashtags` (ignore Discord channels like #general or rankings like #1).
10. Note any mandatory logo, handle, or watermark overlay in `required_overlay_or_watermark` (else "None").
11. Keep `campaign_url` equal to the actual campaign page URL ({page_data['url']}).
12. If `is_suitable = false`, clearly state why in `rejection_reason` (else "").
13. Fill `audience_geo_restriction`, `is_worldwide_eligible`, `external_guideline_links`, and `drive_asset_links` per the CRITICAL GEO-RESTRICTION CHECK above.

Campaign URL: {page_data['url']}
External Links Found: {external_links or []}

Page URL: {page_data['url']}
Page Heading: {page_data['title']}

Visible Page Text:
{page_data['text']}

Extracted Links:
{links_str}

=== LINKED EXTERNAL GUIDELINES (DRIVE / DOCS / NOTION) ===
{external_text or 'None'}

CRITICAL GEO-RESTRICTION CHECK:
- Check carefully for any audience location / viewer country requirements (e.g., "US/UK/EU audience only", "Tier 1 countries only", "minimum 50% US/UK/CA/AU views", "no India/Asia traffic").
- Set `audience_geo_restriction` to the exact rule found (or "Worldwide" / "Unspecified").
- Set `is_worldwide_eligible = false` if the campaign requires strictly US/UK/Europe/Tier-1 audience or excludes India. Otherwise set `true`.
- Put any Google Drive folders containing raw videos/clips into `drive_asset_links`.
- Put the external guideline/doc/drive links into `external_guideline_links`.
"""
        res = self._generate_with_retry(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CampaignBrief,
                temperature=0.1,
            ),
        )
        if not res.text:
            raise RuntimeError("Gemini ne empty response return kiya.")
        return CampaignBrief.model_validate_json(res.text)


def distribute(
    campaigns: list[CampaignBrief],
    work_root: Path = ROOT / "work",
    only_suitable: bool = True,
) -> list[Task]:
    """Har campaign ko apna alag folder aur saved campaign_brief.json assign karta hai."""
    tasks: list[Task] = []
    for brief in campaigns:
        if only_suitable and not brief.is_suitable:
            continue
        work_dir = Path(work_root) / brief.slug
        work_dir.mkdir(parents=True, exist_ok=True)
        brief_path = work_dir / "campaign_brief.json"
        brief_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        tasks.append(Task(brief=brief, work_dir=work_dir, brief_path=brief_path))
    return tasks


def find_and_parse_campaign(
    target_url: str | None = None,
    workspace: str | Path = ROOT / "work",
    max_scan: int = 5,
    headless: bool = False,
    allowed_platforms: list[str] | None = None,
) -> tuple[dict, Path]:
    """`main.py` ke liye direct helper."""
    scout = CampaignScout()
    briefs = scout.find_campaigns(
        limit=max_scan,
        target_url=target_url,
        headless=headless,
        skip_processed=(target_url is None),
        allowed_platforms=allowed_platforms,
    )
    if not briefs:
        raise RuntimeError("Koi bhi campaign inspect nahi ho paaya. Check karo Whop login active hai.")

    tasks = distribute(briefs, work_root=Path(workspace), only_suitable=True)
    if tasks:
        chosen = tasks[0]
        print(f"\n[CampaignScout] Selected Task -> {chosen.brief.campaign_name} ({chosen.work_dir})")
        return chosen.brief.model_dump(), chosen.work_dir

    fallback = distribute([briefs[0]], work_root=Path(workspace), only_suitable=False)[0]
    return fallback.brief.model_dump(), fallback.work_dir


def main() -> None:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(description="Find and parse Whop Content Rewards campaigns.")
    parser.add_argument("--limit", type=int, default=5, help="Max campaigns to scan")
    parser.add_argument("--url", type=str, default=None, help="Inspect one specific campaign URL")
    parser.add_argument("--headless", action="store_true", help="Run browser headless (may hit Cloudflare)")
    parser.add_argument("--include-seen", action="store_true", help="Do not skip already processed campaigns")
    parser.add_argument(
        "--platforms",
        type=str,
        default="youtube,instagram",
        help="Target platforms (comma-separated: youtube, instagram, tiktok)",
    )
    args = parser.parse_args()

    allowed_platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    scout = CampaignScout()
    briefs = scout.find_campaigns(
        limit=args.limit,
        target_url=args.url,
        headless=args.headless,
        skip_processed=not args.include_seen,
        allowed_platforms=allowed_platforms,
    )
    tasks = distribute(briefs, only_suitable=False)

    print(f"\nInspected {len(tasks)} campaign(s):")
    for t in tasks:
        b = t.brief
        sources = b.source_urls or ([b.youtube_handle] if b.youtube_handle else [])
        print(
            f"- {b.campaign_name} ({b.creator_name or 'Unknown creator'})\n"
            f"  URL       : {b.campaign_url}\n"
            f"  Suitable  : {b.is_suitable} (Score {b.suitability_score}/10) {b.rejection_reason}\n"
            f"  Duration  : {b.min_duration_sec}s - {b.max_duration_sec}s | Payout: {b.payout_summary}\n"
            f"  Platforms : {', '.join(b.accepted_platforms) or 'Unspecified'}\n"
            f"  Sources   : {sources}\n"
            f"  Work Dir  : {t.work_dir}"
        )


if __name__ == "__main__":
    main()