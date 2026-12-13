"""Agent 1 - Campaign Scout & Rule Parser.

Saved Whop profile se Content Rewards campaigns scan karta hai,
unke rules + source links Gemini se parse karta hai, aur har campaign ko
apne isolated work_dir mein Task bana kar distribute karta hai.

Standalone test:
    python -m agents.campaign_scout --limit 5
    python -m agents.campaign_scout --url "https://whop.com/..."
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from google import genai
from google.genai import types
from playwright.sync_api import Page, sync_playwright
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT / "browser_profile"
DEFAULT_REWARDS_URL = "https://whop.com/discover/c/content-rewards/"
PROCESSED_CAMPAIGNS_FILE = ROOT / "processed_campaigns.txt"


class CampaignBrief(BaseModel):
    campaign_name: str
    campaign_url: str
    creator_name: str
    youtube_handle: str
    is_suitable: bool
    suitability_score: int  # 1 to 10
    rejection_reason: str
    allows_youtube_shorts: bool
    payout_summary: str
    budget_status: str
    min_duration_sec: int
    max_duration_sec: int
    max_clips: int  # 0 if unlimited / not specified
    source_urls: list[str]
    content_rules: list[str]
    forbidden_rules: list[str]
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

    def find_campaigns(
        self,
        limit: int = 5,
        target_url: str | None = None,
        headless: bool = False,
        skip_processed: bool = True,
    ) -> list[CampaignBrief]:
        """Saved Whop login se campaigns inspect karke structured briefs return karta hai."""
        if not (self.profile_dir / "Default").exists():
            raise FileNotFoundError(
                "Saved Whop login nahi mila. Pehle ek baar `python setup_login.py` chalao."
            )

        processed = get_processed_campaigns() if skip_processed else set()
        briefs: list[CampaignBrief] = []

        with sync_playwright() as pw:
            context = pw.chromium.launch_persistent_context(
                str(self.profile_dir),
                headless=headless,
                viewport={"width": 1280, "height": 900},
                args=["--disable-blink-features=AutomationControlled"],
            )
            try:
                page = context.pages[0] if context.pages else context.new_page()

                if target_url:
                    urls_to_check = [target_url.strip()]
                else:
                    print(f"[CampaignScout] Opening hub: {DEFAULT_REWARDS_URL}")
                    page.goto(DEFAULT_REWARDS_URL, wait_until="domcontentloaded", timeout=45000)
                    listing_data = self._extract_page_content(page)
                    raw_urls = self._pick_candidate_urls(listing_data, max_candidates=limit * 2)

                    urls_to_check = [
                        u for u in raw_urls if u.strip().rstrip("/") not in processed
                    ][:limit]
                    print(f"[CampaignScout] Inspecting {len(urls_to_check)} campaign(s)...")

                for idx, url in enumerate(urls_to_check, start=1):
                    print(f"[CampaignScout] ({idx}/{len(urls_to_check)}) Reading: {url}")
                    brief = self._read_campaign(page, url)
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

        # Suitable campaigns pehle, highest score ke order mein
        briefs.sort(key=lambda b: (b.is_suitable, b.suitability_score), reverse=True)
        return briefs

    @staticmethod
    def _extract_page_content(page: Page) -> dict:
        """Single atomic JS call se visible text, heading, aur saare unique links nikalta hai."""
        page.wait_for_timeout(3500)
        page.mouse.wheel(0, 2000)
        page.wait_for_timeout(1500)

        return page.evaluate(
            """
            () => {
                const h1 = document.querySelector("h1");
                const heading = h1 ? (h1.innerText || "").trim() : "";
                const text = document.body ? document.body.innerText : "";
                const seen = new Set();
                const links = [];

                for (const a of document.querySelectorAll("a[href]")) {
                    const href = a.href || "";
                    if (!href.startsWith("http") || seen.has(href)) continue;
                    seen.add(href);
                    links.push({
                        text: (a.innerText || "").trim().replace(/\\s+/g, " ").slice(0, 100),
                        href
                    });
                }

                return {
                    title: heading || document.title || "",
                    url: window.location.href,
                    text: text.slice(0, 22000),
                    links: links.slice(0, 150)
                };
            }
            """
        )

    def _pick_candidate_urls(self, listing_data: dict, max_candidates: int = 10) -> list[str]:
        """Whop hub ke links mein se sirf actual Content Rewards campaign pages filter karta hai."""
        whop_links = [
            l for l in listing_data["links"]
            if urlparse(l["href"]).netloc in {"whop.com", "www.whop.com"}
        ]
        if not whop_links:
            return []

        links_str = "\n".join(f"- {l['text'] or 'Card'}: {l['href']}" for l in whop_links)
        prompt = f"""
From the Whop Content Rewards links below, return up to {max_candidates} URLs that are individual clipping / content-reward campaigns.

Rules:
- Exclude login, signup, category filters, help docs, pricing, terms, privacy, and paid-only community/course landing pages if clearly not a content reward bounty.
- Preserve exact URLs from the list.

Links:
{links_str}
"""
        res = self.genai_client.models.generate_content(
            model=self.model_name,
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

    def _read_campaign(self, page: Page, url: str) -> CampaignBrief | None:
        """Ek campaign page khol kar Gemini se strict CampaignBrief banata hai."""
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            page_data = self._extract_page_content(page)
            return self._parse_rules_with_gemini(page_data)
        except Exception as e:
            print(f"   -> Skipped ({url}): {e}")
            return None

    def _parse_rules_with_gemini(self, page_data: dict) -> CampaignBrief:
        links_str = "\n".join(
            f"- {l['text'] or 'Link'}: {l['href']}" for l in page_data["links"]
        )
        prompt = f"""
You are a Campaign Scout & Operations Manager for an automated YouTube Shorts clipping agency.
Read the scraped Whop Content Rewards campaign page below and extract EVERY rule accurately.

Rules for extraction:
1. `is_suitable = true` ONLY if:
   - Campaign is active (not ended / budget not 100% depleted).
   - Allows YouTube Shorts (or does not ban YouTube).
   - Provides either a usable source footage link (YouTube/Google Drive) OR clearly identifies the creator/brand name whose YouTube channel can be clipped.
2. Always fill `creator_name` with the creator/podcast/brand name, and `youtube_handle` (e.g. "@CreatorHandle") if visible, else "".
3. Extract duration strictly in seconds (convert minutes to seconds, e.g. 1 min = 60). Default to `min_duration_sec = 30`, `max_duration_sec = 60` if not stated.
4. Set `max_clips = 0` if no submission limit is mentioned.
5. Put ONLY actual source footage URLs (YouTube videos/channels, Google Drive, Dropbox) in `source_urls`. Ignore whop.com links, terms, and generic site footers.
6. Put ONLY real required post hashtags in `required_hashtags` (ignore Discord channels like #general or rankings like #1).
7. Note any mandatory logo, handle, or watermark overlay in `required_overlay_or_watermark` (else "None").
8. If `is_suitable = false`, clearly state why in `rejection_reason` (else "").

Page URL: {page_data['url']}
Page Heading: {page_data['title']}

Visible Page Text:
{page_data['text']}

Extracted Links:
{links_str}
"""
        res = self.genai_client.models.generate_content(
            model=self.model_name,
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
    work_root: Path = ROOT / "workspace",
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
    workspace: str | Path = ROOT / "workspace",
    max_scan: int = 5,
    headless: bool = False,
) -> tuple[dict, Path]:
    """
    `main.py` ke liye direct helper: best campaign pick karta hai,
    uske folder mein `campaign_brief.json` save karta hai, aur `(brief_dict, work_dir)` deta hai.
    """
    scout = CampaignScout()
    briefs = scout.find_campaigns(
        limit=max_scan,
        target_url=target_url,
        headless=headless,
        skip_processed=(target_url is None),
    )
    if not briefs:
        raise RuntimeError("Koi bhi campaign inspect nahi ho paaya. Check karo Whop login active hai.")

    tasks = distribute(briefs, work_root=Path(workspace), only_suitable=True)
    if tasks:
        chosen = tasks[0]
        print(f"\n[CampaignScout] Selected Task -> {chosen.brief.campaign_name} ({chosen.work_dir})")
        return chosen.brief.model_dump(), chosen.work_dir

    # Agar koi suitable nahi mila toh top rejected brief return karo taaki main.py reason dikha sake
    fallback = distribute([briefs[0]], work_root=Path(workspace), only_suitable=False)[0]
    return fallback.brief.model_dump(), fallback.work_dir


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Find and parse Whop Content Rewards campaigns.")
    parser.add_argument("--limit", type=int, default=5, help="Max campaigns to scan")
    parser.add_argument("--url", type=str, default=None, help="Inspect one specific campaign URL")
    parser.add_argument("--headless", action="store_true", help="Run browser headless (may hit Cloudflare)")
    parser.add_argument("--include-seen", action="store_true", help="Do not skip already processed campaigns")
    args = parser.parse_args()

    scout = CampaignScout()
    briefs = scout.find_campaigns(
        limit=args.limit,
        target_url=args.url,
        headless=args.headless,
        skip_processed=not args.include_seen,
    )
    tasks = distribute(briefs, only_suitable=False)

    print(f"\nInspected {len(tasks)} campaign(s):")
    for t in tasks:
        b = t.brief
        print(
            f"- {b.campaign_name} ({b.creator_name or 'Unknown creator'})\n"
            f"  URL       : {b.campaign_url}\n"
            f"  Suitable  : {b.is_suitable} (Score {b.suitability_score}/10) {b.rejection_reason}\n"
            f"  Duration  : {b.min_duration_sec}s - {b.max_duration_sec}s | Payout: {b.payout_summary}\n"
            f"  Sources   : {b.source_urls or [b.youtube_handle] if b.youtube_handle else []}\n"
            f"  Work Dir  : {t.work_dir}"
        )


if __name__ == "__main__":
    main()