from pathlib import Path
from playwright.sync_api import sync_playwright

PROFILE_DIR = Path(__file__).resolve().parent / "browser_profile"


def main() -> None:
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            str(PROFILE_DIR),
            channel="chrome",
            headless=False,
            no_viewport=True,
            ignore_default_args=["--enable-automation"],
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-gpu",
                "--start-maximized",
            ],
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto("https://whop.com/contentrewards/exp_rcUANsVWH01aPZ/app/", wait_until="domcontentloaded")

        # Tab 2: ContentRewards direct login ke liye
        cr_page = context.new_page()
        cr_page.goto("https://contentrewards.com/c/campaigns/43c7d7af-dc09-44cd-a88a-72dfc9d61a30", wait_until="domcontentloaded")

        input("\nTab 1 (Whop) aur Tab 2 (ContentRewards -> Sign in with Whop) dono mein login karo, phir YAHAN Enter dabao...")

        try:
            context.storage_state(path=str(PROFILE_DIR / "state.json"))
        except Exception:
            pass  # Agar user ne browser pehle hi close kar diya ho toh crash na ho
        finally:
            context.close()

    print(f"Login saved in: {PROFILE_DIR}")


if __name__ == "__main__":
    main()