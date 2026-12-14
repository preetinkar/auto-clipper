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
        page.goto("https://whop.com/login", wait_until="domcontentloaded")

        print("1. Open browser mein Whop login karo.")
        print("2. Login hone ke baad dashboard/content-rewards load hone do.")
        input("3. Done hone par yahan ENTER dabao (browser khud close ho jayega)... ")

        try:
            context.storage_state(path=str(PROFILE_DIR / "state.json"))
        except Exception:
            pass  # Agar user ne browser pehle hi close kar diya ho toh crash na ho
        finally:
            context.close()

    print(f"Login saved in: {PROFILE_DIR}")


if __name__ == "__main__":
    main()