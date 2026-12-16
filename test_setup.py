import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from groq import Groq

load_dotenv(Path(__file__).resolve().parent / ".env")


def check_setup():
    for tool in ["ffmpeg","ffprobe","yt-dlp"]:
        path = shutil.which(tool)
        if not path:
            print(f"[FAIL] {tool} system PATH mein nahi mila. Pehle isko install karo.")
            return
        print(f"[OK] {tool}: {path}")

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not groq_key.startswith("gsk_"):
        print("[FAIL] GROQ_API_KEY missing hai ya 'gsk_' se start nahi ho rahi.")
        return
    if not (gemini_key.startswith("AQ.") or gemini_key.startswith("AIza")):
        print("[FAIL] GEMINI_API_KEY missing hai ya format galat hai.")
        return
    if gemini_key.startswith("AQ.") and len(gemini_key) < 40:
        print("[FAIL] GEMINI_API_KEY adhoori lag rahi hai — AI Studio ke detail view se 'Copy key' use karo.")
        return
    print("[OK] Dono keys .env se load ho gayi.")

    try:
        Groq().models.list()
        print("[OK] Groq API connected!")
    except Exception as e:
        print(f"[FAIL] Groq API error: {e}")
        return

    try:
        with genai.Client() as gemini_client:
            res = gemini_client.models.generate_content(
                model="gemini-3.8-flash",
                contents="Reply with one word: READY",
            )
        print(f"[OK] Gemini API connected! Response: {res.text.strip()}")
    except Exception as e:
        print(f"[FAIL] Gemini API error: {e}")
        return

    print("\nSab kuch 100% ready hai! Ab main.py chala sakte ho.")


if __name__ == "__main__":
    check_setup()