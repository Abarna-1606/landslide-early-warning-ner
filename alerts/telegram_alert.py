import os

import requests
from dotenv import load_dotenv

LEVEL_HI = {"Low": "कम", "Medium": "मध्यम", "High": "उच्च"}


def build_message(location, level, score, rain_mm, lang="en", test=False):
    """Build the alert text in English ('en') or Hindi ('hi')."""
    if lang == "hi":
        prefix = "[परीक्षण] " if test else ""
        return (
            f"{prefix}⚠️ भूस्खलन चेतावनी: {LEVEL_HI.get(level, level)} जोखिम\n"
            f"स्थान: {location}\n"
            f"जोखिम स्कोर: {score}\n"
            f"3 दिन की वर्षा: {rain_mm} मिमी\n"
            f"कृपया सावधान रहें और प्रशासन के निर्देशों का पालन करें।"
        )
    prefix = "[TEST] " if test else ""
    return (
        f"{prefix}⚠️ LANDSLIDE WARNING: {level.upper()} risk\n"
        f"Location: {location}\n"
        f"Risk score: {score}\n"
        f"3-day rainfall: {rain_mm} mm\n"
        f"Please stay alert and follow instructions from local authorities."
    )


def send_telegram(text):
    """Send one message. Returns (ok, info)."""
    load_dotenv(override=True)
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False, "Telegram token or chat id missing in .env"
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text},
            timeout=20,
        )
        if r.status_code == 200:
            return True, "sent"
        return False, f"Telegram error {r.status_code}: {r.text[:150]}"
    except Exception as e:
        return False, f"Network error: {e}"


def send_alert(location, level, score, rain_mm, languages=("en", "hi"), test=False):
    """Send the alert in each language. Returns {lang: (ok, info)}."""
    results = {}
    for lang in languages:
        text = build_message(location, level, score, rain_mm, lang, test)
        results[lang] = send_telegram(text)
    return results


if __name__ == "__main__":
    out = send_alert("Gangtok", "High", 0.88, 120, test=True)
    print(out)