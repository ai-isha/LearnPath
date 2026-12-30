"""
A thin, failure-safe wrapper around Google Gemini (official google-genai SDK).

The rest of the app only calls `ask_gemini_json(prompt)`. It NEVER raises:
it returns (data, None) on success or (None, "error message") on failure,
e.g. no API key, no internet, quota exceeded, or invalid JSON.
"""

import json
import os

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY / GEMINI_MODEL from a .env file if present

DEFAULT_MODEL =  "gemini-3.5-flash-lite"
TIMEOUT_MS = 60_000  # give up after 60 seconds


def get_api_key():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return key or None


def is_available():
    """True if an API key is configured (does not check the internet)."""
    return get_api_key() is not None


def _strip_code_fences(text):
    """Gemini sometimes wraps JSON in ```json ... ``` — remove that."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    return text.strip()


def parse_json_text(text):
    """Parse model output into Python data. Returns (data, error)."""
    if not text:
        return None, "Gemini returned an empty response."
    try:
        return json.loads(_strip_code_fences(text)), None
    except json.JSONDecodeError as exc:
        return None, f"Gemini returned invalid JSON ({exc.msg})."


def ask_gemini_json(prompt, temperature=0.4):
    """Send a prompt and expect JSON back. Never raises."""
    api_key = get_api_key()
    if not api_key:
        return None, "No GEMINI_API_KEY found. Add it to the .env file."
    try:
        # Imported here so the app still starts if the package is missing.
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key,
                              http_options=types.HttpOptions(timeout=TIMEOUT_MS))
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )
        return parse_json_text(response.text)
    except Exception as exc:  # network errors, auth errors, quota, etc.
        return None, f"Gemini is unavailable right now ({type(exc).__name__}: {exc})"
