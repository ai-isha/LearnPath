"""
Quick check that your Gemini API key works.

Usage:  python scripts/check_gemini.py
Reads GEMINI_API_KEY from .env. Prints OK or the exact error.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import gemini_client  # noqa: E402

if not gemini_client.is_available():
    print("No GEMINI_API_KEY found. Copy .env.example to .env and paste your key.")
    sys.exit(1)

data, error = gemini_client.ask_gemini_json('Return JSON: {"status": "ok"}')
if error:
    print("FAILED:", error)
    sys.exit(1)
print("OK - Gemini replied:", data)
