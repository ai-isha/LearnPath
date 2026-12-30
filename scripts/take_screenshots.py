"""
Take real screenshots of the running app for the report and presentation.

Usage (app must already be running on port 8599):
    streamlit run app.py --server.port 8599
    python scripts/take_screenshots.py

Uses Playwright with the locally installed Google Chrome (pip install playwright).
A temporary student "Screenshot Demo" is used and its progress file is deleted at the end.
"""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
URL = "http://localhost:8599"
STUDENT = "Screenshot Demo"
TOPIC = json.loads((ROOT / "data/topics/linear_regression.json").read_text(encoding="utf-8"))


def find_question(page):
    """Identify the question on screen by matching its text with the topic JSON."""
    body = page.inner_text("[data-testid=stMain]")
    for c in TOPIC["concepts"]:
        for q in c["questions"]:
            if q["question"].splitlines()[0] in body:
                return q
    raise RuntimeError("question not found on page")


def answer(page, correct):
    q = find_question(page)
    idx = q["answer_index"] if correct else (q["answer_index"] + 1) % 4
    page.locator("[data-testid=stMain] label").filter(has_text=q["options"][idx]).first.click()
    page.get_by_role("button", name="Submit answer").click()
    page.wait_for_timeout(1500)


def click(page, name):
    page.get_by_role("button", name=name).first.click()
    page.wait_for_timeout(1500)


def shot(page, name, wait_ms=0):
    page.wait_for_timeout(wait_ms)
    # Streamlit scrolls inside its own container: go back to the top first.
    page.evaluate("document.querySelectorAll('[data-testid=stMain]').forEach(e => e.scrollTo(0, 0))")
    page.wait_for_timeout(300)
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
    print("saved", name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 1700})
        page.goto(URL)
        page.wait_for_selector("text=Welcome to LearnPath", timeout=30000)
        shot(page, "01_welcome")

        page.get_by_placeholder("e.g. Ali").fill(STUDENT)
        page.keyboard.press("Enter")
        page.wait_for_selector("text=Learning roadmap", timeout=30000)
        page.wait_for_timeout(1000)
        shot(page, "02_roadmap_start")

        click(page, "Start recommended lesson")
        page.get_by_text("Recommended videos").click()   # open the expander
        page.wait_for_timeout(6000)                      # sentence model may load
        shot(page, "03_lesson")

        click(page, "quiz me on this")
        shot(page, "04_quiz_question")
        answer(page, correct=True)
        shot(page, "05_quiz_feedback_correct")
        click(page, "Next question")
        answer(page, correct=True)
        shot(page, "06_concept_mastered", wait_ms=7000)  # let balloons finish

        click(page, "Go to next recommended lesson")
        click(page, "quiz me on this")
        answer(page, correct=False)
        click(page, "Next question")
        answer(page, correct=False)
        shot(page, "07_reexplanation")

        page.locator("[data-testid=stSidebar] label").filter(has_text="Roadmap").click()
        page.wait_for_timeout(1500)
        shot(page, "08_roadmap_progress")

        page.locator("[data-testid=stSidebar] label").filter(has_text="Dashboard").click()
        page.wait_for_timeout(2500)
        shot(page, "09_dashboard")
        browser.close()

    # Clean up the temporary student's progress file.
    (ROOT / "data/progress/screenshot_demo__linear_regression.json").unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
