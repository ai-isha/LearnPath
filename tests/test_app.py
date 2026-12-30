"""End-to-end UI tests: run the real Streamlit app headless with AppTest."""
import json

import pytest
from streamlit.testing.v1 import AppTest

from src import content, progress, videos

PAGES = ["🗺️ Roadmap", "📖 Lesson", "📝 Quiz", "📊 Dashboard"]


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(progress, "PROGRESS_DIR", tmp_path)   # don't touch real data
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)       # simulate "no Gemini"
    monkeypatch.setattr(videos, "get_model", lambda: None)    # fast fallback matcher
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.run()
    return at


def no_errors(at):
    assert not at.exception, at.exception


def test_welcome_screen_without_name(app):
    no_errors(app)
    assert "Welcome" in app.header[0].value


@pytest.mark.parametrize("topic", content.DEMO_TOPICS)
def test_every_page_renders_for_every_demo_topic(app, topic):
    app.sidebar.text_input[0].input("Test Student").run()
    app.sidebar.selectbox[0].select(topic).run()
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run()
        no_errors(app)
    assert any("Progress dashboard" in h.value for h in app.header)


def answer_current_question(at, correct):
    quiz = at.session_state.quiz
    topic_data = at.session_state.topic_data
    concept = next(c for c in topic_data["concepts"] if c["id"] == quiz["concept_id"])
    q = next(x for x in concept["questions"] if x["id"] == quiz["question_id"])
    choice = q["answer_index"] if correct else (q["answer_index"] + 1) % 4
    quiz_radio = next(r for r in at.radio if r.key and r.key.startswith("radio_"))
    quiz_radio.set_value(choice).run()
    next(b for b in at.button if b.label == "Submit answer").click().run()
    no_errors(at)
    return q


def test_quiz_updates_mastery_saves_json_and_unlocks_next(app, tmp_path):
    app.sidebar.text_input[0].input("Quiz Tester").run()
    app.sidebar.selectbox[0].select("Linear Regression").run()
    app.sidebar.radio[0].set_value(PAGES[2]).run()
    no_errors(app)
    assert app.session_state.quiz["concept_id"] == "c1"

    # First question at P(L)=0.2 must be easy.
    q = answer_current_question(app, correct=True)
    assert q["difficulty"] == "easy"
    mastery = app.session_state.progress["mastery"]["c1"]
    assert mastery == pytest.approx(0.6, abs=1e-3)

    # Progress is written to JSON.
    saved = json.loads((tmp_path / "quiz_tester__linear_regression.json").read_text(encoding="utf-8"))
    assert len(saved["history"]) == 1 and saved["history"][0]["correct"] is True

    # Second question at P(L)=0.6 must be medium; a correct answer -> mastered.
    next(b for b in app.button if b.label.startswith("Next question")).click().run()
    q = answer_current_question(app, correct=True)
    assert q["difficulty"] == "medium"
    assert app.session_state.progress["mastery"]["c1"] >= 0.85
    assert any("mastered" in s.value for s in app.success)

    # c2 is now unlocked and recommended.
    app.sidebar.radio[0].set_value(PAGES[0]).run()
    assert any("The Line Equation" in i.value for i in app.info)


def test_struggling_student_gets_reexplanation(app):
    app.sidebar.text_input[0].input("Struggler").run()
    app.sidebar.selectbox[0].select("Photosynthesis").run()
    app.sidebar.radio[0].set_value(PAGES[2]).run()
    answer_current_question(app, correct=False)
    next(b for b in app.button if b.label.startswith("Next question")).click().run()
    answer_current_question(app, correct=False)
    assert any("simpler explanation" in w.value for w in app.warning)


def test_custom_topic_without_gemini_shows_error_not_crash(app):
    app.sidebar.text_input[0].input("Explorer").run()
    app.sidebar.selectbox[0].select("➕ Other topic (uses Gemini)").run()
    app.sidebar.text_input[1].input("Quantum Knitting").run()
    next(b for b in app.button if b.label == "Create course").click().run()
    no_errors(app)
    assert any("GEMINI_API_KEY" in e.value for e in app.error)
