"""Gemini must never crash the app. These tests run fully offline."""
from src import content, gemini_client


def test_parse_json_text_handles_code_fences_and_garbage():
    assert gemini_client.parse_json_text('```json\n{"a": 1}\n```') == ({"a": 1}, None)
    data, err = gemini_client.parse_json_text("not json at all")
    assert data is None and "invalid JSON" in err
    data, err = gemini_client.parse_json_text("")
    assert data is None and err


def test_no_api_key_returns_error_not_exception(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    data, err = gemini_client.ask_gemini_json("hello")
    assert data is None and "GEMINI_API_KEY" in err


def test_network_failure_returns_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    from google import genai

    class BrokenClient:
        def __init__(self, *a, **k):
            raise ConnectionError("no internet")

    monkeypatch.setattr(genai, "Client", BrokenClient)
    data, err = gemini_client.ask_gemini_json("hello")
    assert data is None and "unavailable" in err


def test_demo_topics_load_offline(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    for topic in content.DEMO_TOPICS:
        data, err, source = content.get_topic(topic)
        assert err is None and source == "demo" and len(data["concepts"]) == 5


def test_unknown_topic_without_gemini_gives_friendly_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    data, err, source = content.get_topic("Quantum Knitting 12345")
    assert data is None and err and source == "gemini"


def test_invalid_gemini_output_is_rejected(monkeypatch):
    monkeypatch.setattr(gemini_client, "ask_gemini_json",
                        lambda prompt, temperature=0.4: ({"topic": "X", "concepts": []}, None))
    data, err = content.generate_topic("Some New Topic")
    assert data is None and "validation" in err


def test_valid_gemini_output_is_saved(monkeypatch, tmp_path):
    good, _, _ = content.get_topic("Photosynthesis")
    monkeypatch.setattr(gemini_client, "ask_gemini_json", lambda prompt, temperature=0.4: (good, None))
    monkeypatch.setattr(content, "GENERATED_DIR", tmp_path)
    data, err = content.generate_topic("Plant Food")
    assert err is None and (tmp_path / "plant_food.json").exists()


def test_reexplanation_falls_back_to_cached(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    concept = {"name": "Slope", "simple_explanation": "cached text"}
    assert content.get_reexplanation("Linear Regression", concept) == ("cached text", "cached")
