import copy

from src.content import DEMO_TOPICS, TOPICS_DIR, _load_json
from src.progress import slugify
from src.validation import validate_topic


def demo(topic="Linear Regression"):
    return _load_json(TOPICS_DIR / f"{slugify(topic)}.json")


def test_all_demo_topics_are_valid():
    for topic in DEMO_TOPICS:
        assert validate_topic(demo(topic)) == [], topic


def test_rejects_non_dict_and_empty():
    assert validate_topic("hello")
    assert validate_topic({"topic": "x", "concepts": []})


def test_rejects_bad_answer_index():
    data = copy.deepcopy(demo())
    data["concepts"][0]["questions"][0]["answer_index"] = 7
    assert any("answer_index" in e for e in validate_topic(data))


def test_rejects_wrong_number_of_options():
    data = copy.deepcopy(demo())
    data["concepts"][0]["questions"][0]["options"] = ["a", "b"]
    assert any("4" in e for e in validate_topic(data))


def test_rejects_forward_prerequisite():
    data = copy.deepcopy(demo())
    data["concepts"][0]["prerequisites"] = ["c3"]
    assert any("earlier" in e for e in validate_topic(data))


def test_rejects_missing_difficulty_level():
    data = copy.deepcopy(demo())
    c = data["concepts"][0]
    c["questions"] = [q for q in c["questions"] if q["difficulty"] != "hard"]
    assert any("hard" in e for e in validate_topic(data))
