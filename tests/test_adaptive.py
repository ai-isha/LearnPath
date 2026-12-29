from src import adaptive

CONCEPTS = [
    {"id": "c1", "prerequisites": []},
    {"id": "c2", "prerequisites": ["c1"]},
    {"id": "c3", "prerequisites": ["c1"]},
    {"id": "c4", "prerequisites": ["c2", "c3"]},
]


def test_choose_difficulty():
    assert adaptive.choose_difficulty(0.1) == "easy"
    assert adaptive.choose_difficulty(0.39) == "easy"
    assert adaptive.choose_difficulty(0.4) == "medium"
    assert adaptive.choose_difficulty(0.69) == "medium"
    assert adaptive.choose_difficulty(0.7) == "hard"


def test_only_first_concept_unlocked_at_start():
    mastery = {c["id"]: 0.2 for c in CONCEPTS}
    statuses = [adaptive.concept_status(c, mastery) for c in CONCEPTS]
    assert statuses == ["unlocked", "locked", "locked", "locked"]
    assert adaptive.recommend_next(CONCEPTS, mastery)["id"] == "c1"


def test_recommend_weakest_eligible():
    mastery = {"c1": 0.9, "c2": 0.6, "c3": 0.3, "c4": 0.1}
    # c2 and c3 are eligible; c3 is weaker. c4 is weaker still but locked.
    assert adaptive.recommend_next(CONCEPTS, mastery)["id"] == "c3"


def test_tie_broken_by_roadmap_order():
    mastery = {"c1": 0.9, "c2": 0.2, "c3": 0.2, "c4": 0.2}
    assert adaptive.recommend_next(CONCEPTS, mastery)["id"] == "c2"


def test_all_mastered_returns_none():
    assert adaptive.recommend_next(CONCEPTS, {c["id"]: 0.95 for c in CONCEPTS}) is None


def test_needs_reexplain():
    assert adaptive.needs_reexplain([True, False, False], 0.5)
    assert not adaptive.needs_reexplain([False, True], 0.5)
    assert adaptive.needs_reexplain([True, False], 0.25)
    assert not adaptive.needs_reexplain([False], 0.1)  # too early to judge


def test_pick_question_prefers_unseen_and_matching_difficulty():
    qs = [{"id": "e1", "difficulty": "easy"}, {"id": "e2", "difficulty": "easy"},
          {"id": "h1", "difficulty": "hard"}]
    assert adaptive.pick_question(qs, "easy", [])["id"] == "e1"
    assert adaptive.pick_question(qs, "easy", ["e1"])["id"] == "e2"
    assert adaptive.pick_question(qs, "easy", ["e1", "e2"])["id"] == "e1"
    assert adaptive.pick_question(qs, "medium", [])["id"] == "e1"  # fallback pool
