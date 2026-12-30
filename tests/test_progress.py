from src import progress

CONCEPTS = [{"id": "c1"}, {"id": "c2"}]


def test_slugify():
    assert progress.slugify("Python Lists & Loops!") == "python_lists_loops"
    assert progress.slugify("   ") == "unnamed"


def test_save_and_load_roundtrip(tmp_path):
    p = progress.new_progress("Ali", "Photosynthesis", CONCEPTS, 0.2)
    progress.record_answer(p, "c1", "c1_q1", "easy", True, 0.2, 0.6)
    progress.save_progress(p, folder=tmp_path)
    loaded = progress.load_progress("Ali", "Photosynthesis", CONCEPTS, 0.2, folder=tmp_path)
    assert loaded["mastery"]["c1"] == 0.6
    assert loaded["mastery"]["c2"] == 0.2
    assert len(loaded["history"]) == 1
    assert progress.concept_results(loaded, "c1") == [True]
    assert progress.asked_question_ids(loaded, "c1") == ["c1_q1"]


def test_missing_or_corrupt_file_starts_fresh(tmp_path):
    fresh = progress.load_progress("Sara", "X", CONCEPTS, 0.2, folder=tmp_path)
    assert fresh["history"] == [] and fresh["mastery"] == {"c1": 0.2, "c2": 0.2}
    progress.progress_path("Sara", "X", tmp_path).write_text("{not json", encoding="utf-8")
    again = progress.load_progress("Sara", "X", CONCEPTS, 0.2, folder=tmp_path)
    assert again["history"] == []
