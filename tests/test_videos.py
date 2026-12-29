import numpy as np
import pytest

from src import videos


def test_cosine_similarity():
    sims = videos.cosine_similarity([1, 0], [[1, 0], [0, 1], [-1, 0]])
    assert sims == pytest.approx([1.0, 0.0, -1.0])


def test_jaccard_similarity():
    assert videos.jaccard_similarity("linear regression", "regression line") == pytest.approx(1 / 3)
    assert videos.jaccard_similarity("", "abc") == 0.0


def test_csv_has_verified_columns():
    df = videos.load_videos()
    assert len(df) >= 10
    assert df["url"].str.startswith("https://www.youtube.com/watch?v=").all()
    assert set(df["topic"]) == {"Linear Regression", "Photosynthesis", "Python Lists and Loops"}


def test_recommend_videos_for_demo_topic_stays_on_topic(monkeypatch):
    monkeypatch.setattr(videos, "get_model", lambda: None)  # force fast fallback
    recs, method = videos.recommend_videos("Photosynthesis", "The Calvin Cycle")
    assert method == "word-overlap" and len(recs) == 2
    df = videos.load_videos()
    photo_titles = set(df[df["topic"] == "Photosynthesis"]["title"])
    assert all(r["title"] in photo_titles for r in recs)


def test_unrelated_topic_gets_no_videos(monkeypatch):
    monkeypatch.setattr(videos, "get_model", lambda: None)
    recs, _ = videos.recommend_videos("Medieval Poetry", "Sonnets")
    assert recs == []
