"""
Video recommendations from a small, manually curated CSV (data/videos.csv).

Every video in the CSV was checked to exist (YouTube oEmbed lookup) and its
title copied exactly. The `keywords` column was written by us by hand.

HOW MATCHING WORKS
------------------
1. Turn text into vectors ("embeddings") with a Sentence Transformer model
   (all-MiniLM-L6-v2). Texts with similar meaning get similar vectors.
2. Compare the concept text with each video text using COSINE SIMILARITY:
       cos(a, b) = (a · b) / (|a| |b|)     -> 1 = same direction, 0 = unrelated
3. Recommend the most similar videos.

If the model cannot be loaded (e.g. no internet on the very first run), we
fall back to simple word overlap (Jaccard similarity), so the feature still
works and the app never crashes.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

VIDEOS_CSV = Path(__file__).resolve().parent.parent / "data" / "videos.csv"
MODEL_NAME = "all-MiniLM-L6-v2"
# For topics that are NOT in the CSV we only show a video if it is clearly
# related; otherwise we show nothing rather than a random video.
OTHER_TOPIC_MIN_SIMILARITY = 0.5

_model = None
_model_failed = False


def load_videos(path=VIDEOS_CSV):
    try:
        df = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.ParserError):
        return pd.DataFrame(columns=["video_id", "title", "channel", "topic", "keywords", "url"])
    df["text"] = df["title"].fillna("") + ". " + df["keywords"].fillna("")
    return df


def get_model():
    """Load the sentence model once. Returns None if unavailable."""
    global _model, _model_failed
    if _model is None and not _model_failed:
        try:
            from sentence_transformers import SentenceTransformer
            try:
                # Use the copy already on disk (fast, works offline).
                _model = SentenceTransformer(MODEL_NAME, local_files_only=True)
            except Exception:
                # First run: download the model (~90 MB) once.
                _model = SentenceTransformer(MODEL_NAME)
        except Exception:
            _model_failed = True
    return _model


def cosine_similarity(query_vec, matrix):
    """Cosine similarity between one vector and each row of a matrix."""
    query_vec = np.asarray(query_vec, dtype=float)
    matrix = np.asarray(matrix, dtype=float)
    dot = matrix @ query_vec
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec)
    return dot / np.where(norms == 0, 1e-12, norms)


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard_similarity(a, b):
    """Fallback: shared words / all words. 'linear regression' vs 'regression line' -> 1/3."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def similarity_scores(query, texts):
    """Return (scores, method_name)."""
    model = get_model()
    if model is not None:
        vectors = model.encode([query] + list(texts))
        return cosine_similarity(vectors[0], vectors[1:]), "sentence-transformer"
    return np.array([jaccard_similarity(query, t) for t in texts]), "word-overlap"


def recommend_videos(topic, concept_name, top_k=2, videos=None):
    """Return (list of video dicts with a 'score', method_name)."""
    df = load_videos() if videos is None else videos
    if df.empty:
        return [], "none"
    same_topic = df[df["topic"].str.lower() == topic.lower()]
    candidates = same_topic if not same_topic.empty else df

    scores, method = similarity_scores(f"{topic}: {concept_name}", candidates["text"].tolist())
    candidates = candidates.assign(score=np.round(scores, 3)).sort_values("score", ascending=False)
    if same_topic.empty:
        candidates = candidates[candidates["score"] >= OTHER_TOPIC_MIN_SIMILARITY]
    cols = ["title", "channel", "url", "score"]
    return candidates[cols].head(top_k).to_dict("records"), method
