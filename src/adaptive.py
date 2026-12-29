"""
Adaptive learning rules — simple, explainable, and driven by BKT mastery.

1. choose_difficulty : low mastery -> easy, medium mastery -> medium, high -> hard
2. eligible concepts : a concept is unlocked when all its prerequisites are mastered
3. recommend_next    : among unlocked, not-yet-mastered concepts, pick the WEAKEST
4. needs_reexplain   : the student is struggling -> show a simpler explanation
"""

from src.bkt import MASTERY_THRESHOLD

# Mastery cut-offs for difficulty selection.
EASY_BELOW = 0.40
MEDIUM_BELOW = 0.70


def choose_difficulty(p_mastery):
    """Pick the question difficulty from the current mastery estimate."""
    if p_mastery < EASY_BELOW:
        return "easy"
    if p_mastery < MEDIUM_BELOW:
        return "medium"
    return "hard"


def is_unlocked(concept, mastery):
    """A concept is unlocked when every prerequisite has reached mastery."""
    return all(mastery.get(pre, 0.0) >= MASTERY_THRESHOLD
               for pre in concept.get("prerequisites", []))


def concept_status(concept, mastery):
    """Return 'mastered', 'unlocked' or 'locked' for display in the roadmap."""
    if mastery.get(concept["id"], 0.0) >= MASTERY_THRESHOLD:
        return "mastered"
    if is_unlocked(concept, mastery):
        return "unlocked"
    return "locked"


def recommend_next(concepts, mastery):
    """Recommend the weakest eligible concept.

    Eligible = unlocked AND not yet mastered.
    Ties are broken by roadmap order (earlier concepts first), which is the
    beginner-first order. Returns None when everything is mastered.
    """
    eligible = [c for c in concepts if concept_status(c, mastery) == "unlocked"]
    if not eligible:
        return None
    # min() keeps the first item on ties, so roadmap order breaks ties.
    return min(eligible, key=lambda c: mastery.get(c["id"], 0.0))


def needs_reexplain(recent_results, p_mastery, min_attempts=2):
    """Decide whether to show a simpler re-explanation.

    recent_results: list of True/False for this concept, oldest first.
    Struggling means: the last two answers were both wrong, OR mastery is
    still very low (< 0.30) after at least `min_attempts` answers.
    """
    if len(recent_results) >= 2 and not recent_results[-1] and not recent_results[-2]:
        return True
    return len(recent_results) >= min_attempts and p_mastery < 0.30


def pick_question(questions, difficulty, asked_ids):
    """Pick a question of the requested difficulty, preferring unseen ones.

    Falls back to any difficulty if none exist at that level, and allows
    repeats once every question has been seen.
    """
    pool = [q for q in questions if q["difficulty"] == difficulty] or list(questions)
    unseen = [q for q in pool if q["id"] not in asked_ids]
    if unseen:
        return unseen[0]
    # All seen: repeat the one asked longest ago.
    for qid in asked_ids:
        for q in pool:
            if q["id"] == qid:
                return q
    return pool[0] if pool else None
