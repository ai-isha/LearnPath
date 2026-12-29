"""
Validation of topic content (from cache files or from Gemini).

Gemini can return incomplete or badly formed JSON, so we NEVER trust it
blindly. validate_topic() returns a list of problems; an empty list means
the content is safe to use in the app.

Expected shape:
{
  "topic": "Linear Regression",
  "concepts": [
    {
      "id": "c1",
      "name": "...",
      "prerequisites": [],                       # ids of earlier concepts
      "lesson": {"explanation": "...", "example": "...", "key_points": ["..."]},
      "simple_explanation": "...",               # used for re-explanation
      "questions": [
        {"id": "c1_q1", "difficulty": "easy", "question": "...",
         "options": ["A", "B", "C", "D"], "answer_index": 0, "explanation": "..."}
      ]
    }
  ]
}
"""

DIFFICULTIES = ("easy", "medium", "hard")


def _nonempty_str(value):
    return isinstance(value, str) and value.strip() != ""


def validate_question(q, where):
    errors = []
    if not isinstance(q, dict):
        return [f"{where}: question is not an object"]
    for key in ("id", "question", "explanation"):
        if not _nonempty_str(q.get(key)):
            errors.append(f"{where}: missing '{key}'")
    if q.get("difficulty") not in DIFFICULTIES:
        errors.append(f"{where}: difficulty must be one of {DIFFICULTIES}")
    options = q.get("options")
    if not (isinstance(options, list) and len(options) == 4
            and all(_nonempty_str(o) for o in options)):
        errors.append(f"{where}: needs exactly 4 non-empty options")
    elif len(set(options)) != 4:
        errors.append(f"{where}: options must be different")
    idx = q.get("answer_index")
    if not (isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx <= 3):
        errors.append(f"{where}: answer_index must be an integer 0-3")
    return errors


def validate_topic(data):
    """Return a list of error messages (empty list = valid)."""
    if not isinstance(data, dict):
        return ["content is not a JSON object"]
    errors = []
    if not _nonempty_str(data.get("topic")):
        errors.append("missing 'topic'")
    concepts = data.get("concepts")
    if not isinstance(concepts, list) or len(concepts) < 2:
        return errors + ["need at least 2 concepts"]

    seen_ids = set()
    for i, c in enumerate(concepts):
        where = f"concept {i + 1}"
        if not isinstance(c, dict):
            errors.append(f"{where}: not an object")
            continue
        cid = c.get("id")
        if not _nonempty_str(cid):
            errors.append(f"{where}: missing 'id'")
        elif cid in seen_ids:
            errors.append(f"{where}: duplicate id '{cid}'")
        if not _nonempty_str(c.get("name")):
            errors.append(f"{where}: missing 'name'")
        if not _nonempty_str(c.get("simple_explanation")):
            errors.append(f"{where}: missing 'simple_explanation'")

        # Prerequisites must point to EARLIER concepts -> no cycles possible,
        # and the list order is a valid beginner-first teaching order.
        prereqs = c.get("prerequisites", [])
        if not isinstance(prereqs, list):
            errors.append(f"{where}: prerequisites must be a list")
        else:
            for p in prereqs:
                if p not in seen_ids:
                    errors.append(f"{where}: prerequisite '{p}' must be an earlier concept")

        lesson = c.get("lesson")
        if not isinstance(lesson, dict):
            errors.append(f"{where}: missing 'lesson'")
        else:
            for key in ("explanation", "example"):
                if not _nonempty_str(lesson.get(key)):
                    errors.append(f"{where}: lesson missing '{key}'")
            kp = lesson.get("key_points")
            if not (isinstance(kp, list) and kp and all(_nonempty_str(k) for k in kp)):
                errors.append(f"{where}: lesson needs a non-empty 'key_points' list")

        questions = c.get("questions")
        if not isinstance(questions, list) or not questions:
            errors.append(f"{where}: needs questions")
        else:
            levels = set()
            for j, q in enumerate(questions):
                errors.extend(validate_question(q, f"{where} question {j + 1}"))
                if isinstance(q, dict):
                    levels.add(q.get("difficulty"))
            missing = set(DIFFICULTIES) - levels
            if missing:
                errors.append(f"{where}: no questions for {sorted(missing)}")

        if _nonempty_str(cid):
            seen_ids.add(cid)
    return errors
