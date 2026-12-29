"""
Learner progress, saved as one small JSON file per (student, topic).

File: data/progress/<student>__<topic>.json
{
  "student": "Ali",
  "topic": "Linear Regression",
  "mastery": {"c1": 0.6, "c2": 0.2},
  "history": [
    {"concept_id": "c1", "question_id": "c1_q1", "difficulty": "easy",
     "correct": true, "mastery_before": 0.2, "mastery_after": 0.6,
     "timestamp": "2026-01-01T10:00:00"}
  ]
}
"""

import json
import re
from datetime import datetime
from pathlib import Path

PROGRESS_DIR = Path(__file__).resolve().parent.parent / "data" / "progress"


def slugify(text):
    """'Python Lists & Loops' -> 'python_lists_loops' (safe for file names)."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "unnamed"


def progress_path(student, topic, folder=None):
    folder = PROGRESS_DIR if folder is None else folder
    return Path(folder) / f"{slugify(student)}__{slugify(topic)}.json"


def new_progress(student, topic, concepts, p_init):
    """Fresh progress: every concept starts at the BKT initial mastery P(L0)."""
    return {
        "student": student,
        "topic": topic,
        "mastery": {c["id"]: p_init for c in concepts},
        "history": [],
    }


def load_progress(student, topic, concepts, p_init, folder=None):
    """Load saved progress, or start fresh if missing / unreadable."""
    path = progress_path(student, topic, folder)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Add any concept that is new since the file was saved.
        for c in concepts:
            data["mastery"].setdefault(c["id"], p_init)
        data.setdefault("history", [])
        return data
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return new_progress(student, topic, concepts, p_init)


def save_progress(progress, folder=None):
    path = progress_path(progress["student"], progress["topic"], folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    return path


def record_answer(progress, concept_id, question_id, difficulty, correct,
                  mastery_before, mastery_after):
    """Append one answer to the history and store the new mastery."""
    progress["mastery"][concept_id] = mastery_after
    progress["history"].append({
        "concept_id": concept_id,
        "question_id": question_id,
        "difficulty": difficulty,
        "correct": bool(correct),
        "mastery_before": round(mastery_before, 4),
        "mastery_after": round(mastery_after, 4),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })
    return progress


def concept_results(progress, concept_id):
    """List of True/False answers for one concept, oldest first."""
    return [h["correct"] for h in progress["history"] if h["concept_id"] == concept_id]


def asked_question_ids(progress, concept_id):
    """Question ids already asked for this concept, oldest first."""
    return [h["question_id"] for h in progress["history"] if h["concept_id"] == concept_id]
