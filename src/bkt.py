"""
Bayesian Knowledge Tracing (BKT) — implemented from scratch with NumPy.

WHAT IS BKT?
------------
BKT estimates the probability that a student has *mastered* a skill, using
only the sequence of right/wrong answers they give. It assumes the skill is
either "known" or "not known" (a hidden state we cannot see directly).

THE FOUR PARAMETERS
-------------------
p_init  (P(L0))  : probability the student already knows the skill before
                   answering anything.                 Our default: 0.20
p_learn (P(T))   : probability the student moves from "not known" to "known"
                   after each practice opportunity.    Our default: 0.15
p_guess (P(G))   : probability of answering correctly WITHOUT knowing the
                   skill (a lucky guess).              Our default: 0.20
p_slip  (P(S))   : probability of answering wrongly EVEN THOUGH the skill is
                   known (a careless mistake).         Our default: 0.10

THE UPDATE (done after every answer)
------------------------------------
Step 1 — Bayes' rule: use the answer as evidence.
    If correct:
        P(L | correct) = P(L)(1-S) / [ P(L)(1-S) + (1-P(L)) G ]
    If incorrect:
        P(L | wrong)   = P(L) S     / [ P(L) S     + (1-P(L)) (1-G) ]
Step 2 — Learning: the student may have learned from the practice.
        P(L_next) = P(L | answer) + (1 - P(L | answer)) * T

Small numerical example (defaults, start at 0.20, answer CORRECT):
    numerator   = 0.20 * 0.90           = 0.18
    denominator = 0.18 + 0.80 * 0.20    = 0.34
    posterior   = 0.18 / 0.34           = 0.529
    after learn = 0.529 + 0.471 * 0.15  = 0.600

A skill counts as MASTERED when P(L) >= 0.85.
"""

import numpy as np

# The mastery threshold used everywhere in the project.
MASTERY_THRESHOLD = 0.85

# Default parameters (reasonable values commonly used in BKT literature).
DEFAULT_PARAMS = {
    "p_init": 0.20,
    "p_learn": 0.15,
    "p_guess": 0.20,
    "p_slip": 0.10,
}


def predict_correct(p_mastery, params=DEFAULT_PARAMS):
    """Probability the NEXT answer will be correct.

    A student answers correctly if they know the skill and do not slip,
    OR they do not know the skill but guess correctly:
        P(correct) = P(L)(1 - S) + (1 - P(L)) G
    """
    s = params["p_slip"]
    g = params["p_guess"]
    return p_mastery * (1 - s) + (1 - p_mastery) * g


def update_mastery(p_mastery, is_correct, params=DEFAULT_PARAMS):
    """Return the new mastery probability after one answer.

    p_mastery  : current probability the skill is known (0..1)
    is_correct : True if the student answered correctly
    """
    s = params["p_slip"]
    g = params["p_guess"]
    t = params["p_learn"]

    # Step 1: Bayes' rule — how likely is "known", given what we just saw?
    if is_correct:
        numerator = p_mastery * (1 - s)
        denominator = numerator + (1 - p_mastery) * g
    else:
        numerator = p_mastery * s
        denominator = numerator + (1 - p_mastery) * (1 - g)
    posterior = numerator / denominator

    # Step 2: the student may have learned during this practice step.
    new_mastery = posterior + (1 - posterior) * t

    # Clip to avoid tiny floating-point errors outside [0, 1].
    return float(np.clip(new_mastery, 0.0, 1.0))


def is_mastered(p_mastery, threshold=MASTERY_THRESHOLD):
    """True if the mastery probability has reached the threshold."""
    return p_mastery >= threshold


def trace_sequence(answers, params=DEFAULT_PARAMS):
    """Run BKT over a whole answer sequence.

    answers: list/array of 0 (wrong) and 1 (correct).
    Returns two NumPy arrays of the same length as `answers`:
        predictions[i] = P(correct) predicted BEFORE answer i
        masteries[i]   = P(mastery) AFTER answer i
    """
    p = params["p_init"]
    predictions = np.zeros(len(answers))
    masteries = np.zeros(len(answers))
    for i, answer in enumerate(answers):
        predictions[i] = predict_correct(p, params)
        p = update_mastery(p, bool(answer), params)
        masteries[i] = p
    return predictions, masteries


def log_likelihood(sequences, params):
    """How well do these parameters explain the observed answers?

    sequences: list of equal-length answer lists (0/1), one per student.
    For each answer we take log(P(what actually happened)).
    Higher (closer to 0) is better.
    """
    eps = 1e-9  # avoid log(0)
    s, g, t = params["p_slip"], params["p_guess"], params["p_learn"]

    # sequences: 2-D array, one row per student, one column per question.
    # We process ALL students at once (NumPy vectorisation) for speed;
    # the maths is exactly the same as update_mastery().
    answers = np.asarray(sequences, dtype=float)
    p = np.full(answers.shape[0], params["p_init"])
    total = 0.0
    for col in range(answers.shape[1]):
        correct = answers[:, col]
        pred = p * (1 - s) + (1 - p) * g                 # P(correct)
        prob_observed = np.where(correct == 1, pred, 1 - pred)
        total += np.sum(np.log(np.clip(prob_observed, eps, 1.0)))
        # Bayes update (correct and wrong cases chosen per student)
        post_c = p * (1 - s) / (p * (1 - s) + (1 - p) * g)
        post_w = p * s / (p * s + (1 - p) * (1 - g))
        posterior = np.where(correct == 1, post_c, post_w)
        p = posterior + (1 - posterior) * t              # learning step
    return float(total)


def fit_params(sequences, grid_steps=None):
    """Simple parameter fitting with a grid search.

    We try many combinations of (p_init, p_learn, p_guess, p_slip) and keep the
    one with the highest log-likelihood on the given answer sequences.

    Guess and slip are kept below 0.5. Otherwise the model could flip meaning
    (e.g. "knowing" the skill would make you answer *worse*).
    """
    if grid_steps is None:
        grid_steps = {
            "p_init": np.arange(0.05, 0.96, 0.10),   # 0.05, 0.15, ... 0.95
            "p_learn": np.arange(0.05, 0.51, 0.05),  # 0.05 ... 0.50
            "p_guess": np.arange(0.05, 0.46, 0.05),  # 0.05 ... 0.45
            "p_slip": np.arange(0.05, 0.46, 0.05),   # 0.05 ... 0.45
        }

    best_params = None
    best_ll = -np.inf
    for p_init in grid_steps["p_init"]:
        for p_learn in grid_steps["p_learn"]:
            for p_guess in grid_steps["p_guess"]:
                for p_slip in grid_steps["p_slip"]:
                    params = {
                        "p_init": float(p_init),
                        "p_learn": float(p_learn),
                        "p_guess": float(p_guess),
                        "p_slip": float(p_slip),
                    }
                    ll = log_likelihood(sequences, params)
                    if ll > best_ll:
                        best_ll = ll
                        best_params = params
    # Round so the printed values are easy to read.
    best_params = {k: round(v, 2) for k, v in best_params.items()}
    return best_params, best_ll


def simulate_student(params, n_questions, rng):
    """Generate one fake student's answers using the BKT story itself.

    Returns (answers, true_states) where true_states[i] is 1 if the student
    truly knew the skill when answering question i. We can only know this
    because the student is simulated — this lets us check BKT's estimates.
    """
    knows = rng.random() < params["p_init"]
    answers, true_states = [], []
    for _ in range(n_questions):
        if knows:
            correct = rng.random() >= params["p_slip"]   # know it -> may slip
        else:
            correct = rng.random() < params["p_guess"]   # don't know -> may guess
        answers.append(int(correct))
        true_states.append(int(knows))
        # After practising, a student who did not know may learn.
        if not knows and rng.random() < params["p_learn"]:
            knows = True
    return answers, true_states
