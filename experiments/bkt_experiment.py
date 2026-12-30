"""
Simulated-student experiment: does our BKT implementation actually work?

Why simulate? With simulated students we KNOW the true hidden state
("knows the skill" or not) at every step, so we can check BKT's estimates.
Real students would never tell us this.

Steps
1. Choose "true" BKT parameters and simulate 400 students x 15 questions.
2. Split: 300 training students, 100 test students.
3. Fit BKT parameters on the training students (grid search).
4. On test students, compare three ways of predicting the next answer:
     a) BKT with fitted parameters
     b) BKT with our app's default parameters (no fitting)
     c) Baseline: always predict the overall training accuracy
   using accuracy, AUC and log-loss.
5. Check mastery detection: is "P(L) >= 0.85" agreeing with the true state?
6. Save metrics (JSON) and plots (PNG) to results/.

Run:  python experiments/bkt_experiment.py
Everything is seeded, so re-running gives the same numbers.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files without opening windows
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import bkt  # noqa: E402

RESULTS = ROOT / "results"
SEED = 42
N_STUDENTS = 400
N_TRAIN = 300
N_QUESTIONS = 15
TRUE_PARAMS = {"p_init": 0.25, "p_learn": 0.20, "p_guess": 0.25, "p_slip": 0.10}


# ---------- metrics (written by hand so they are easy to explain) ----------
def accuracy(y_true, y_prob):
    """Share of answers where (prob >= 0.5) matches what really happened."""
    return float(np.mean((y_prob >= 0.5) == (y_true == 1)))


def log_loss(y_true, y_prob):
    """Average -log(probability given to what really happened). Lower = better."""
    p = np.clip(y_prob, 1e-9, 1 - 1e-9)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def auc(y_true, y_prob):
    """Area under the ROC curve via the rank (Mann-Whitney) formula.

    AUC = probability that a random correct answer received a higher
    predicted score than a random wrong answer. 0.5 = guessing, 1.0 = perfect.
    """
    order = np.argsort(y_prob)
    ranks = np.empty(len(y_prob))
    ranks[order] = np.arange(1, len(y_prob) + 1)
    # Give tied scores the average of their ranks.
    for value in np.unique(y_prob):
        tied = y_prob == value
        ranks[tied] = ranks[tied].mean()
    n_pos = np.sum(y_true == 1)
    n_neg = len(y_true) - n_pos
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate(y_true, y_prob):
    return {"accuracy": round(accuracy(y_true, y_prob), 4),
            "auc": round(auc(y_true, y_prob), 4),
            "log_loss": round(log_loss(y_true, y_prob), 4)}


# ---------------------------------------------------------------------------
def main():
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Simulate students
    answers, states = [], []
    for _ in range(N_STUDENTS):
        a, s = bkt.simulate_student(TRUE_PARAMS, N_QUESTIONS, rng)
        answers.append(a)
        states.append(s)
    answers, states = np.array(answers), np.array(states)
    train, test = answers[:N_TRAIN], answers[N_TRAIN:]
    test_states = states[N_TRAIN:]

    # 2. Fit parameters on training students only
    fitted, train_ll = bkt.fit_params(train.tolist())
    print("True parameters:  ", TRUE_PARAMS)
    print("Fitted parameters:", fitted)

    # 3. Predict every test answer (prediction made BEFORE seeing the answer)
    def predict_all(params):
        preds, masts = zip(*(bkt.trace_sequence(seq, params) for seq in test))
        return np.array(preds), np.array(masts)

    fitted_preds, fitted_mastery = predict_all(fitted)
    default_preds, _ = predict_all(bkt.DEFAULT_PARAMS)
    baseline_preds = np.full(test.shape, train.mean())

    y = test.flatten()
    prediction_metrics = {
        "bkt_fitted": evaluate(y, fitted_preds.flatten()),
        "bkt_default_params": evaluate(y, default_preds.flatten()),
        "baseline_constant": evaluate(y, baseline_preds.flatten()),
    }

    # 4. Mastery detection vs the TRUE hidden state.
    # fitted_mastery[i, t] is P(L) after answer t, i.e. belief about the state
    # at the NEXT step, so compare it with the true state at step t+1.
    est = (fitted_mastery[:, :-1] >= bkt.MASTERY_THRESHOLD).flatten()
    truth = (test_states[:, 1:] == 1).flatten()
    tp = int(np.sum(est & truth))
    fp = int(np.sum(est & ~truth))
    fn = int(np.sum(~est & truth))
    tn = int(np.sum(~est & ~truth))
    mastery_metrics = {
        "accuracy": round((tp + tn) / len(est), 4),
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "confusion_matrix": {"true_positive": tp, "false_positive": fp,
                             "false_negative": fn, "true_negative": tn},
    }

    # How many questions until a student is DECLARED mastered vs truly learned
    declared, learned = [], []
    for i in range(len(test)):
        d = np.argmax(fitted_mastery[i] >= bkt.MASTERY_THRESHOLD) + 1 \
            if (fitted_mastery[i] >= bkt.MASTERY_THRESHOLD).any() else None
        l = int(np.argmax(test_states[i] == 1)) + 1 if test_states[i].any() else None
        if d is not None:
            declared.append(int(d))
        if l is not None:
            learned.append(l)

    results = {
        "setup": {"seed": SEED, "n_students": N_STUDENTS, "n_train": N_TRAIN,
                  "n_test": N_STUDENTS - N_TRAIN, "questions_per_student": N_QUESTIONS,
                  "mastery_threshold": bkt.MASTERY_THRESHOLD,
                  "true_params": TRUE_PARAMS, "default_params": bkt.DEFAULT_PARAMS},
        "fitted_params": fitted,
        "train_log_likelihood": round(train_ll, 2),
        "parameter_abs_error": {k: round(abs(fitted[k] - TRUE_PARAMS[k]), 3) for k in TRUE_PARAMS},
        "next_answer_prediction_test": prediction_metrics,
        "mastery_detection_test": mastery_metrics,
        "test_students_declared_mastered": len(declared),
        "avg_question_declared_mastered": round(float(np.mean(declared)), 2) if declared else None,
        "test_students_truly_learned": len(learned),
        "avg_question_truly_learned": round(float(np.mean(learned)), 2) if learned else None,
        "test_overall_correct_rate": round(float(test.mean()), 4),
    }
    (RESULTS / "experiment_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    make_plots(results, fitted_mastery, test, test_states)
    print(f"\nSaved metrics and plots to {RESULTS}")


def make_plots(results, mastery, test, states):
    # Plot 1: true vs fitted parameters
    keys = list(TRUE_PARAMS)
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, [TRUE_PARAMS[k] for k in keys], 0.4, label="True (used to simulate)")
    ax.bar(x + 0.2, [results["fitted_params"][k] for k in keys], 0.4, label="Fitted (grid search)")
    ax.set_xticks(x, keys)
    ax.set_ylabel("Probability")
    ax.set_title("BKT parameter recovery on simulated students")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "parameter_recovery.png", dpi=150)
    plt.close(fig)

    # Plot 2: model comparison
    pm = results["next_answer_prediction_test"]
    names = ["BKT fitted", "BKT default", "Baseline"]
    models = ["bkt_fitted", "bkt_default_params", "baseline_constant"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, metric, better in zip(axes, ["accuracy", "auc", "log_loss"],
                                  ["higher", "higher", "lower"]):
        vals = [pm[m][metric] for m in models]
        bars = ax.bar(names, vals, color=["#2a9d8f", "#8ab17d", "#bbbbbb"])
        ax.bar_label(bars, fmt="%.3f")
        ax.set_title(f"{metric} ({better} is better)")
        ax.set_ylim(0, max(vals) * 1.2)
    fig.suptitle("Predicting the next answer on 100 test students")
    fig.tight_layout()
    fig.savefig(RESULTS / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 3: mastery trajectories for three example test students, chosen
    # automatically to show different cases (not cherry-picked by hand).
    first_known = [int(np.argmax(s)) if s.any() else N_QUESTIONS for s in states]
    knew_at_start = next(i for i, k in enumerate(first_known) if k == 0)
    learned_midway = next(i for i, k in enumerate(first_known) if 3 <= k <= 7)
    learned_late = max(range(len(states)), key=lambda i: first_known[i])
    examples = [(knew_at_start, "knew it from the start"),
                (learned_midway, "learned part-way"),
                (learned_late, "learned latest / never")]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (i, label) in zip(axes, examples):
        steps = np.arange(1, N_QUESTIONS + 1)
        # Belief BEFORE question t = P(L0) for t=1, otherwise P(L) after t-1.
        # This lines up with the true state at the moment question t is answered.
        before = np.concatenate([[results["fitted_params"]["p_init"]], mastery[i][:-1]])
        ax.plot(steps, before, marker="o", label="BKT estimate P(L) before answering")
        ax.plot(steps, states[i], drawstyle="steps-mid", linestyle="--", color="grey",
                label="True state (1 = knows)")
        ax.axhline(bkt.MASTERY_THRESHOLD, color="red", linewidth=0.8, label="Threshold 0.85")
        for s, a in zip(steps, test[i]):
            ax.text(s, -0.12, "✓" if a else "✗", ha="center",
                    color="green" if a else "red", fontsize=9)
        ax.set_title(f"Test student #{i + 1} ({label})", fontsize=10)
        ax.set_xlabel("Question number")
        ax.set_ylim(-0.2, 1.05)
    axes[0].set_ylabel("Probability")
    axes[0].legend(fontsize=7, loc="center right")
    fig.suptitle("BKT mastery estimate vs the true hidden state")
    fig.tight_layout()
    fig.savefig(RESULTS / "mastery_trajectories.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
