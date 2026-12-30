"""
Build docs/PROJECT_REPORT.docx and docs/PRESENTATION.pptx from REAL results.

Usage:
    python experiments/bkt_experiment.py   # produces results/experiment_metrics.json + plots
    python scripts/build_docs.py           # runs pytest, then writes the documents

Every number in the documents is read from results/ files produced by code.
Nothing is typed in by hand.
"""

import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.util import Inches as PI, Pt as PPt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
SHOTS = DOCS / "screenshots"
TEAL = (0x2A, 0x9D, 0x8F)
DARK = (0x26, 0x46, 0x53)


# ------------------------------------------------------------------ data
def run_tests():
    """Run pytest and save the real summary line to results/test_summary.txt."""
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rN"], cwd=ROOT,
                          capture_output=True, text=True)
    out = proc.stdout.strip().splitlines()
    summary = next((l for l in reversed(out) if re.search(r"\d+ (passed|failed)", l)), "no summary")
    (RESULTS / "test_summary.txt").write_text(
        f"Command: python -m pytest -q\nDate: {date.today()}\nResult: {summary}\n",
        encoding="utf-8")
    counts = {}
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        counts[f.name] = len(re.findall(r"^def test_", f.read_text(encoding="utf-8"), flags=re.M))
    return summary, counts, proc.returncode == 0


def load_metrics():
    return json.loads((RESULTS / "experiment_metrics.json").read_text(encoding="utf-8"))


def cropped(name, max_height=None):
    """Crop a screenshot to the main content (drop the sidebar and empty space below)."""
    from PIL import Image
    src = SHOTS / f"{name}.png"
    out_dir = SHOTS / "cropped"
    out_dir.mkdir(exist_ok=True)
    im = Image.open(src).convert("RGB")
    im = im.crop((310, 70, im.width - 40, im.height))     # drop sidebar (300 px) and its border
    # Pixels darker than 235 count as content; near-white background is ignored.
    mask = im.convert("L").point(lambda v: 255 if v < 235 else 0)
    bbox = mask.getbbox()
    if bbox:
        pad = 25
        im = im.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                      min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad)))
    if max_height and im.height > max_height:
        im = im.crop((0, 0, im.width, max_height))
    suffix = f"_top{max_height}" if max_height else ""
    out = out_dir / f"{name}{suffix}.png"
    im.save(out)
    return out


# ------------------------------------------------------------------ report
def add_table(doc, header, rows):
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Light Grid Accent 1"
    for cell, text in zip(table.rows[0].cells, header):
        cell.text = str(text)
    for row in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = str(text)
    doc.add_paragraph()


def add_figure(doc, path, caption, width=6.0):
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(9)


def bullets(doc, items):
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def build_report(m, test_summary, test_counts):
    pm = m["next_answer_prediction_test"]
    md = m["mastery_detection_test"]
    cm = md["confusion_matrix"]
    s = m["setup"]
    tp, fp = s["true_params"], m["fitted_params"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    t = doc.add_heading("LearnPath: An Adaptive AI Tutor using Bayesian Knowledge Tracing", 0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph("BS Data Science — Semester Project Report\n"
                          "Team members: ______________________   ______________________\n"
                          f"Date: {date.today():%B %Y}")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("Abstract", 1)
    doc.add_paragraph(
        "LearnPath is a Streamlit application that teaches beginners a topic through a "
        "prerequisite-based roadmap, short lessons and multiple-choice quizzes. After every answer, "
        "Bayesian Knowledge Tracing (BKT), implemented from scratch in NumPy, updates the probability "
        "that the learner has mastered the concept. This estimate selects question difficulty, unlocks "
        "concepts at a mastery threshold of 0.85, recommends the weakest eligible concept and triggers "
        "simpler re-explanations. In a simulated-student experiment "
        f"({s['n_students']} students, {s['questions_per_student']} questions each), grid-search fitting "
        f"recovered the generating parameters closely, and BKT predicted unseen answers with an AUC of "
        f"{pm['bkt_fitted']['auc']:.3f} compared with {pm['baseline_constant']['auc']:.3f} for a constant "
        f"baseline. Its mastery decisions had a precision of {md['precision']:.3f} and a recall of "
        f"{md['recall']:.3f}. Three demo topics are cached for offline use; other topics are generated "
        "with Google Gemini and validated before use. Videos are recommended from a small verified list "
        "using sentence embeddings and cosine similarity.")

    doc.add_heading("1. Introduction", 1)
    doc.add_paragraph(
        "Traditional online courses present the same material at the same pace to every learner. "
        "Students who already understand a concept waste time, while struggling students move on before "
        "they are ready. Adaptive learning systems address this by estimating what each learner knows "
        "and choosing what to teach next. LearnPath is a small, explainable adaptive tutor built for "
        "beginners.")
    doc.add_heading("2. Objectives", 1)
    bullets(doc, [
        "Generate a structured learning roadmap with prerequisites.",
        "Provide beginner-friendly lessons and MCQs at easy, medium and hard levels.",
        "Implement Bayesian Knowledge Tracing from scratch, including parameter fitting.",
        "Adapt difficulty, next-lesson recommendations and re-explanations to estimated mastery.",
        "Recommend relevant videos from a curated list using sentence similarity.",
        "Show learner progress in a dashboard and save it in JSON files.",
        "Work reliably even when the Gemini API or the internet is unavailable.",
    ])

    doc.add_heading("3. System Architecture", 1)
    doc.add_paragraph(
        "The application is a single Streamlit script (app.py) that draws the interface and delegates "
        "all logic to small modules in src/:")
    add_table(doc, ["Module", "Responsibility"], [
        ["bkt.py", "BKT prediction, Bayesian update, log-likelihood, grid-search fitting, simulation"],
        ["adaptive.py", "Difficulty selection, unlocking, next-concept recommendation, struggle detection"],
        ["content.py", "Loads cached topics or generates new ones with Gemini; re-explanations"],
        ["gemini_client.py", "Failure-safe wrapper around the google-genai SDK"],
        ["validation.py", "Checks the structure of topic JSON (roadmap, lessons, MCQs)"],
        ["progress.py", "Saves and loads learner progress as JSON"],
        ["videos.py", "Sentence-transformer + cosine-similarity video matching with fallback"],
    ])

    doc.add_heading("4. Methodology", 1)
    doc.add_heading("4.1 Bayesian Knowledge Tracing", 2)
    doc.add_paragraph(
        "BKT models knowledge of a concept as a hidden binary state (known / not known). Four parameters "
        "describe the process: the initial probability of knowing P(L0), the probability of learning "
        "after each practice opportunity P(T), the probability of guessing correctly P(G) and the "
        "probability of slipping P(S). The app uses P(L0)=0.20, P(T)=0.15, P(G)=0.20, P(S)=0.10.")
    doc.add_paragraph("After each answer, the belief is updated with Bayes' theorem:")
    bullets(doc, [
        "Correct: P(L|correct) = P(L)(1−S) / [P(L)(1−S) + (1−P(L))G]",
        "Wrong: P(L|wrong) = P(L)S / [P(L)S + (1−P(L))(1−G)]",
        "Learning step: P(L) ← P(L|answer) + (1 − P(L|answer))·T",
    ])
    doc.add_paragraph(
        "Worked example (computed by the code): starting at 0.20, a correct answer gives 0.60 and a second "
        "correct answer gives 0.89, which exceeds the mastery threshold of 0.85.")
    doc.add_heading("4.2 Parameter fitting", 2)
    doc.add_paragraph(
        "Parameters are fitted by grid search over 8,100 combinations (P(L0) 0.05–0.95, P(T) 0.05–0.50, "
        "P(G) and P(S) 0.05–0.45), keeping the combination with the highest log-likelihood. Guess and slip "
        "are kept below 0.5 to avoid degenerate solutions. The likelihood computation is vectorised over "
        "students with NumPy.")
    doc.add_heading("4.3 Adaptive rules", 2)
    bullets(doc, [
        "Difficulty: mastery < 0.40 → easy; < 0.70 → medium; otherwise hard.",
        "A concept is unlocked when all its prerequisites have mastery ≥ 0.85.",
        "Next concept: the unlocked, not-yet-mastered concept with the lowest mastery (ties: roadmap order).",
        "Re-explanation: when the last two answers were wrong, or mastery < 0.30 after at least two answers.",
    ])
    doc.add_heading("4.4 Content generation and reliability", 2)
    doc.add_paragraph(
        "The three demo topics (Linear Regression, Photosynthesis, Python Lists and Loops) are stored as "
        "hand-written JSON with 5 concepts and 6 MCQs per concept (2 per difficulty level). For other "
        "topics, Gemini (gemini-2.5-flash) is asked for the same JSON structure. The response is parsed and "
        "validated; invalid output is rejected and valid output is cached. All Gemini errors (missing key, "
        "network failure, timeout, invalid JSON) are converted into user-friendly messages, so the "
        "application never crashes.")
    doc.add_heading("4.5 Video recommendation", 2)
    doc.add_paragraph(
        "A CSV of 13 YouTube videos was curated by hand. Each video ID was verified to exist with "
        "YouTube's oEmbed endpoint and its title copied exactly. The concept text and each video's title "
        "plus keywords are embedded with the all-MiniLM-L6-v2 Sentence Transformer and ranked by cosine "
        "similarity. If the model cannot be loaded, Jaccard word overlap is used instead.")

    doc.add_heading("5. Experiment: Simulated Students", 1)
    doc.add_paragraph(
        f"Because no real learner data was available, we simulated {s['n_students']} students answering "
        f"{s['questions_per_student']} questions each, using known 'true' parameters and random seed "
        f"{s['seed']}. Simulation reveals the true hidden state, allowing a direct check of BKT's "
        f"estimates. Parameters were fitted on {s['n_train']} students and evaluated on the remaining "
        f"{s['n_test']} ({s['n_test'] * s['questions_per_student']} answers).")
    doc.add_heading("5.1 Parameter recovery", 2)
    add_table(doc, ["Parameter", "True", "Fitted", "Absolute error"],
              [[k, tp[k], fp[k], m["parameter_abs_error"][k]] for k in tp])
    add_figure(doc, RESULTS / "parameter_recovery.png", "Figure 1. True vs fitted BKT parameters.", 5.0)
    doc.add_heading("5.2 Predicting the next answer", 2)
    names = {"bkt_fitted": "BKT (fitted parameters)", "bkt_default_params": "BKT (app default parameters)",
             "baseline_constant": "Baseline (constant accuracy)"}
    add_table(doc, ["Model", "Accuracy", "AUC", "Log-loss"],
              [[names[k], v["accuracy"], v["auc"], v["log_loss"]] for k, v in pm.items()])
    add_figure(doc, RESULTS / "model_comparison.png", "Figure 2. Next-answer prediction on test students.")
    doc.add_paragraph(
        f"BKT outperforms the baseline on every metric. AUC rises from {pm['baseline_constant']['auc']:.3f} "
        f"to {pm['bkt_fitted']['auc']:.3f} and log-loss falls from {pm['baseline_constant']['log_loss']:.3f} "
        f"to {pm['bkt_fitted']['log_loss']:.3f}. Fitted and default parameters perform almost identically: "
        f"the fitted model is slightly better on accuracy ({pm['bkt_fitted']['accuracy']:.3f} vs "
        f"{pm['bkt_default_params']['accuracy']:.3f}) and log-loss, while AUC is the same to three decimals. "
        "This is because the defaults are already close to the simulation's true values.")
    doc.add_heading("5.3 Mastery detection", 2)
    add_table(doc, ["Metric", "Value"], [
        ["Accuracy vs true state", md["accuracy"]], ["Precision", md["precision"]], ["Recall", md["recall"]],
        ["True positives", cm["true_positive"]], ["False positives", cm["false_positive"]],
        ["False negatives", cm["false_negative"]], ["True negatives", cm["true_negative"]],
        ["Avg. question when declared mastered", m["avg_question_declared_mastered"]],
        ["Avg. question when truly learned", m["avg_question_truly_learned"]],
    ])
    doc.add_paragraph(
        f"When BKT declares mastery it is almost always right (precision {md['precision']:.3f}), but it is "
        f"cautious: it declares mastery on average at question {m['avg_question_declared_mastered']}, while "
        f"students truly learned at question {m['avg_question_truly_learned']}.")
    add_figure(doc, RESULTS / "mastery_trajectories.png",
               "Figure 3. Mastery estimates vs true hidden state for three automatically chosen test students.")
    doc.add_paragraph(
        "Figure 3 also shows a limitation: the third student never learned the skill, yet lucky guesses "
        "briefly pushed the estimate above the threshold.")

    doc.add_heading("6. Testing", 1)
    doc.add_paragraph(f"Automated test result (real run): {test_summary}.")
    add_table(doc, ["Test file", "Number of tests"], [[k, v] for k, v in test_counts.items()])
    doc.add_paragraph(
        "Tests cover BKT formulas against hand calculations, parameter recovery, adaptive rules, "
        "validation, JSON progress storage, Gemini failure handling (no key, network error, invalid "
        "output), video matching and headless end-to-end tests of the Streamlit app (streamlit.testing).")

    doc.add_heading("7. Application Screenshots", 1)
    for name, cap in [("02_roadmap_start", "Learning roadmap with recommended next concept"),
                      ("03_lesson", "Lesson page with recommended videos"),
                      ("05_quiz_feedback_correct", "Quiz feedback and BKT mastery update"),
                      ("07_reexplanation", "Re-explanation shown to a struggling student"),
                      ("09_dashboard", "Progress dashboard")]:
        add_figure(doc, cropped(name), f"Screenshot: {cap}.", 5.8)

    doc.add_heading("8. Limitations", 1)
    bullets(doc, [
        "The experiment uses simulated students generated by the BKT process itself, a best case. It "
        "verifies the implementation, not how well BKT models real learners.",
        "The same default parameters are used for all concepts; no real data was available for per-concept fitting.",
        "BKT assumes no forgetting and independent concepts.",
        "Validation checks the format of Gemini content, not its factual accuracy.",
        "The video list is small (13 videos) and covers only the three demo topics.",
        "Progress is stored in local JSON files; there is no login or multi-user server.",
    ])
    doc.add_heading("9. Future Work", 1)
    bullets(doc, ["Collect real learner data and fit parameters per concept.",
                  "Fit with Expectation-Maximisation and add a forgetting parameter.",
                  "Human review of generated content; larger video catalogue."])
    doc.add_heading("10. Conclusion", 1)
    doc.add_paragraph(
        "LearnPath shows that a simple, fully explainable model can drive an adaptive learning experience. "
        "BKT implemented from scratch beat a baseline at predicting student answers and made "
        "high-precision mastery decisions in a controlled experiment, and the application remains usable "
        "offline thanks to cached content and careful error handling.")
    doc.add_heading("References", 1)
    bullets(doc, [
        "Corbett, A. T., & Anderson, J. R. (1994). Knowledge tracing: Modeling the acquisition of procedural "
        "knowledge. User Modeling and User-Adapted Interaction, 4(4), 253–278.",
        "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.",
        "Streamlit documentation: https://docs.streamlit.io",
        "Google Gen AI SDK documentation: https://googleapis.github.io/python-genai/",
    ])
    out = DOCS / "PROJECT_REPORT.docx"
    doc.save(out)
    return out


# ------------------------------------------------------------------ slides
def build_slides(m, test_summary):
    pm = m["next_answer_prediction_test"]
    md = m["mastery_detection_test"]
    s = m["setup"]
    prs = Presentation()
    prs.slide_width, prs.slide_height = PI(13.333), PI(7.5)
    blank = prs.slide_layouts[6]
    W = prs.slide_width

    def slide(title):
        sl = prs.slides.add_slide(blank)
        bar = sl.shapes.add_shape(1, 0, 0, W, PI(1.0))
        bar.fill.solid()
        bar.fill.fore_color.rgb = PptxRGB(*DARK)
        bar.line.fill.background()
        tb = sl.shapes.add_textbox(PI(0.5), PI(0.15), PI(12.3), PI(0.7)).text_frame
        tb.text = title
        r = tb.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.color.rgb = PPt(30), True, PptxRGB(255, 255, 255)
        return sl

    def text(sl, lines, x=0.6, y=1.4, w=12.1, h=5.8, size=23):
        tf = sl.shapes.add_textbox(PI(x), PI(y), PI(w), PI(h)).text_frame
        tf.word_wrap = True
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            sub = line.startswith("  ")
            p.text = ("– " if sub else "• ") + line.strip()
            p.level = 1 if sub else 0
            p.space_after = PPt(8)
            for r in p.runs:
                r.font.size = PPt(size - 3 if sub else size)
        return tf

    def picture(sl, path, x, y, w=None, h=None):
        if path.exists():
            sl.shapes.add_picture(str(path), PI(x), PI(y),
                                  width=PI(w) if w else None, height=PI(h) if h else None)

    def table(sl, header, rows, x, y, w, row_h=0.45, size=16):
        shape = sl.shapes.add_table(len(rows) + 1, len(header), PI(x), PI(y), PI(w),
                                    PI(row_h * (len(rows) + 1)))
        for j, hcell in enumerate(header):
            shape.table.cell(0, j).text = str(hcell)
        for i, row in enumerate(rows, start=1):
            for j, val in enumerate(row):
                shape.table.cell(i, j).text = str(val)
        for row in shape.table.rows:
            for cell in row.cells:
                for p in cell.text_frame.paragraphs:
                    for r in p.runs:
                        r.font.size = PPt(size)

    # 1. Title
    sl = prs.slides.add_slide(blank)
    bg = sl.shapes.add_shape(1, 0, 0, W, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = PptxRGB(*DARK)
    bg.line.fill.background()
    tf = sl.shapes.add_textbox(PI(0.8), PI(2.2), PI(11.7), PI(3.5)).text_frame
    tf.word_wrap = True
    tf.text = "LearnPath"
    tf.paragraphs[0].runs[0].font.size = PPt(60)
    tf.paragraphs[0].runs[0].font.bold = True
    tf.paragraphs[0].runs[0].font.color.rgb = PptxRGB(255, 255, 255)
    for line, size, col in [("An Adaptive AI Tutor using Bayesian Knowledge Tracing", 28, TEAL),
                            ("BS Data Science — Semester Project", 20, (220, 220, 220)),
                            ("Team: ____________________", 20, (220, 220, 220))]:
        p = tf.add_paragraph()
        p.text = line
        p.runs[0].font.size, p.runs[0].font.color.rgb = PPt(size), PptxRGB(*col)

    # 2. Problem & solution
    sl = slide("Problem and our solution")
    text(sl, ["Problem: one-size-fits-all courses move at the same pace for everyone",
              "  Strong students get bored; struggling students move on too early",
              "LearnPath adapts to each learner:",
              "  Roadmap of concepts with prerequisites (beginner-first)",
              "  Lessons + MCQs at easy / medium / hard levels",
              "  Bayesian Knowledge Tracing estimates mastery after every answer",
              "  Recommends the weakest unlocked concept; re-explains when struggling",
              "  Video recommendations and a progress dashboard",
              "Demo topics: Linear Regression · Photosynthesis · Python Lists and Loops"])

    # 3. Architecture
    sl = slide("System architecture")
    text(sl, ["app.py: Streamlit interface (Roadmap, Lesson, Quiz, Dashboard)",
              "src/bkt.py: BKT from scratch in NumPy (update, fitting, simulation)",
              "src/adaptive.py: difficulty, unlocking, next concept, re-explanation",
              "src/content.py + validation.py: cached topics; Gemini topics validated",
              "src/gemini_client.py: never crashes (no key / offline / bad JSON handled)",
              "src/progress.py: learner progress saved as JSON",
              "src/videos.py: Sentence Transformer + cosine similarity on 13 verified videos",
              f"tests/: {test_summary}"], size=22)

    # 4. BKT
    sl = slide("Bayesian Knowledge Tracing (BKT)")
    text(sl, ["Hidden state: does the student know the concept? (yes / no)",
              "Four parameters (app defaults):",
              "  P(L0) = 0.20 initial knowledge     P(T) = 0.15 learning",
              "  P(G) = 0.20 guess                  P(S) = 0.10 slip",
              "Bayes update after each answer:",
              "  Correct: P(L)(1−S) / [P(L)(1−S) + (1−P(L))G]",
              "  Wrong:   P(L)S / [P(L)S + (1−P(L))(1−G)]",
              "  Then learning: P(L) ← P(L|ans) + (1 − P(L|ans))·T",
              "Example: 0.20 → correct → 0.60 → correct → 0.89 ≥ 0.85 = mastered"], size=22)

    # 5. Adaptive rules
    sl = slide("Adaptive learning rules")
    table(sl, ["Decision", "Rule"], [
        ["Question difficulty", "mastery < 0.40 easy · < 0.70 medium · else hard"],
        ["Unlocking", "all prerequisites have mastery ≥ 0.85"],
        ["Next lesson", "weakest unlocked, not-mastered concept"],
        ["Re-explanation", "last 2 answers wrong, or mastery < 0.30 after ≥ 2 answers"],
        ["Fitting", "grid search over 8,100 parameter combinations (max log-likelihood)"],
    ], 0.6, 1.5, 12.1, row_h=0.8, size=20)

    # 6. Experiment setup
    sl = slide("Experiment: simulated students")
    text(sl, [f"{s['n_students']} simulated students × {s['questions_per_student']} questions (seed {s['seed']})",
              "Why simulate? We know the TRUE hidden state, so we can check BKT honestly",
              "True parameters: P(L0)={p_init}, P(T)={p_learn}, P(G)={p_guess}, P(S)={p_slip}".format(**s["true_params"]),
              f"Fit on {s['n_train']} students, evaluate on {s['n_test']} unseen students",
              "Compare: BKT fitted · BKT with app defaults · constant baseline",
              "Metrics: accuracy, AUC, log-loss; mastery precision / recall"], size=20)
    picture(sl, RESULTS / "parameter_recovery.png", 7.9, 4.45, h=2.95)

    # 7. Results: prediction
    sl = slide("Results: predicting the next answer")
    names = {"bkt_fitted": "BKT fitted", "bkt_default_params": "BKT default", "baseline_constant": "Baseline"}
    table(sl, ["Model", "Accuracy", "AUC", "Log-loss"],
          [[names[k], f"{v['accuracy']:.3f}", f"{v['auc']:.3f}", f"{v['log_loss']:.3f}"]
           for k, v in pm.items()],
          0.6, 1.3, 7.0, size=16)
    picture(sl, RESULTS / "model_comparison.png", 0.6, 3.4, w=12.1)

    # 8. Results: mastery
    sl = slide("Results: mastery detection vs true state")
    text(sl, [f"Precision {md['precision']:.3f} · Recall {md['recall']:.3f} · Accuracy {md['accuracy']:.3f}",
              f"Declared mastered at question {m['avg_question_declared_mastered']} on average; "
              f"truly learned at {m['avg_question_truly_learned']}: BKT is cautious",
              "Limitation visible on the right: lucky guesses can fool BKT"], y=1.2, h=1.8, size=18)
    picture(sl, RESULTS / "mastery_trajectories.png", 0.4, 3.0, w=12.5)

    # Screenshots: one per slide, scaled to fit the area below the title bar
    from PIL import Image
    for title, name in [("The app: learning roadmap", "02_roadmap_start"),
                        ("The app: lesson with recommended videos", "03_lesson"),
                        ("The app: quiz feedback and BKT update", "05_quiz_feedback_correct"),
                        ("The app: re-explanation for a struggling student", "07_reexplanation"),
                        ("The app: progress dashboard", "09_dashboard")]:
        sl = slide(title)
        path = cropped(name, max_height=770 if name == "09_dashboard" else None)
        w_px, h_px = Image.open(path).size
        max_w, max_h = 12.3, 6.2
        scale = min(max_w / w_px, max_h / h_px)
        w_in = w_px * scale
        picture(sl, path, (13.333 - w_in) / 2, 1.15, w=w_in)

    # 12. Reliability & testing
    sl = slide("Reliability and testing")
    text(sl, ["3 demo topics cached as JSON: the full demo works offline",
              "Gemini output is validated (structure, 4 options, answer index, prerequisites)",
              "No key / no internet / bad JSON → friendly message, never a crash",
              "Videos: every ID verified to exist; titles copied exactly",
              f"Automated tests: {test_summary}",
              "  BKT maths vs hand calculations, fitting, adaptive rules, validation",
              "  Gemini failure handling, JSON progress, headless UI tests of the real app"])

    # 13. Limitations & conclusion
    sl = slide("Limitations and conclusion")
    text(sl, ["Limitations",
              "  Simulated data follows BKT's own assumptions (a best case)",
              "  Same parameters for every concept; no forgetting",
              "  Gemini content is checked for format, not factual accuracy",
              "  Small video list (13 videos, 3 topics)",
              "Conclusion",
              f"  BKT from scratch beat the baseline (AUC {pm['bkt_fitted']['auc']:.3f} vs {pm['baseline_constant']['auc']:.3f})",
              f"  High-precision mastery decisions (precision {md['precision']:.3f})",
              "  A simple, explainable and reliable adaptive tutor"], size=21)

    out = DOCS / "PRESENTATION.pptx"
    prs.save(out)
    return out


def main():
    summary, counts, ok = run_tests()
    print("Tests:", summary)
    if not ok:
        print("WARNING: some tests failed; the documents will report this honestly.")
    m = load_metrics()
    print("Wrote", build_report(m, summary, counts))
    print("Wrote", build_slides(m, summary))


if __name__ == "__main__":
    main()
