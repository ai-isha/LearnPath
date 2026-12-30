# LearnPath — Adaptive AI Tutor

A Streamlit app that teaches beginners a topic from scratch. It uses a learning
roadmap, short lessons and MCQ quizzes, and adapts to the learner with
**Bayesian Knowledge Tracing (BKT)** implemented from scratch in NumPy.

Demo topics (work fully offline): **Linear Regression**, **Photosynthesis**,
**Python Lists and Loops**. Any other topic can be generated with Google Gemini.

![Dashboard](docs/screenshots/09_dashboard.png)

## Features
- Learning roadmap with prerequisites (concepts unlock at 85% mastery)
- Beginner-friendly lessons with examples and key points
- MCQ quizzes at easy / medium / hard, chosen from the learner's mastery
- BKT mastery estimate after every answer (P(L0)=0.20, P(T)=0.15, P(G)=0.20, P(S)=0.10)
- "Recommended next": the weakest concept whose prerequisites are mastered
- Simpler re-explanation when the learner struggles (fresh Gemini version on request)
- Video recommendations from a hand-curated, verified list using sentence similarity
- Progress dashboard (Plotly) and JSON progress files per student and topic
- Works without internet or an API key for the three demo topics

## Installation on macOS / Linux
Requires **Python 3.11**.
```bash
cd LearnPath
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Optional: Gemini API key (only needed for new topics)
Copy the example file, open `.env` and paste your key from
https://aistudio.google.com/apikey. The check script prints OK if the key works.
```bash
cp .env.example .env
python scripts/check_gemini.py
```

## Installation and running on Windows
1. Install **Python 3.11** from https://www.python.org/downloads/ and tick
   **"Add python.exe to PATH"** on the first installer screen.
2. Install **Git** from https://git-scm.com/download/win.
3. Open **PowerShell** and run these lines one at a time:
```powershell
git clone -b learnpath-project https://github.com/ai-isha/LearnPath.git
cd LearnPath
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```
The install needs about 2 GB of free disk space (mostly PyTorch, used by the
video matcher) and can take several minutes. These commands call the project's Python directly, so you
never need `Activate.ps1` and PowerShell's script-blocking policy can't get in the way.

Optional Gemini key on Windows:
```powershell
copy .env.example .env
notepad .env
.venv\Scripts\python scripts\check_gemini.py
```

Tests and experiment on Windows:
```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python experiments\bkt_experiment.py
.venv\Scripts\python scripts\build_docs.py
```

## Run (macOS / Linux)
```bash
source .venv/bin/activate
streamlit run app.py
```
Open http://localhost:8501. On the very first run the sentence-similarity model
(~90 MB) downloads in the background. Without internet, video matching
automatically falls back to word overlap.

## Tests and experiment (macOS / Linux)
In order: run the 47 tests (including headless UI tests), re-run the
simulated-student experiment (writes to `results/`), and rebuild
`docs/PROJECT_REPORT.docx` and `docs/PRESENTATION.pptx` from those results.
```bash
pytest -q
python experiments/bkt_experiment.py
python scripts/build_docs.py
```

## Experiment results (from `results/experiment_metrics.json`)
400 simulated students × 15 questions, fitted on 300, tested on 100:

| Model | Accuracy | AUC | Log-loss |
|---|---|---|---|
| BKT (fitted) | 0.775 | 0.773 | 0.479 |
| BKT (app defaults) | 0.767 | 0.773 | 0.480 |
| Constant baseline | 0.722 | 0.500 | 0.594 |

Mastery decisions vs the true hidden state: precision 0.989, recall 0.773.

## Project structure
```
app.py                 Streamlit UI
src/                   bkt, adaptive, content, gemini_client, validation, progress, videos
data/topics/           cached demo topics (JSON)
data/videos.csv        13 verified videos
data/progress/         learner progress (created at runtime, git-ignored)
experiments/           BKT simulated-student experiment
results/               real metrics, plots, test summary
scripts/               build_docs, take_screenshots, check_gemini
tests/                 pytest suite
docs/                  report, slides, viva Q&A, learning guide, screenshots
```

## Documentation
- [docs/LEARN_THE_PROJECT.md](docs/LEARN_THE_PROJECT.md): every ML concept explained simply
- [docs/VIVA_QA.md](docs/VIVA_QA.md): 42 likely viva questions with answers
- [DECISIONS.md](DECISIONS.md): technical decisions and why
- `docs/PROJECT_REPORT.docx`, `docs/PRESENTATION.pptx`: generated from real results

## Known limitations
- The experiment uses simulated students (a best case for BKT); there is no real learner data.
- The same BKT parameters are used for every concept; BKT assumes no forgetting.
- Gemini content is validated for format, not for factual accuracy.
- The video list is small (13 videos) and covers only the three demo topics.
- Local JSON storage only; no user accounts.
