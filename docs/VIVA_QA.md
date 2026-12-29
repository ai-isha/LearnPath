# Viva Questions & Answers — LearnPath

Short, honest answers. All numbers come from `results/experiment_metrics.json`
and our test runs.

## A. Project overview

**1. What is LearnPath in one sentence?**
An adaptive tutor that teaches a topic concept by concept, estimates mastery
after every quiz answer using Bayesian Knowledge Tracing, and uses that estimate
to choose difficulty, recommend the next lesson, and re-explain when the student
struggles.

**2. What problem does it solve?**
Normal courses go at the same speed for everyone. LearnPath moves forward only
when a concept is mastered and spends more time on weak concepts.

**3. What is the main ML component?**
Bayesian Knowledge Tracing (BKT), implemented from scratch with NumPy in
`src/bkt.py`. It includes parameter fitting by grid search.

**4. What are the other "AI" parts?**
Google Gemini generates courses for new topics, and a Sentence Transformer model
matches concepts to videos using cosine similarity.

**5. Why these three demo topics?**
They cover three different fields (statistics, biology, programming), which shows
the system isn't tied to one subject. They're also cached, so the demo works
offline.

## B. Bayesian Knowledge Tracing

**6. What does BKT estimate?**
The probability P(L) that a student has mastered a skill, given their sequence
of correct and incorrect answers.

**7. What are the four parameters?**
P(L0) initial knowledge = 0.20, P(T) learning = 0.15, P(G) guess = 0.20,
P(S) slip = 0.10.

**8. What is the difference between guess and slip?**
Guess: correct *without* knowing (luck). Slip: wrong *despite* knowing
(carelessness).

**9. Write the update after a correct answer.**
P(L|correct) = P(L)(1−S) / [P(L)(1−S) + (1−P(L))G], then
P(L) ← P(L|correct) + (1 − P(L|correct))·T.

**10. Work it out from P(L) = 0.20 with a correct answer.**
0.18 / (0.18 + 0.16) = 0.529; then 0.529 + 0.471 × 0.15 = **0.60**.

**11. And after a wrong answer from 0.20?**
0.02 / (0.02 + 0.64) = 0.030; then 0.030 + 0.970 × 0.15 = **0.176**.

**12. Why doesn't mastery drop to zero after many wrong answers?**
Because of the learning step: every practice has a 15% chance of learning. With
our defaults it settles around 0.17 (computed: 0.1758 → 0.1721 → 0.1715 → 0.1714).

**13. Why is the threshold 0.85?**
It was required by the brief, and it's a sensible confidence level. With our
defaults, two correct answers in a row (0.20 → 0.60 → 0.89) reach it, so a demo
moves at a good pace. The original BKT literature often uses 0.95, which needs
more questions.

**14. Which Bayesian idea is used here?**
Bayes' theorem: posterior ∝ likelihood × prior. The prior is the current P(L);
the likelihood of the observed answer is (1−S) or G for a correct answer, and
S or (1−G) for a wrong one.

**15. Is BKT a Hidden Markov Model?**
Yes, a very simple one. It has two hidden states (known / not known), a
transition that only goes from not known → known (probability T, no
forgetting), and observations (correct/wrong) produced via guess and slip.

**16. What assumptions does BKT make?**
Each skill is independent, knowledge is binary, students never forget, and the
parameters are the same for every student.

**17. How did you fit the parameters?**
Grid search: we tried 8,100 combinations and kept the one with the highest
log-likelihood on 300 training students. The calculation is vectorised across
students with NumPy, so it takes a few seconds.

**18. Why limit guess and slip below 0.5?**
To avoid "degenerate" solutions where knowing the skill makes correct answers
*less* likely, which would make no sense.

**19. Why not use Expectation-Maximisation?**
EM is the standard method, but grid search is easier to understand and explain.
It recovered the true parameters well on our data (3 of 4 exactly, guess off by 0.05).

## C. Experiment and results

**20. Why simulated students?**
We had no real learner data and we don't fabricate any. In a simulation we know
the true hidden state, so we can check whether BKT's estimates are right.

**21. Describe the experiment.**
400 simulated students × 15 questions with known true parameters (0.25, 0.20,
0.25, 0.10), seed 42. Fit on 300, evaluate on 100 (1,500 answers).

**22. What were the results?**
Predicting the next answer: BKT (fitted) accuracy 0.775, AUC 0.773, log-loss
0.479. Baseline: 0.722, 0.500, 0.594. BKT with our default parameters scored
0.767, 0.773, 0.480.

**23. Why do the fitted and default parameters perform almost the same?**
Fitted is slightly better on accuracy (0.775 vs 0.767) and log-loss (0.479 vs
0.480), and AUC is equal to three decimals (0.773). Our defaults happened to be
close to the simulation's true values. Fitting would matter more if the true
values were very different.

**24. What is AUC and why is the baseline exactly 0.5?**
AUC is the probability that a random correct answer gets a higher score than a
random wrong answer. The baseline gives every answer the same score, so it can't
rank them, which gives exactly 0.5.

**25. What is log-loss?**
The average −log(probability given to what actually happened). It punishes
confident wrong predictions. Lower is better.

**26. How good were the mastery decisions?**
Compared with the true hidden state: accuracy 0.821, precision 0.989, recall
0.773. When BKT says "mastered" it's almost always right, but it is cautious.

**27. How cautious?**
On average, BKT declared mastery at question 5.94, while students truly learned at
question 4.49, about 1.5 questions later.

**28. Did you see any failure of BKT?**
Yes. In `mastery_trajectories.png`, test student #6 never learned the skill,
but lucky guesses pushed the estimate above 0.85 at some points. This is a
known limitation caused by guessing.

**29. Is the simulation biased in BKT's favour?**
Yes. The data was generated by the BKT process itself, so it's a best case. It
proves that our implementation and fitting are *correct*, not that BKT perfectly
models real humans. We state this as a limitation.

## D. Adaptive logic

**30. How is question difficulty chosen?**
mastery < 0.40 → easy, < 0.70 → medium, otherwise hard (`choose_difficulty`).

**31. How do you decide the next concept?**
Among concepts whose prerequisites are all mastered and which aren't yet
mastered, we choose the one with the lowest mastery. Ties go to the earlier
concept in the roadmap (`recommend_next`).

**32. When is a re-explanation shown?**
When the last two answers on a concept were wrong, or mastery is still below 0.30
after at least two answers. We show the cached simpler explanation; if Gemini is
available, the student can request a fresh one.

**33. How do prerequisites avoid cycles?**
The validator requires every prerequisite to be an *earlier* concept, so a cycle
is impossible, and the list order is a valid teaching order.

## E. Engineering, Gemini and data

**34. What happens if there is no internet or no API key?**
`ask_gemini_json` catches every error and returns `(None, message)`. The UI shows
the message, and the three demo topics keep working from local JSON. This is tested.

**35. How do you validate Gemini output?**
`validate_topic` checks structure: at least 2 concepts, unique ids, earlier-only
prerequisites, lesson fields, exactly 4 distinct options, answer_index 0–3, and
easy/medium/hard questions for every concept. Any problem → rejected.

**36. Can Gemini produce wrong facts?**
Yes. Validation checks *format*, not truth. That's why our demo topics are
hand-written and checked, and generated topics are labelled as Gemini content.

**37. How are videos recommended?**
Each concept ("topic: concept name") and each video (title + our keywords) is
embedded with `all-MiniLM-L6-v2`. We rank videos of the same topic by cosine
similarity and show the top 2. For other topics we show a video only if
similarity ≥ 0.5; otherwise we show a YouTube search link.

**38. How do you know the videos are real?**
Each video ID was checked through YouTube's public oEmbed endpoint on
2026-12-29, and the title and channel were copied exactly from the response.
We checked 26 candidate IDs: 10 returned "not found" and 2 were off-topic, so
only the 13 verified, relevant ones are in `data/videos.csv`.

**39. Where is progress stored?**
`data/progress/<student>__<topic>.json`: mastery per concept plus the full
answer history (question, difficulty, correct, mastery before/after, timestamp).

**40. How did you test the project?**
47 pytest tests: BKT formulas against hand calculations, fitting recovery,
adaptive rules, validation, progress saving, Gemini failure handling (no key,
network error, invalid JSON), video matching, and headless end-to-end UI tests
of the real Streamlit app using `streamlit.testing.AppTest`.

**41. What would you improve with more time?**
Collect real student data to fit parameters per concept, add forgetting, use EM
fitting, have a human review Gemini-generated content, and add more videos.

**42. Why JSON instead of a database?**
It's required by the brief, human-readable (we can open it in the viva), and enough
for a single-user demo.
