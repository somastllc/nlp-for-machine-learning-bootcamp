# Final Project — NLP Model Development

**Due:** Friday, December 18, 2026 — 12:00 PM (Africa/Mogadishu / EAT)

**Goal:** Build a complete NLP project of your own choice: from a raw text dataset, through cleaning, text preprocessing and vectorization, to training and comparing **at least three approaches** and selecting the **best model** with clear evidence. This is your capstone: you choose the problem, dataset and approach.

---

## Overview

This assignment tests your ability to:

- Define a real NLP problem
- Find, explore and clean a text dataset
- Turn text into features without leaking test data
- Train and compare **at least three different approaches** on the same split
- Select the **best overall model** with clear justification
- Read the model's mistakes and explain its limitations
- Document your work professionally

Choose one task type, both taught in the guided projects:

| Task type | Predicts | Guided example |
| --- | --- | --- |
| **Classification** | a class, such as `spam` or `ham` | SMS spam (Lessons 4–5) |
| **Regression** | a number, such as a review score | hotel review score (Lesson 6) |

---

## Part A — Practical Project (GitHub Repository)

### Objective

Build a complete NLP project in your own GitHub repository, from the raw text file to example predictions from your **best-performing model**.

---

### Instructions

#### 1. Project Setup

- Create a **GitHub repository** for your project on your own account (public, or private with your instructor invited).
- Organize code into logical folders, for example: `dataset/`, `src/`, `models/`, `results/`.
- Use meaningful commit messages throughout development.

#### 2. Dataset

- Use a real text dataset with at least **1,000 documents** (messages, reviews, articles, etc.).
- It needs a text column and a target: a **label** for classification or a **number** for regression.
- Document where you got the dataset (Kaggle, Hugging Face, UCI, self-collected, etc.) with a link and its license in your README.
- If you collect or label your own text, get permission, do not publish sensitive personal text, and write down your labeling rules before you label.
- Explore the data in code: number of documents, missing text, duplicate text, document length, and the class counts (classification) or the target's range and distribution (regression).

#### 3. Cleaning, Preprocessing and Vectorization

- Implement cleaning in code (missing text, duplicates, messy labels, leftover HTML, extra spaces, etc.), not just described in the paper.
- Remove duplicates **before** splitting, so the same text cannot appear in both training and test.
- Split into training and test sets **before** fitting any vectorizer or embedding.
- Use at least one text representation from the course: counts, TF-IDF or Word2Vec.
- Compare at least **one preprocessing choice** on the same split, for example with and without stopword removal, or unigrams vs unigrams + bigrams. Check that negation words such as "not" are not removed by accident.

#### 4. Approaches (At Least Three)

Train **at least three different approaches** on the same prepared data. You may train more than three; three is the required minimum.

Requirements:

- All approaches must be **distinct** (a different model, a different representation, or both).
- At least **two** should come from the bootcamp, for example:
  - Classification: TF-IDF + Logistic Regression, TF-IDF + Naive Bayes, average Word2Vec + Random Forest
  - Regression: TF-IDF + Linear Regression, TF-IDF + Ridge, average Word2Vec + Ridge
- Any additional approach may be one you researched independently, for example a linear SVM or a fine-tuned transformer ([Bonus 05](../bonus/05-modern-nlp-pretrained-models-and-llms.md)).
- Use the **same train/test split** (or the same cross-validation strategy) for every approach, so the comparison is fair.
- For regression, also report a **baseline** that always predicts the training average. Every model must beat it.
- Tune settings (such as Ridge's `alpha` or `class_weight`) on training or validation data, never on the test set.

For each approach, record the metrics. Print a **comparison table** with one row per approach:

| Approach | Metric 1 | Metric 2 | Metric 3 | ... |
| --- | --- | --- | --- | --- |
| Approach A | ... | ... | ... | ... |
| Approach B | ... | ... | ... | ... |
| ... | ... | ... | ... | ... |

**Select the best overall model** using a rule you define, for example the highest F1 for the minority class, or the lowest MAE. State the rule in your README and paper and explain **why** that metric fits your problem.

- Save **only the best model**, together with its fitted vectorizer and anything else needed to predict new text.

#### 5. Model Evaluation

- Show evaluation results for **every approach** in your comparison table.
- Include the right metrics for your task type:
  - **Classification:** Accuracy, Precision, Recall, F1 (per class), Confusion Matrix
  - **Regression:** MAE, RMSE, R², compared with the baseline; keep predictions inside the valid range
- **Error analysis:** print and read at least **5 mistakes** of the best model (for regression, its biggest errors), and explain at least one pattern you see.
- **Sanity checks:** run the best model on at least **3 new texts** you wrote yourself, not copied from the dataset or the guided projects. Print each input text with its prediction.

#### 6. Documentation — README.md

Your repo must include a `README.md` with:

- Project title, description, task type and language
- Dataset details (source link, license, size, text and target columns)
- Cleaning and preprocessing steps
- All **approaches** used (minimum of three)
- Comparison table summary and **which model won**, with the selection rule
- Example commands (`python src/data_processing.py`, `python src/train.py`, etc.)
- Example predictions on new text
- Results summary (2–3 sentences) and limitations

#### 7. Project Paper

Include `project_paper.md` or `project_paper.pdf` in your repo.

**Length:** 3–5 pages.

**Required sections:**

1. **Problem statement and motivation:** What problem did you solve? Who would use it? Why does it matter?
2. **Dataset and preprocessing:** Source, size, text and target, exploration results, cleaning and preprocessing steps.
3. **Approaches:** Every approach you trained (at least three): how each works and why you chose it.
4. **Results and discussion:** Comparison table, which model performed best and why, and the preprocessing comparison.
5. **Error analysis and examples:** The best model's mistakes, the patterns you found, and the sanity-check predictions.
6. **Limitations and lessons learned:** Where the model fails, what data it has not seen, challenges faced and what you would improve.

---

## Part B — Submission (GitHub Repository + Link)

You submit in **two places**: your full project in **your own GitHub repository**, and a **link** to it in this bootcamp repository.

### 1. GitHub repository (required)

Your complete project must live in a **GitHub repository on your own GitHub account**.

- Create the repo under **your** username (not a zip file, not Google Drive, not a fork of the bootcamp repo).
- Ensure your instructor can access it (public repo, or private repo with instructor invited).
- The repo must contain everything: code, the saved best model (or a script that recreates it), results, `project_paper.md` (or PDF), and a **repo `README.md`** with setup instructions, results and how to run the code.

Example repo URL format:

```
https://github.com/your-username/your-project-name
```

### 2. Link submission (required)

In this bootcamp repository, create one file:

```
submissions/<github-username>/final_project/README.md
```

It must contain:

- your full name, exactly as it should appear on your Somast certificate
- the project title and a one- or two-sentence description
- the **link to your GitHub repository**

Example:

```markdown
# SMS Spam Detection with TF-IDF and Word2Vec

**Name:** Sharafdin Yusuf Sharafdin

This project classifies SMS messages as spam or ham. I compared three approaches
and selected TF-IDF + Logistic Regression by spam F1.

**Repository:** https://github.com/sharafdin/sms-spam-nlp
```

Open a pull request as described in [`submissions/README.md`](../submissions/README.md).

> Do **not** upload code, notebooks or datasets to the bootcamp repository. They live **only** in your GitHub repo. If the repo link is broken or the repo is empty, the submission is incomplete.

---

## Expected Output

A working GitHub repository containing:

- Data cleaning, training and prediction code
- All approaches compared (minimum of three) on the same split
- Best model saved, with its vectorizer
- Error analysis and sanity-check predictions
- `README.md` with setup and usage instructions
- `project_paper.md` or `project_paper.pdf`

---

## Evaluation Criteria

| Criterion | What we look for |
| --- | --- |
| Problem choice and definition | Clear, realistic, well-motivated NLP problem |
| Data exploration and cleaning | Reproducible cleaning in code; duplicates removed before the split |
| Text preprocessing and vectorization | Fitted on training data only; one preprocessing choice compared |
| At least three approaches trained and compared | Minimum of three required; same split, fair comparison |
| Best model selection | Justified with metrics and a stated rule |
| Evaluation, error analysis and sanity checks | Right metrics, at least 5 mistakes read, at least 3 new-text predictions |
| Documentation | README + 3–5 page paper |
| Code quality and commit history | Organized repo, logical commits |

---

## Tips

- Start simple: build one TF-IDF baseline end to end before adding more approaches.
- Train all your approaches in one script so the comparison table is easy to reproduce.
- Read your data before modeling: duplicates, empty texts and strange labels are common.
- High accuracy on an imbalanced dataset can hide a model that misses the minority class: check per-class recall.
- Test that your repository runs from a fresh clone, using only the commands in your README.

---
