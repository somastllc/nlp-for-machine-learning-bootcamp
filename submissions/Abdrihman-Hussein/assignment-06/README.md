# Assignment 6 – Sentiment Analysis

**Student:** Abdrihman Hussein

Predicting a Booking.com `Reviewer_Score` (2.5–10) from review text with
TF-IDF + Linear Regression / Ridge.

## How to run

The scripts locate the repository root from their own path, so they work from
any directory. Run the processing script first, then the regression script,
appending both to the same log:

```text
cd submissions/Abdrihman-Hussein/assignment-06
python data_processing_practice.py > output.txt
python regression_practice.py >> output.txt
```

Equivalent from the repository root:

```text
python submissions/Abdrihman-Hussein/assignment-06/data_processing_practice.py > submissions/Abdrihman-Hussein/assignment-06/output.txt
python submissions/Abdrihman-Hussein/assignment-06/regression_practice.py >> submissions/Abdrihman-Hussein/assignment-06/output.txt
```

`data_processing_practice.py` reads `dataset/hotel_reviews.csv` and writes
`dataset/clean_hotel_reviews_practice.csv`, which the regression script loads.
The split is `test_size=0.2, random_state=7`, and every model uses
`TfidfVectorizer(ngram_range=(1, 2), min_df=2)` unless the task says otherwise.

## Requirements

- Python 3.10+
- `numpy`, `pandas`, `scikit-learn` (1.4+ for `root_mean_squared_error`)

```text
python -m pip install numpy pandas scikit-learn
```

## Files

| File | Description |
|---|---|
| `answers.md` | Part A research answers with references + Part B practical report |
| `data_processing_practice.py` | Task 1 (exploration) and task 2 (cleaning) |
| `regression_practice.py` | Tasks 2–11 (split, baselines, five models, metrics, clipping, negation, weights, error analysis, new reviews) |
| `output.txt` | Full printed output of both scripts |
