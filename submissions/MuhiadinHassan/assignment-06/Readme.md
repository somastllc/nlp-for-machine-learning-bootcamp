# Assignment 6: Sentiment Analysis

This folder contains the research report and Python practice scripts for predicting hotel review scores from review text.

## Files

- `answers.md` — research answers and practical findings.
- `data_processing_practice.py` — inspects and cleans the supplied hotel reviews.
- `regression_practice.py` — trains TF-IDF regression models and prints the requested evaluations.
- `output.txt` — complete console output from both scripts.

## Run

From the assignment folder, put the source data at `dataset/hotel_reviews.csv`. Install the packages listed by the course and run:

```bash
python data_processing_practice.py > output.txt
python regression_practice.py >> output.txt
```

The first script writes `dataset/clean_hotel_reviews_practice.csv`; the second loads it. The split uses `test_size=0.2` and `random_state=7`.

The scripts were developed with the 515K European Hotel Reviews data, which has the required `Negative_Review`, `Positive_Review`, and `Reviewer_Score` columns. If the course provides a different copy, use that copy as `dataset/hotel_reviews.csv` and rerun both scripts to refresh the report and output.
