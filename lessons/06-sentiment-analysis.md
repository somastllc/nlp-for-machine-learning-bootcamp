# Sentiment Analysis — Project 3: Hotel Review Score Prediction

## Goal

Read the opinion in a hotel review and predict **how positive** it is as a number: the guest's score from 2.5 to 10. Projects 1 and 2 predicted classes; this project predicts a number with **regression**.

## What we are building

A model that reads one hotel review and predicts its **score**.

| | |
|---|---|
| Input | The text of one hotel review: what the guest liked and what they did not like |
| Output | A score from 2.5 to 10 (for example 7.7) |
| Data | `dataset/hotel_reviews.csv`, 30,000 real Booking.com reviews from the [Kaggle 515K Hotel Reviews Data in Europe](../dataset/README.md) |
| Models | TF-IDF + Linear Regression and TF-IDF + Ridge |

Along the way we clean the reviews, decide between classification and regression, beat a simple baseline, watch a model overfit and fix it with Ridge, keep predictions on the score scale, test what stopword removal does to negation, look inside the model and read its biggest mistakes.

## Let's start

- [`code/hotel-data-processing.py`](../code/hotel-data-processing.py): cleaning the raw reviews.
- [`code/hotel-sentiment-analysis.py`](../code/hotel-sentiment-analysis.py): building, evaluating and using the score model.