"""
Assignment 6 - Part B, script 2 of 2
Load the cleaned hotel reviews and build/evaluate regression models
that predict Reviewer_Score from review text.

Input: dataset/clean_hotel_reviews_practice.csv
       (made by data_processing_practice.py)

Run:   python regression_practice.py >> output.txt
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path("dataset") / "clean_hotel_reviews_practice.csv"
TEXT_COL = "review"
SCORE_COL = "Reviewer_Score"

TEST_SIZE = 0.2
RANDOM_STATE = 7
SCORE_MIN, SCORE_MAX = 2.5, 10.0

# Task 9: after your first run, look at the printed word lists and put the
# word that surprised you here (e.g. "SURPRISING_WORD = 'room'").
# If left as None, the script uses the strongest negative single word as a stand-in.
SURPRISING_WORD = None

pd.set_option("display.width", 120)


def heading(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def tfidf(**extra):
    """The vectorizer settings required for every model in this assignment."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, **extra)


def short(text, n=160):
    text = str(text)
    return text if len(text) <= n else text[: n - 3] + "..."


# ----------------------------------------------------------------------
# Task 2 (second half) - Load and split
# ----------------------------------------------------------------------
heading("TASK 2: LOAD THE CLEANED DATA AND SPLIT")

data = pd.read_csv(DATA_PATH)
data = data.dropna(subset=[TEXT_COL, SCORE_COL])
print(f"Loaded {len(data):,} cleaned reviews from {DATA_PATH}")

X = data[TEXT_COL]
y = data[SCORE_COL]

# No stratify: stratify needs a small set of class labels, but the score
# is a continuous number (many distinct values), so there are no classes.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"Training set: {len(X_train):,} reviews, mean score {y_train.mean():.3f}")
print(f"Test set:     {len(X_test):,} reviews, mean score {y_test.mean():.3f}")
print(f"Difference in mean score: {abs(y_train.mean() - y_test.mean()):.3f}")


# ----------------------------------------------------------------------
# Task 3 - Baselines
# ----------------------------------------------------------------------
heading("TASK 3: BASELINES")

baseline_rows = []
for strategy in ["mean", "median"]:
    dummy = DummyRegressor(strategy=strategy).fit(X_train.to_frame(), y_train)
    constant = float(dummy.constant_.ravel()[0])
    pred = np.full(len(y_test), constant)
    baseline_rows.append({
        "baseline": f"always {strategy}",
        "predicts": round(constant, 3),
        "test_MAE": mean_absolute_error(y_test, pred),
        "test_RMSE": root_mean_squared_error(y_test, pred),
        "test_R2": r2_score(y_test, pred),
    })
baselines = pd.DataFrame(baseline_rows)
print(baselines.round(4).to_string(index=False))
best_base = baselines.loc[baselines["test_MAE"].idxmin(), "baseline"]
print(f"\nLower MAE: {best_base}")


# ----------------------------------------------------------------------
# Task 4 - Five pipelines
# ----------------------------------------------------------------------
heading("TASK 4: FIVE PIPELINES")

model_specs = {
    "1 LinearRegression": Pipeline([("tfidf", tfidf()),
                                    ("reg", LinearRegression())]),
    "2 Ridge a=0.1": Pipeline([("tfidf", tfidf()),
                               ("reg", Ridge(alpha=0.1))]),
    "3 Ridge a=1": Pipeline([("tfidf", tfidf()),
                             ("reg", Ridge(alpha=1))]),
    "4 Ridge a=10": Pipeline([("tfidf", tfidf()),
                              ("reg", Ridge(alpha=10))]),
    "5 Ridge a=1 +stopwords": Pipeline([("tfidf", tfidf(stop_words="english")),
                                        ("reg", Ridge(alpha=1))]),
}

results = []
test_preds = {}
for name, pipe in model_specs.items():
    pipe.fit(X_train, y_train)
    train_pred = pipe.predict(X_train)
    test_pred = pipe.predict(X_test)
    test_preds[name] = test_pred
    n_features = len(pipe.named_steps["tfidf"].vocabulary_)
    row = {
        "model": name,
        "features": n_features,
        "train_MAE": mean_absolute_error(y_train, train_pred),
        "test_MAE": mean_absolute_error(y_test, test_pred),
        "test_RMSE": root_mean_squared_error(y_test, test_pred),
        "test_R2": r2_score(y_test, test_pred),
    }
    row["gap"] = row["test_MAE"] - row["train_MAE"]
    results.append(row)
    print(f"{name:<24} features={n_features:>7,}  "
          f"train MAE={row['train_MAE']:.4f}  test MAE={row['test_MAE']:.4f}  "
          f"RMSE={row['test_RMSE']:.4f}  R2={row['test_R2']:.4f}")

model3 = model_specs["3 Ridge a=1"]
model5 = model_specs["5 Ridge a=1 +stopwords"]
pred3 = test_preds["3 Ridge a=1"]


# ----------------------------------------------------------------------
# Task 5 - Comparison table
# ----------------------------------------------------------------------
heading("TASK 5: COMPARISON TABLE")

table = pd.DataFrame(results).set_index("model")
print(table[["train_MAE", "test_MAE", "gap", "test_RMSE", "test_R2"]]
      .round(4).to_string())

most_overfit = table["gap"].idxmax()
best_test = table["test_MAE"].idxmin()
print(f"\nLargest train/test MAE gap (most overfitting): {most_overfit}")
print(f"Lowest test MAE: {best_test}")
print("\nGap as alpha grows (Ridge models 2-4):")
for name in ["2 Ridge a=0.1", "3 Ridge a=1", "4 Ridge a=10"]:
    print(f"  {name:<16} gap = {table.loc[name, 'gap']:.4f}")

print("\nMarkdown version (paste into answers.md):")
print("| Model | Train MAE | Test MAE | Test RMSE | Test R² |")
print("|---|---|---|---|---|")
for name, r in table.iterrows():
    print(f"| {name} | {r.train_MAE:.3f} | {r.test_MAE:.3f} | "
          f"{r.test_RMSE:.3f} | {r.test_R2:.3f} |")


# ----------------------------------------------------------------------
# Task 6 - Metrics by hand
# ----------------------------------------------------------------------
heading("TASK 6: MAE AND RMSE BY HAND (first 5 test reviews, model 3)")

true5 = y_test.iloc[:5].to_numpy()
pred5 = pred3[:5]
errors = pred5 - true5

print(f"{'#':<3}{'true':>7}{'pred':>9}{'error':>9}{'|error|':>9}{'error^2':>10}")
for i, (t, p, e) in enumerate(zip(true5, pred5, errors), start=1):
    print(f"{i:<3}{t:>7.2f}{p:>9.3f}{e:>9.3f}{abs(e):>9.3f}{e**2:>10.4f}")

abs_sum = np.sum(np.abs(errors))
sq_sum = np.sum(errors ** 2)
mae_hand = abs_sum / 5
rmse_hand = np.sqrt(sq_sum / 5)
print(f"\nMAE  = (" + " + ".join(f"{abs(e):.3f}" for e in errors)
      + f") / 5 = {abs_sum:.3f} / 5 = {mae_hand:.4f}")
print(f"RMSE = sqrt((" + " + ".join(f"{e**2:.4f}" for e in errors)
      + f") / 5) = sqrt({sq_sum:.4f} / 5) = {rmse_hand:.4f}")

mae_skl = mean_absolute_error(true5, pred5)
rmse_skl = root_mean_squared_error(true5, pred5)
print(f"\nsklearn mean_absolute_error:     {mae_skl:.4f}")
print(f"sklearn root_mean_squared_error: {rmse_skl:.4f}")
print(f"Match: MAE {np.isclose(mae_hand, mae_skl)}, "
      f"RMSE {np.isclose(rmse_hand, rmse_skl)}")


# ----------------------------------------------------------------------
# Task 7 - Keep predictions on the scale
# ----------------------------------------------------------------------
heading("TASK 7: CLIPPING PREDICTIONS TO THE SCORE SCALE (model 3)")

print(f"Lowest test prediction:  {pred3.min():.3f}")
print(f"Highest test prediction: {pred3.max():.3f}")
n_low = int((pred3 < SCORE_MIN).sum())
n_high = int((pred3 > SCORE_MAX).sum())
print(f"Predictions below {SCORE_MIN}: {n_low}, above {SCORE_MAX}: {n_high}")

clipped3 = np.clip(pred3, SCORE_MIN, SCORE_MAX)


def scale_metrics(pred):
    return {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": root_mean_squared_error(y_test, pred),
        "R2": r2_score(y_test, pred),
        "within_1pt": np.mean(np.abs(pred - y_test.to_numpy()) <= 1),
    }


clip_table = pd.DataFrame({"unclipped": scale_metrics(pred3),
                           "clipped": scale_metrics(clipped3)}).T
print()
print(clip_table.round(4).to_string())
print(f"\nShare of clipped predictions within 1 point of the true score: "
      f"{clip_table.loc['clipped', 'within_1pt']:.1%}")


# ----------------------------------------------------------------------
# Task 8 - Negation
# ----------------------------------------------------------------------
heading("TASK 8: NEGATION (model 3 vs model 5)")

negated_reviews = [
    "The breakfast was not good and the staff were not friendly.",
    "The room was not clean and I would not recommend this hotel.",
    "Nothing was comfortable, the bed was not soft and the wifi never worked.",
]
p3 = model3.predict(negated_reviews)
p5 = model5.predict(negated_reviews)
for text, a, b in zip(negated_reviews, p3, p5):
    print(f"\nReview: {text}")
    print(f"  model 3 (keeps stop words):    {a:.3f}")
    print(f"  model 5 (removes stop words):  {b:.3f}")

# Show exactly which tokens each model sees for the first review.
an3 = model3.named_steps["tfidf"].build_analyzer()
an5 = model5.named_steps["tfidf"].build_analyzer()
print("\nTokens model 3 sees in review 1:", an3(negated_reviews[0]))
print("Tokens model 5 sees in review 1:", an5(negated_reviews[0]))

stop = model5.named_steps["tfidf"].get_stop_words()
neg_words = ["not", "no", "nothing", "never", "nor", "none", "without",
             "cannot", "very", "too", "but"]
print("\nAre these words in the English stop-word list?")
for w in neg_words:
    print(f"  {w:<8} {'REMOVED' if w in stop else 'kept'}")

vocab3 = model3.named_steps["tfidf"].vocabulary_
coef3 = model3.named_steps["reg"].coef_
print("\nModel 3 weights for some negation bigrams (if in vocabulary):")
for bg in ["not good", "not clean", "not recommend", "not friendly",
           "not bad", "no problem"]:
    if bg in vocab3:
        print(f"  '{bg}': {coef3[vocab3[bg]]:+.3f}")
    else:
        print(f"  '{bg}': not in vocabulary")


# ----------------------------------------------------------------------
# Task 9 - What the model learned
# ----------------------------------------------------------------------
heading("TASK 9: WORDS WITH THE STRONGEST WEIGHTS (model 3)")

features = model3.named_steps["tfidf"].get_feature_names_out()
order = np.argsort(coef3)
print("10 most negative weights:")
for idx in order[:10]:
    print(f"  {features[idx]:<25} {coef3[idx]:+.3f}")
print("\n10 most positive weights:")
for idx in order[::-1][:10]:
    print(f"  {features[idx]:<25} {coef3[idx]:+.3f}")

word = SURPRISING_WORD or next(features[i] for i in order if " " not in features[i])
if SURPRISING_WORD is None:
    print(f"\n(SURPRISING_WORD not set, using '{word}'. "
          f"Edit the top of this script to choose your own.)")
if word in vocab3:
    print(f"\nWeight of '{word}': {coef3[vocab3[word]]:+.3f}")
pattern = re.compile(r"\b" + re.escape(word) + r"\b", flags=re.IGNORECASE)
mask = X_train.str.contains(pattern)
print(f"Training reviews containing '{word}': {int(mask.sum()):,}, "
      f"their mean score: {y_train[mask].mean():.3f} "
      f"(overall training mean {y_train.mean():.3f})")
print("Three examples:")
for text, score in zip(X_train[mask].head(3), y_train[mask].head(3)):
    print(f"  [{score}] {short(text, 300)}")


# ----------------------------------------------------------------------
# Task 10 - Error analysis
# ----------------------------------------------------------------------
heading("TASK 10: ERROR ANALYSIS (clipped model 3)")

errs = pd.DataFrame({
    "review": X_test.to_numpy(),
    "true": y_test.to_numpy(),
    "pred": clipped3,
})
errs["error"] = errs["pred"] - errs["true"]
errs["band"] = errs["true"].round().astype(int)

band = errs.groupby("band").agg(
    count=("true", "size"),
    mean_true=("true", "mean"),
    mean_pred=("pred", "mean"),
    MAE=("error", lambda e: e.abs().mean()),
)
print("Average prediction per (rounded) true score band:")
print(band.round(3).to_string())

print("\n5 biggest OVERESTIMATES (predicted much higher than true):")
for _, r in errs.nlargest(5, "error").iterrows():
    print(f"  true {r.true:.1f}  pred {r.pred:.2f}  error {r.error:+.2f}")
    print(f"    {short(r.review, 250)}")

print("\n5 biggest UNDERESTIMATES (predicted much lower than true):")
for _, r in errs.nsmallest(5, "error").iterrows():
    print(f"  true {r.true:.1f}  pred {r.pred:.2f}  error {r.error:+.2f}")
    print(f"    {short(r.review, 250)}")


# ----------------------------------------------------------------------
# Task 11 - New reviews
# ----------------------------------------------------------------------
heading("TASK 11: MY OWN NEW REVIEWS (clipped model 3)")

# Replace these with reviews written in your own words if you like.
new_reviews = [
    ("positive", "Lovely quiet room with a view of the canal, the bed was "
                 "really comfortable and reception helped us book a tour."),
    ("positive", "Great value for the city centre. Fast check in, spotless "
                 "bathroom and the breakfast buffet had lots of fresh fruit."),
    ("negative", "The air conditioning was broken for three nights, the "
                 "carpet smelled and nobody came when we called reception."),
    ("negative", "Overpriced and tiny. Noise from the street all night and "
                 "we were charged twice for parking."),
    ("mixed",    "Perfect location and friendly staff, but the room was "
                 "dated and the shower kept switching between hot and cold."),
]
new_pred = np.clip(model3.predict([t for _, t in new_reviews]),
                   SCORE_MIN, SCORE_MAX)
for (kind, text), p in zip(new_reviews, new_pred):
    print(f"\n[{kind}] predicted score {p:.2f}")
    print(f"  {text}")

print("\nDone.")
