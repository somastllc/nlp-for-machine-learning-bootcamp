
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = "dataset/clean_hotel_reviews.csv"
RANDOM_STATE = 42
LOWEST_SCORE = 2.5
HIGHEST_SCORE = 10

# --------------------------------
# 1) Load the clean dataset
# hotel-data-processing.py already removed the placeholders, joined what the guest
# liked and did not like into one text, normalized spaces and removed duplicates.
# One row = one hotel review with a score from 2.5 to 10.
# --------------------------------
df = pd.read_csv(DATA_PATH)
df=df.dropna(subset=["text", "score"])  # drop any rows with missing text or score, just in case
df["text"] = df["text"].astype(str).str.strip()  # ensure text is string type and remove leading/trailing whitespace
df=df[df["text"] != ""]  # drop any rows with empty text after stripping
print("\n=== 1) LOAD THE CLEAN DATASET ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum(), "| Duplicate text:", df["text"].duplicated().sum())
print("Median words per review:", df["text"].str.split().str.len().median())
long_reviews = df[df["text"].str.split().str.len() >= 20]
print("Example high score:", long_reviews[long_reviews["score"] == 10]["text"].iloc[0])
print("Example low score: ", long_reviews[long_reviews["score"] <= 3]["text"].iloc[0])

# --------------------------------
# 2) The target: classification or regression?
# Sentiment analysis = reading the opinion in a text. The output can be a class
# (positive / negative) or a number (how positive). Projects 1 and 2 predicted classes.
# Here we predict the review score as a NUMBER: regression.
#   Classification: every wrong class is equally wrong.
#   Regression: predicting 9 for a 10 is a small error, predicting 4 is a big one.
# Booking.com calculates the score from a few ratings the guest gives, so it has
# decimal values such as 7.5, 8.8 and 9.6, but always between 2.5 and 10.
# --------------------------------
print("\n=== 2) THE TARGET: REVIEW SCORE AS A NUMBER ===")
print(df["score"].describe().round(2))
print("Different score values:", df["score"].nunique())

# --------------------------------
# 3) Train/test split
# Same sizes as Project 1: 80% training, 20% test.
# No stratify: the target is a number, not a class.
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["score"], test_size=0.2, random_state=RANDOM_STATE
)

print("\n=== 3) TRAIN/TEST SPLIT ===")
print("Training reviews:", len(X_train), "| mean score:", round(y_train.mean(), 2))
print("Test reviews:    ", len(X_test), "| mean score:", round(y_test.mean(), 2))

# --------------------------------
# 4) Baseline: always predict the average score
# Regression metrics compare the predicted number with the true number:
#   MAE  (mean absolute error): average distance in score points. Lower is better.
#   RMSE (root mean squared error): like MAE, but big misses count more. Lower is better.
#   R²:  how much better than always predicting the average. 0 = no better, 1 = perfect.
#        So this baseline has R² = 0 by definition.
# A model is only useful if it beats this baseline.
# --------------------------------
baseline_predictions = np.full(len(y_test), y_train.mean())

print("\n=== 4) BASELINE: ALWAYS PREDICT THE AVERAGE ===")
print("  Prediction for every review:", round(y_train.mean(), 2))
print("  MAE :", round(mean_absolute_error(y_test, baseline_predictions), 3))
print("  RMSE:", round(root_mean_squared_error(y_test, baseline_predictions), 3))

# --------------------------------
# 5) TF-IDF + Linear Regression
# Same TF-IDF as before: single words and two-word phrases (ngram_range=(1, 2)),
# ignoring words found in only one training review (min_df=2). No stopword removal: step 8.
# Linear Regression gives every word a weight and adds them up into a score.
# Compare the training error with the test error.
# --------------------------------
linear_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)),
    ("model", LinearRegression()),
])
linear_model.fit(X_train, y_train)
linear_predictions = linear_model.predict(X_test)

print("\n=== 5) TF-IDF + LINEAR REGRESSION ===")
print("Vocabulary size learned from training text:", len(linear_model.named_steps["tfidf"].vocabulary_))
print("  Training MAE:", round(mean_absolute_error(y_train, linear_model.predict(X_train)), 3))
print("  Test MAE    :", round(mean_absolute_error(y_test, linear_predictions), 3))
print("  Test RMSE   :", round(root_mean_squared_error(y_test, linear_predictions), 3))
print("  Test R²     :", round(r2_score(y_test, linear_predictions), 3))
print("  Lowest and highest test prediction:", round(linear_predictions.min(), 2), "and", round(linear_predictions.max(), 2))

# --------------------------------
# 6) TF-IDF + Ridge: regression with regularization
# Step 5 shows OVERFITTING: with tens of thousands of word columns, Linear Regression
# memorizes the training reviews (training error near 0), and on new reviews it is
# worse than the baseline, with scores far outside 2.5-10.
# Ridge is Linear Regression with a penalty on large weights (regularization),
# so no single rare word can control the prediction.
# --------------------------------
ridge_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)),
    ("model", Ridge()),
])
ridge_model.fit(X_train, y_train)
ridge_predictions = ridge_model.predict(X_test)

print("\n=== 6) TF-IDF + RIDGE ===")
print("  Training MAE:", round(mean_absolute_error(y_train, ridge_model.predict(X_train)), 3))
print("  Test MAE    :", round(mean_absolute_error(y_test, ridge_predictions), 3))
print("  Test RMSE   :", round(root_mean_squared_error(y_test, ridge_predictions), 3))
print("  Test R²     :", round(r2_score(y_test, ridge_predictions), 3))

# --------------------------------
# 7) Keep predictions on the score scale
# A regression model does not know the scale ends at 2.5 and 10, so it can predict 11.
# np.clip moves anything below 2.5 up to 2.5 and anything above 10 down to 10.
# --------------------------------
clipped_predictions = np.clip(ridge_predictions, LOWEST_SCORE, HIGHEST_SCORE)

print("\n=== 7) KEEP PREDICTIONS ON THE 2.5-10 SCALE (Ridge) ===")
print("Lowest and highest raw prediction:", round(ridge_predictions.min(), 2), "and", round(ridge_predictions.max(), 2))
print("  Clipped MAE :", round(mean_absolute_error(y_test, clipped_predictions), 3))
print("  Clipped RMSE:", round(root_mean_squared_error(y_test, clipped_predictions), 3))
print("  Clipped R²  :", round(r2_score(y_test, clipped_predictions), 3))
print("  Predictions within 1 point of the true score:",
      round((abs(clipped_predictions - y_test) <= 1).mean() * 100, 1), "%")

# --------------------------------
# 8) Negation: why we kept the stopwords
# The English stopword list contains "not", "no" and "nothing".
# Removing them turns "not clean" into "clean", so a complaint can look like praise.
# We train the same Ridge model again, this time with stop_words="english".
# --------------------------------
stopword_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, stop_words="english")),
    ("model", Ridge()),
])
stopword_model.fit(X_train, y_train)
stopword_predictions = np.clip(stopword_model.predict(X_test), LOWEST_SCORE, HIGHEST_SCORE)

print("\n=== 8) NEGATION: WITH AND WITHOUT STOPWORD REMOVAL (Ridge, clipped) ===")
print("Stopwords kept    | MAE:", round(mean_absolute_error(y_test, clipped_predictions), 3),
      "| RMSE:", round(root_mean_squared_error(y_test, clipped_predictions), 3))
print("Stopwords removed | MAE:", round(mean_absolute_error(y_test, stopword_predictions), 3),
      "| RMSE:", round(root_mean_squared_error(y_test, stopword_predictions), 3))

for review in ["The room was not clean", "The staff were not helpful"]:
    print("Review:", review)
    print("  Stopwords kept    :", round(ridge_model.predict([review])[0], 2))
    print("  Stopwords removed :", round(stopword_model.predict([review])[0], 2))

# --------------------------------
# 9) What the model learned
# Ridge gives every word or phrase a weight. Negative weights pull the predicted
# score down; positive weights push it up.
# Some words only make sense in context: "fault" raises the score because guests
# write "couldn't fault anything". Search the reviews to see how a word is used.
# --------------------------------
feature_names = ridge_model.named_steps["tfidf"].get_feature_names_out()
weights = ridge_model.named_steps["model"].coef_
order = weights.argsort()

print("\n=== 9) WHAT THE MODEL LEARNED (Ridge) ===")
print("Top 10 words that lower the score:", feature_names[order[:10]].tolist())
print("Top 10 words that raise the score:", feature_names[order[-10:][::-1]].tolist())

# --------------------------------
# 10) Error analysis: where is the model wrong?
# First, the average prediction for each score band. Most scores are high,
# so low scores are pulled up toward the average.
# Then the biggest misses in both directions. Ask: is the review mixed? Was a negation lost?
# Does the text match the score? The score comes from separate ratings, so a guest can
# write a mild review and still give a low score. And remember hotel-data-processing.py,
# step 2: the model also learns HOW MUCH a guest complained, not only which words.
# --------------------------------
results = pd.DataFrame({"text": X_test, "true": y_test, "predicted": clipped_predictions})
results["error"] = results["predicted"] - results["true"]
results["score band"] = results["true"].round()

print("\n=== 10) ERROR ANALYSIS (Ridge, clipped) ===")
print("Average prediction for each true score band:")
print(results.groupby("score band")["predicted"].mean().round(2))

print("Three biggest overestimates (predicted much higher than the true score):")
for index, row in results.sort_values("error", ascending=False).head(3).iterrows():
    print("  - true:", row["true"], "| predicted:", round(row["predicted"], 2), "|", row["text"][:200])
print("Three biggest underestimates (predicted much lower than the true score):")
for index, row in results.sort_values("error").head(3).iterrows():
    print("  - true:", row["true"], "| predicted:", round(row["predicted"], 2), "|", row["text"][:200])

# --------------------------------
# 11) New reviews
# Predict reviews the model has never seen, clipped to the 2.5-10 scale.
# --------------------------------
new_reviews = [
    "Great location and very friendly staff, the room was spotless",
    "Breakfast was good but the room was small",
    "The bed was comfortable but the wifi did not work",
    "The room was dirty and the staff were rude",
]

print("\n=== 11) NEW REVIEWS (Ridge) ===")
for new_review in new_reviews:
    predicted_score = np.clip(ridge_model.predict([new_review])[0], LOWEST_SCORE, HIGHEST_SCORE)
    print(" ", round(predicted_score, 2), "|", new_review)