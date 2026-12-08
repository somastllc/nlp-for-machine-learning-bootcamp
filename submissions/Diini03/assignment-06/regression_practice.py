import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = "dataset/clean_hotel_reviews_practice.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 7
LOW, HIGH = 2.5, 10.0
SURPRISING_WORD = "fault"

NEGATED_REVIEWS = [
    "The breakfast was not good",
    "The room was not clean",
    "The staff were not friendly and the bed was not comfortable",
]

NEW_REVIEWS = {
    "Positive 1": "Lovely hotel, the staff were friendly and the room was spotless. Great breakfast too",
    "Positive 2": "Perfect location next to the station and a very comfortable bed. We will come back",
    "Negative 1": "Dirty room, rude reception and a very noisy night. I would not stay here again",
    "Negative 2": "The air conditioning was broken and nobody fixed it. Terrible value for the price",
    "Mixed": "The location and the staff were wonderful but the room was tiny and the wifi never worked",
}


def heading(number, title):
    print("\n=== " + str(number) + ") " + title + " ===")


def make_pipeline(model, **tfidf_options):
    options = {"ngram_range": (1, 2), "min_df": 2}
    options.update(tfidf_options)
    return Pipeline([("tfidf", TfidfVectorizer(**options)), ("model", model)])


def error_scores(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


df = pd.read_csv(DATA_PATH)
X_train, X_test, y_train, y_test = train_test_split(
    df["review"], df["score"], test_size=TEST_SIZE, random_state=RANDOM_STATE
)

heading(2, "LOAD THE CLEAN DATA AND SPLIT")
print("Cleaned reviews:", len(df), "| Columns:", df.columns.tolist())
print("Missing values:", int(df.isna().sum().sum()), "| Duplicate reviews:", int(df["review"].duplicated().sum()))
print("Settings: test_size =", TEST_SIZE, "| random_state =", RANDOM_STATE, "| no stratify")
print("Training reviews:", len(X_train), "| mean score:", round(y_train.mean(), 3))
print("Test reviews:    ", len(X_test), "| mean score:", round(y_test.mean(), 3))

heading(3, "BASELINES")
mean_prediction = y_train.mean()
median_prediction = y_train.median()
baseline_mean = error_scores(y_test, np.full(len(y_test), mean_prediction))
baseline_median = error_scores(y_test, np.full(len(y_test), median_prediction))
print("Training mean:  ", round(mean_prediction, 3), "| test MAE:", round(baseline_mean["MAE"], 3), "| test RMSE:", round(baseline_mean["RMSE"], 3), "| test R2:", round(baseline_mean["R2"], 3))
print("Training median:", round(median_prediction, 3), "| test MAE:", round(baseline_median["MAE"], 3), "| test RMSE:", round(baseline_median["RMSE"], 3), "| test R2:", round(baseline_median["R2"], 3))
print("Lower MAE:", "median" if baseline_median["MAE"] < baseline_mean["MAE"] else "mean")
print("Lower RMSE:", "median" if baseline_median["RMSE"] < baseline_mean["RMSE"] else "mean")
print("Skew check: mean", round(y_train.mean(), 3), "is below median", round(y_train.median(), 3), "->", bool(y_train.mean() < y_train.median()))

heading(4, "FIVE PIPELINES")
MODELS = {
    "1) TF IDF + LinearRegression": make_pipeline(LinearRegression()),
    "2) TF IDF + Ridge alpha=0.1": make_pipeline(Ridge(alpha=0.1)),
    "3) TF IDF + Ridge alpha=1": make_pipeline(Ridge(alpha=1)),
    "4) TF IDF + Ridge alpha=10": make_pipeline(Ridge(alpha=10)),
    "5) TF IDF stop words + Ridge alpha=1": make_pipeline(Ridge(alpha=1), stop_words="english"),
}
names = list(MODELS)
train_predictions = {}
test_predictions = {}
rows = {}
for name, pipeline in MODELS.items():
    pipeline.fit(X_train, y_train)
    train_predictions[name] = pipeline.predict(X_train)
    test_predictions[name] = pipeline.predict(X_test)
    test_scores = error_scores(y_test, test_predictions[name])
    rows[name] = {
        "Train MAE": mean_absolute_error(y_train, train_predictions[name]),
        "Test MAE": test_scores["MAE"],
        "Test RMSE": test_scores["RMSE"],
        "Test R2": test_scores["R2"],
    }
    print(name, "| features:", len(pipeline.named_steps["tfidf"].vocabulary_),
          "| train MAE:", round(rows[name]["Train MAE"], 3),
          "| test MAE:", round(rows[name]["Test MAE"], 3),
          "| test RMSE:", round(rows[name]["Test RMSE"], 3),
          "| test R2:", round(rows[name]["Test R2"], 3))
print("Number of training reviews:", len(X_train), "| number of features in model 1:", len(MODELS[names[0]].named_steps["tfidf"].vocabulary_))

heading(5, "COMPARISON TABLE")
table = pd.DataFrame(rows).T
table["Gap (test MAE minus train MAE)"] = table["Test MAE"] - table["Train MAE"]
print(table.round(3).to_string())
print("Baseline mean:   test MAE", round(baseline_mean["MAE"], 3), "| RMSE", round(baseline_mean["RMSE"], 3), "| R2", round(baseline_mean["R2"], 3))
print("Baseline median: test MAE", round(baseline_median["MAE"], 3), "| RMSE", round(baseline_median["RMSE"], 3), "| R2", round(baseline_median["R2"], 3))
print("Model with the largest gap:", table["Gap (test MAE minus train MAE)"].idxmax())
print("Model with the lowest test MAE:", table["Test MAE"].idxmin())
print("Gaps for alpha 0.1, 1 and 10:", [round(float(table.loc[name, "Gap (test MAE minus train MAE)"]), 3) for name in names[1:4]])

heading(6, "METRICS BY HAND FOR MODEL 3 ON THE FIRST FIVE TEST REVIEWS")
model_3 = MODELS[names[2]]
five_true = y_test.iloc[:5].to_numpy()
five_pred = test_predictions[names[2]][:5]
errors = five_pred - five_true
for position in range(5):
    print("Review", position + 1, "| true:", round(float(five_true[position]), 2), "| predicted:", round(float(five_pred[position]), 3),
          "| error (pred minus true):", round(float(errors[position]), 3), "| absolute error:", round(float(abs(errors[position])), 3),
          "| squared error:", round(float(errors[position] ** 2), 3))
by_hand_mae = float(np.sum(np.abs(errors)) / 5)
by_hand_rmse = float(np.sqrt(np.sum(errors ** 2) / 5))
print("MAE  = (sum of absolute errors) / 5 =", round(float(np.sum(np.abs(errors))), 3), "/ 5 =", round(by_hand_mae, 4))
print("RMSE = square root of ((sum of squared errors) / 5) = square root of", round(float(np.sum(errors ** 2)), 3), "/ 5 =", round(by_hand_rmse, 4))
print("sklearn MAE: ", round(mean_absolute_error(five_true, five_pred), 4))
print("sklearn RMSE:", round(root_mean_squared_error(five_true, five_pred), 4))
print("Matches sklearn:", bool(np.isclose(by_hand_mae, mean_absolute_error(five_true, five_pred)) and np.isclose(by_hand_rmse, root_mean_squared_error(five_true, five_pred))))

heading(7, "CLIP THE PREDICTIONS OF MODEL 3")
raw = test_predictions[names[2]]
clipped = np.clip(raw, LOW, HIGH)
print("Lowest test prediction: ", round(float(raw.min()), 3))
print("Highest test prediction:", round(float(raw.max()), 3))
print("Predictions below", LOW, ":", int((raw < LOW).sum()), "| above", HIGH, ":", int((raw > HIGH).sum()))
before_scores = error_scores(y_test, raw)
after_scores = error_scores(y_test, clipped)
print("Before clipping | MAE:", round(before_scores["MAE"], 4), "| RMSE:", round(before_scores["RMSE"], 4), "| R2:", round(before_scores["R2"], 4),
      "| within 1 point:", round(float((np.abs(raw - y_test.to_numpy()) <= 1).mean() * 100), 2), "%")
print("After clipping  | MAE:", round(after_scores["MAE"], 4), "| RMSE:", round(after_scores["RMSE"], 4), "| R2:", round(after_scores["R2"], 4),
      "| within 1 point:", round(float((np.abs(clipped - y_test.to_numpy()) <= 1).mean() * 100), 2), "%")

heading(8, "NEGATION: MODEL 3 AGAINST MODEL 5")
model_5 = MODELS[names[4]]
tokenizer = model_5.named_steps["tfidf"].build_analyzer()
vocab_3 = model_3.named_steps["tfidf"].vocabulary_
vocab_5 = model_5.named_steps["tfidf"].vocabulary_
print("Test MAE of model 3:", round(rows[names[2]]["Test MAE"], 3), "| model 5:", round(rows[names[4]]["Test MAE"], 3))
print("Features in model 3:", len(vocab_3), "| in model 5:", len(vocab_5))
print("'not' in the English stop word list:", "not" in ENGLISH_STOP_WORDS)
print("'not' as a feature in model 3:", "not" in vocab_3, "| in model 5:", "not" in vocab_5)
print("'not good' as a feature in model 3:", "not good" in vocab_3, "| in model 5:", "not good" in vocab_5)
for review in NEGATED_REVIEWS:
    words_kept_by_model_5 = [token for token in tokenizer(review) if " " not in token]
    removed = [word for word in review.lower().split() if word in ENGLISH_STOP_WORDS]
    print("\nReview:", review)
    print("  Model 3 prediction:", round(float(model_3.predict([review])[0]), 2), "| model 5 prediction:", round(float(model_5.predict([review])[0]), 2))
    print("  Words removed by stop_words english:", removed)
    print("  Words model 5 keeps:", words_kept_by_model_5)

heading(9, "WHAT MODEL 3 LEARNED")
feature_names = model_3.named_steps["tfidf"].get_feature_names_out()
weights = model_3.named_steps["model"].coef_
order = weights.argsort()
print("Intercept:", round(float(model_3.named_steps["model"].intercept_), 3))
print("10 most negative weights:")
for index in order[:10]:
    print("  ", feature_names[index].ljust(18), round(float(weights[index]), 3))
print("10 largest positive weights:")
for index in order[-10:][::-1]:
    print("  ", feature_names[index].ljust(18), round(float(weights[index]), 3))
word_position = list(feature_names).index(SURPRISING_WORD)
print("\nSurprising word:", SURPRISING_WORD, "| weight:", round(float(weights[word_position]), 3))
containing = X_train[X_train.str.lower().str.contains(r"\b" + SURPRISING_WORD + r"\b")]
print("Training reviews that contain it:", len(containing), "| their mean score:", round(float(y_train[containing.index].mean()), 3), "| mean score of all training reviews:", round(float(y_train.mean()), 3))
print("Three training reviews with the word:")
for index in containing.index[:3]:
    print("  - score", y_train[index], "|", X_train[index][:300])

heading(10, "ERROR ANALYSIS OF CLIPPED MODEL 3")
results = pd.DataFrame({"review": X_test, "true": y_test, "predicted": clipped})
results["error"] = results["predicted"] - results["true"]
results["band"] = results["true"].round().astype(int)
bands = results.groupby("band").agg(reviews=("true", "size"), mean_true=("true", "mean"), mean_predicted=("predicted", "mean"))
print("Average prediction for each rounded true score:")
print(bands.round(2).to_string())
print("\nFive biggest overestimates (predicted minus true):")
for _, row in results.sort_values("error", ascending=False).head(5).iterrows():
    print("  - true", row["true"], "| predicted", round(row["predicted"], 2), "|", row["review"][:250])
print("\nFive biggest underestimates:")
for _, row in results.sort_values("error").head(5).iterrows():
    print("  - true", row["true"], "| predicted", round(row["predicted"], 2), "|", row["review"][:250])

heading(11, "NEW REVIEWS WITH CLIPPED MODEL 3")
for label, review in NEW_REVIEWS.items():
    prediction = float(np.clip(model_3.predict([review])[0], LOW, HIGH))
    print(label.ljust(11), "| predicted score:", round(prediction, 2), "|", review)
