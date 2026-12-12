# Assignment 6 - Part B

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path("dataset/clean_hotel_reviews_practice.csv")
TEST_SIZE = 0.2
RANDOM_STATE = 7
SCORE_MIN, SCORE_MAX = 2.5, 10.0
SURPRISING_WORD = "fault"     # chosen after inspecting the weights in task 9

pd.set_option("display.width", 140)
pd.set_option("display.max_colwidth", 120)


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def short(text, n=120):
    return text if len(text) <= n else text[: n - 3] + "..."


def tfidf(**extra):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, **extra)


# Load + split
heading("REGRESSION PRACTICE - HOTEL REVIEW SCORES")
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} cleaned reviews from {DATA_PATH}")

heading("TASK 2: TRAIN/TEST SPLIT (test_size=0.2, random_state=7, no stratify)")
X_train, X_test, y_train, y_test = train_test_split(
    df["review"], df["score"], test_size=TEST_SIZE, random_state=RANDOM_STATE)
print(f"{'Set':<8}{'Size':>8}{'Mean score':>12}{'Std':>8}")
for name, y in (("All", df["score"]), ("Train", y_train), ("Test", y_test)):
    print(f"{name:<8}{len(y):>8}{y.mean():>12.3f}{y.std():>8.3f}")

# Baselines
heading("TASK 3: BASELINES")
train_mean, train_median = y_train.mean(), y_train.median()
for name, value in (("Training mean", train_mean), ("Training median", train_median)):
    pred = np.full(len(y_test), value)
    print(f"{name:<16} = {value:.3f} -> test MAE {mean_absolute_error(y_test, pred):.4f} | "
          f"test RMSE {root_mean_squared_error(y_test, pred):.4f} | R2 {r2_score(y_test, pred):.4f}")

# Five pipelines
heading("TASK 4: FIVE PIPELINES")
models = {
    "1. LinearRegression": Pipeline([("tfidf", tfidf()), ("reg", LinearRegression())]),
    "2. Ridge(alpha=0.1)": Pipeline([("tfidf", tfidf()), ("reg", Ridge(alpha=0.1))]),
    "3. Ridge(alpha=1)": Pipeline([("tfidf", tfidf()), ("reg", Ridge(alpha=1))]),
    "4. Ridge(alpha=10)": Pipeline([("tfidf", tfidf()), ("reg", Ridge(alpha=10))]),
    "5. Ridge(alpha=1) + stop words": Pipeline([("tfidf", tfidf(stop_words="english")),
                                                ("reg", Ridge(alpha=1))]),
}
rows = {}
test_predictions = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_predictions[name] = test_pred
    rows[name] = {
        "Train MAE": mean_absolute_error(y_train, train_pred),
        "Test MAE": mean_absolute_error(y_test, test_pred),
        "Test RMSE": root_mean_squared_error(y_test, test_pred),
        "Test R2": r2_score(y_test, test_pred),
    }
    n_features = len(model.named_steps["tfidf"].vocabulary_)
    r = rows[name]
    print(f"{name:<32} features={n_features:>6} | train MAE {r['Train MAE']:.4f} | "
          f"test MAE {r['Test MAE']:.4f} | test RMSE {r['Test RMSE']:.4f} | test R2 {r['Test R2']:.4f}")
print(f"\nTraining examples: {len(X_train)} (compare with the number of features above)")

# Comparison
heading("TASK 5: COMPARISON TABLE")
table = pd.DataFrame.from_dict(rows, orient="index")
table["Gap (test - train MAE)"] = table["Test MAE"] - table["Train MAE"]
print(table.round(4).to_string())
print(f"\nLargest train/test gap (most overfitting): {table['Gap (test - train MAE)'].idxmax()}")
print(f"Lowest test MAE: {table['Test MAE'].idxmin()}")
print("\nMarkdown version:")
print("| Model | Train MAE | Test MAE | Test RMSE | Test R² | Gap |")
print("|---|---|---|---|---|---|")
for name, r in table.iterrows():
    print(f"| {name} | {r['Train MAE']:.4f} | {r['Test MAE']:.4f} | {r['Test RMSE']:.4f} | "
          f"{r['Test R2']:.4f} | {r['Gap (test - train MAE)']:.4f} |")

# Metrics by hand
heading("TASK 6: METRICS BY HAND (model 3, first five test reviews)")
m3 = "3. Ridge(alpha=1)"
pred3 = test_predictions[m3]
true5 = y_test.to_numpy()[:5]
pred5 = pred3[:5]
errors = pred5 - true5
for i, (t, p, e) in enumerate(zip(true5, pred5, errors), start=1):
    print(f"Review {i}: true={t:.1f} predicted={p:.4f} error={e:+.4f} |error|={abs(e):.4f} error^2={e * e:.4f}")
mae_hand = np.abs(errors).sum() / 5
rmse_hand = np.sqrt((errors ** 2).sum() / 5)
print(f"MAE  = ({' + '.join(f'{abs(e):.4f}' for e in errors)}) / 5 = {mae_hand:.4f}")
print(f"RMSE = sqrt(({' + '.join(f'{e * e:.4f}' for e in errors)}) / 5) = "
      f"sqrt({(errors ** 2).sum() / 5:.4f}) = {rmse_hand:.4f}")
print(f"sklearn: MAE={mean_absolute_error(true5, pred5):.4f} RMSE={root_mean_squared_error(true5, pred5):.4f} | "
      f"match: {np.isclose(mae_hand, mean_absolute_error(true5, pred5)) and np.isclose(rmse_hand, root_mean_squared_error(true5, pred5))}")

# Clipping
heading("TASK 7: KEEP PREDICTIONS ON THE SCALE (model 3)")
print(f"Lowest test prediction:  {pred3.min():.4f}")
print(f"Highest test prediction: {pred3.max():.4f}")
print(f"Predictions below {SCORE_MIN}: {(pred3 < SCORE_MIN).sum()} | above {SCORE_MAX}: {(pred3 > SCORE_MAX).sum()}")
clipped3 = np.clip(pred3, SCORE_MIN, SCORE_MAX)
print(f"{'':<10}{'MAE':>8}{'RMSE':>8}{'R2':>8}{'Within 1 pt':>13}")
for name, p in (("Raw", pred3), ("Clipped", clipped3)):
    within = np.mean(np.abs(p - y_test.to_numpy()) <= 1)
    print(f"{name:<10}{mean_absolute_error(y_test, p):>8.4f}{root_mean_squared_error(y_test, p):>8.4f}"
          f"{r2_score(y_test, p):>8.4f}{within:>13.2%}")

# Negation
heading("TASK 8: NEGATION - MODEL 3 vs MODEL 5")
negation_words = ["not", "no", "nothing", "never", "none", "nor", "cannot", "without", "isn", "wasn", "didn"]
print("Negation words removed by stop_words='english':",
      [w for w in negation_words if w in ENGLISH_STOP_WORDS])
print("Negation words kept:", [w for w in negation_words if w not in ENGLISH_STOP_WORDS])
negated = [
    "the breakfast was not good",
    "the room was not clean and the staff were not friendly",
    "nothing was wrong, I would never complain about this hotel",
]
p3 = np.clip(models[m3].predict(negated), SCORE_MIN, SCORE_MAX)
p5 = np.clip(models["5. Ridge(alpha=1) + stop words"].predict(negated), SCORE_MIN, SCORE_MAX)
analyzer5 = models["5. Ridge(alpha=1) + stop words"].named_steps["tfidf"].build_analyzer()
for text, a, b in zip(negated, p3, p5):
    print(f"\n{text!r}")
    print(f"  model 3: {a:.3f} | model 5: {b:.3f}")
    print(f"  tokens model 5 sees: {analyzer5(text)}")

# Weights
heading("TASK 9: WHAT MODEL 3 LEARNED")
vocab = models[m3].named_steps["tfidf"].get_feature_names_out()
coefs = models[m3].named_steps["reg"].coef_
order = np.argsort(coefs)
print(f"Intercept: {models[m3].named_steps['reg'].intercept_:.3f}")
print("\n10 most negative weights:")
for i in order[:10]:
    print(f"  {vocab[i]:<20}{coefs[i]:>+8.3f}")
print("\n10 largest positive weights:")
for i in order[::-1][:10]:
    print(f"  {vocab[i]:<20}{coefs[i]:>+8.3f}")

word_index = np.where(vocab == SURPRISING_WORD)[0][0]
contains = X_train[X_train.str.contains(rf"\b{SURPRISING_WORD}\b", case=False, regex=True)]
print(f"\nSurprising word: {SURPRISING_WORD!r} weight {coefs[word_index]:+.3f} | "
      f"training reviews containing it: {len(contains)} | their mean score: {y_train[contains.index].mean():.3f} "
      f"(all training: {y_train.mean():.3f})")
print("Three training reviews that contain it:")
for idx in contains.index[:3]:
    print(f"  score={y_train[idx]:.1f} | {short(X_train[idx], 150)}")

# Errors
heading("TASK 10: ERROR ANALYSIS (clipped model 3)")
errors_df = pd.DataFrame({"review": X_test.to_numpy(), "true": y_test.to_numpy(), "pred": clipped3})
errors_df["error"] = errors_df["pred"] - errors_df["true"]
errors_df["band"] = errors_df["true"].round().astype(int)
band_table = errors_df.groupby("band").agg(n=("true", "size"), mean_true=("true", "mean"),
                                           mean_pred=("pred", "mean"), MAE=("error", lambda e: e.abs().mean()))
print("Average prediction by rounded true score:")
print(band_table.round(3).to_string())

print("\n5 biggest overestimates (prediction much higher than the true score):")
for _, r in errors_df.nlargest(5, "error").iterrows():
    print(f"  true={r.true:.1f} pred={r.pred:.2f} error={r.error:+.2f} | {short(r.review)}")
print("\n5 biggest underestimates (prediction much lower than the true score):")
for _, r in errors_df.nsmallest(5, "error").iterrows():
    print(f"  true={r.true:.1f} pred={r.pred:.2f} error={r.error:+.2f} | {short(r.review)}")

# New reviews
heading("TASK 11: NEW REVIEWS (clipped model 3)")
new_reviews = [
    ("positive", "Amazing stay, the staff were so friendly and helpful and the room was spotless. Perfect location."),
    ("positive", "Lovely hotel with a great breakfast and very comfortable beds. Would definitely come back."),
    ("negative", "The room was dirty, the shower was broken and reception was rude. Never again."),
    ("negative", "Terrible noise all night, tiny room and overpriced. Very disappointing experience."),
    ("mixed", "Great location and friendly staff but the room was small and the wifi did not work."),
]
new_pred = np.clip(models[m3].predict([r for _, r in new_reviews]), SCORE_MIN, SCORE_MAX)
for (kind, text), p in zip(new_reviews, new_pred):
    print(f"  [{kind:<8}] predicted {p:.2f} | {text}")