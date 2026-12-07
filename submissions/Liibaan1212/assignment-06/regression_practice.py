"""Assignment 6 - Step 2: TF-IDF + regression models for hotel review scores."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error,
                             r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

INPUT = "dataset/clean_hotel_reviews_practice.csv"
SURPRISING_WORD = "fault"   # chosen after looking at the weights (task 9)

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 140)


def heading(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


# ---------------------------------------------------------------- Task 2b
heading("TASK 2 (continued) - LOAD CLEANED DATA AND SPLIT")
df = pd.read_csv(INPUT)
print("Cleaned rows loaded:", len(df))
X_train, X_test, y_train, y_test = train_test_split(
    df["Review"], df["Reviewer_Score"], test_size=0.2, random_state=7)
print(f"Train size: {len(X_train)}  mean score: {y_train.mean():.4f}")
print(f"Test size:  {len(X_test)}  mean score: {y_test.mean():.4f}")

# ---------------------------------------------------------------- Task 3
heading("TASK 3 - BASELINES")
mean_pred = np.full(len(y_test), y_train.mean())
median_pred = np.full(len(y_test), y_train.median())
print(f"Training mean:   {y_train.mean():.4f}")
print(f"Training median: {y_train.median():.4f}")
for name, p in [("Mean baseline", mean_pred), ("Median baseline", median_pred)]:
    print(f"{name:16s} MAE={mean_absolute_error(y_test, p):.4f}  "
          f"RMSE={root_mean_squared_error(y_test, p):.4f}")

# ---------------------------------------------------------------- Task 4
heading("TASK 4 - FIVE PIPELINES")


def tfidf(**kw):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, **kw)


models = {
    "1 LinearRegression": make_pipeline(tfidf(), LinearRegression()),
    "2 Ridge a=0.1": make_pipeline(tfidf(), Ridge(alpha=0.1)),
    "3 Ridge a=1": make_pipeline(tfidf(), Ridge(alpha=1)),
    "4 Ridge a=10": make_pipeline(tfidf(), Ridge(alpha=10)),
    "5 Ridge a=1 stopwords": make_pipeline(tfidf(stop_words="english"), Ridge(alpha=1)),
}
rows = []
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    tr = pipe.predict(X_train)
    te = pipe.predict(X_test)
    r = dict(Model=name,
             Train_MAE=mean_absolute_error(y_train, tr),
             Test_MAE=mean_absolute_error(y_test, te),
             Test_RMSE=root_mean_squared_error(y_test, te),
             Test_R2=r2_score(y_test, te))
    rows.append(r)
    print(f"{name:24s} train MAE={r['Train_MAE']:.4f}  test MAE={r['Test_MAE']:.4f}  "
          f"test RMSE={r['Test_RMSE']:.4f}  test R2={r['Test_R2']:.4f}  "
          f"n_features={len(pipe[0].vocabulary_)}")

# ---------------------------------------------------------------- Task 5
heading("TASK 5 - COMPARISON TABLE")
table = pd.DataFrame(rows).set_index("Model")
table["Gap (test-train MAE)"] = table["Test_MAE"] - table["Train_MAE"]
print(table.round(4).to_string())

m3 = models["3 Ridge a=1"]
m5 = models["5 Ridge a=1 stopwords"]

# ---------------------------------------------------------------- Task 6
heading("TASK 6 - METRICS BY HAND (first 5 test reviews, model 3)")
y5 = y_test.iloc[:5].to_numpy()
p5 = m3.predict(X_test.iloc[:5])
err = p5 - y5
print(f"{'#':>2} {'true':>6} {'pred':>8} {'error':>8} {'|error|':>8} {'error^2':>9}")
for i in range(5):
    print(f"{i+1:>2} {y5[i]:6.2f} {p5[i]:8.4f} {err[i]:8.4f} {abs(err[i]):8.4f} {err[i]**2:9.4f}")
abs_sum, sq_sum = np.abs(err).sum(), (err ** 2).sum()
print(f"\nSum |error| = {abs_sum:.4f}  -> MAE  = {abs_sum:.4f} / 5 = {abs_sum/5:.4f}")
print(f"Sum error^2 = {sq_sum:.4f}  -> MSE  = {sq_sum:.4f} / 5 = {sq_sum/5:.4f}")
print(f"RMSE = sqrt({sq_sum/5:.4f}) = {np.sqrt(sq_sum/5):.4f}")
print(f"sklearn MAE  = {mean_absolute_error(y5, p5):.4f}")
print(f"sklearn RMSE = {root_mean_squared_error(y5, p5):.4f}")
print("Matches:", np.isclose(abs_sum/5, mean_absolute_error(y5, p5)) and
      np.isclose(np.sqrt(sq_sum/5), root_mean_squared_error(y5, p5)))

# ---------------------------------------------------------------- Task 7
heading("TASK 7 - CLIPPING PREDICTIONS (model 3)")
raw = m3.predict(X_test)
clipped = np.clip(raw, 2.5, 10)
print(f"Lowest raw prediction:  {raw.min():.4f}")
print(f"Highest raw prediction: {raw.max():.4f}")
print(f"Predictions above 10: {(raw > 10).sum()}   below 2.5: {(raw < 2.5).sum()}")
for name, p in [("Raw", raw), ("Clipped", clipped)]:
    print(f"{name:8s} MAE={mean_absolute_error(y_test, p):.4f}  "
          f"RMSE={root_mean_squared_error(y_test, p):.4f}  "
          f"R2={r2_score(y_test, p):.4f}  "
          f"within 1 point={np.mean(np.abs(p - y_test) <= 1):.4f}")

# ---------------------------------------------------------------- Task 8
heading("TASK 8 - NEGATION (model 3 vs model 5)")
negated = [
    "the breakfast was not good",
    "the staff were not friendly and the room was not clean",
    "the location was not bad and the bed was not uncomfortable",
]
positive_versions = [
    "the breakfast was good",
    "the staff were friendly and the room was clean",
    "the location was bad and the bed was uncomfortable",
]
print("What stop_words='english' removes from these sentences:")
vec3, vec5 = m3[0], m5[0]
for s in negated:
    kept3 = [w for w in vec3.build_analyzer()(s) if " " not in w]
    kept5 = [w for w in vec5.build_analyzer()(s) if " " not in w]
    print(f"  '{s}'\n    model 3 unigrams: {kept3}\n    model 5 unigrams: {kept5}")
print(f"\n{'review':62s} {'model 3':>8s} {'model 5':>8s}")
for s in negated + positive_versions:
    print(f"{s:62s} {m3.predict([s])[0]:8.3f} {m5.predict([s])[0]:8.3f}")
print("('not' in stop-word list:", "not" in vec5.get_stop_words(), ")")

# ---------------------------------------------------------------- Task 9
heading("TASK 9 - WHAT MODEL 3 LEARNED")
vec, ridge = m3[0], m3[1]
words = np.array(vec.get_feature_names_out())
coefs = ridge.coef_
order = np.argsort(coefs)
print("10 most NEGATIVE weights:")
for i in order[:10]:
    print(f"  {words[i]:25s} {coefs[i]:8.4f}")
print("\n10 most POSITIVE weights:")
for i in order[::-1][:10]:
    print(f"  {words[i]:25s} {coefs[i]:8.4f}")

if SURPRISING_WORD != "SET_ME":
    print(f"\nSurprising word: '{SURPRISING_WORD}'")
    idx = list(words).index(SURPRISING_WORD)
    mask = X_train.str.lower().str.contains(r"\b" + SURPRISING_WORD + r"\b", regex=True)
    print(f"Weight: {coefs[idx]:.4f}   training reviews containing it: {mask.sum()}   "
          f"mean score of those: {y_train[mask].mean():.3f}   (overall train mean {y_train.mean():.3f})")
    for k, (t, s) in enumerate(zip(X_train[mask].head(3), y_train[mask].head(3)), 1):
        print(f"  [{k}] score={s}: {t[:300]}")

# ---------------------------------------------------------------- Task 10
heading("TASK 10 - ERROR ANALYSIS (clipped model 3)")
res = pd.DataFrame({"Review": X_test.values, "true": y_test.values, "pred": clipped})
res["band"] = np.round(res["true"]).astype(int)
res["error"] = res["pred"] - res["true"]
band = res.groupby("band").agg(n=("true", "size"), avg_pred=("pred", "mean"))
band["avg_true"] = res.groupby("band")["true"].mean()
print("Average prediction by true score band (rounded true score):")
print(band.round(3).to_string())


def show(sub, title):
    print("\n" + title)
    for _, r in sub.iterrows():
        print(f"  true={r.true:4.1f} pred={r.pred:5.2f} err={r.error:+5.2f} | {r.Review[:260]}")


show(res.nlargest(5, "error"), "5 biggest OVERESTIMATES (pred >> true):")
show(res.nsmallest(5, "error"), "5 biggest UNDERESTIMATES (pred << true):")

# ---------------------------------------------------------------- Task 11
heading("TASK 11 - NEW REVIEWS (clipped model 3)")
new_reviews = [
    ("positive", "Wonderful stay. The staff were incredibly friendly, the room was spotless and the breakfast was delicious. Great location, close to the metro."),
    ("positive", "Lovely hotel with a comfortable bed and a fantastic view. Check in was quick and everyone was helpful. We would happily come back."),
    ("negative", "Terrible experience. The room was dirty, the air conditioning did not work and the staff were rude when we complained. Never again."),
    ("negative", "Noisy, overpriced and the bathroom smelled of smoke. Waited an hour to check in and nobody apologised."),
    ("mixed", "The location was excellent and the staff were kind, but the room was tiny and the wifi kept dropping. Breakfast was average."),
]
for kind, text in new_reviews:
    p = float(np.clip(m3.predict([text])[0], 2.5, 10))
    print(f"[{kind:8s}] predicted {p:5.2f} | {text}")

# ---------------------------------------------------------------- Extra
heading("EXTRA - CAN MODEL 3 FIND UNHAPPY GUESTS? (supports the report paragraph)")
unhappy = (res["true"] <= 6).to_numpy()
print(f"Truly unhappy guests (true score <= 6): {unhappy.sum()} of {len(res)} ({unhappy.mean():.1%})")
for thr in (6, 7, 7.5):
    flagged = (res["pred"] <= thr).to_numpy()
    tp = (flagged & unhappy).sum()
    print(f"Flag if predicted <= {thr:<4}: flagged={flagged.sum():5d}  "
          f"caught={tp:4d}  recall={tp/unhappy.sum():.3f}  precision={tp/max(flagged.sum(),1):.3f}")
print(f"Mean absolute error on truly unhappy guests: {res.loc[unhappy,'error'].abs().mean():.3f} "
      f"(mean signed error {res.loc[unhappy,'error'].mean():+.3f})")
print(f"Mean absolute error on happy guests (>6):    {res.loc[~unhappy,'error'].abs().mean():.3f} "
      f"(mean signed error {res.loc[~unhappy,'error'].mean():+.3f})")
