# Assignment 6 - Regression (practice)
# Run after data_processing_practice.py: python regression_practice.py >> output.txt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error as mae, r2_score, root_mean_squared_error as rmse
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

LOW, HIGH = 2.5, 10
SURPRISING_WORD = "fault"  # Task 9: change after reading the top-words output

def clip(p):
    return np.clip(p, LOW, HIGH)

def pipe(reg, stop=None):
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words=stop)), ("model", reg)])

# Task 2) Load + split (no stratify: the target is a number, not classes)
df = pd.read_csv("dataset/clean_hotel_reviews_practice.csv").fillna({"text": ""})
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["score"], test_size=0.2, random_state=7)
print("\n=== TASK 2) SPLIT ===")
print("Train:", len(X_train), "| mean", round(y_train.mean(), 3), "| Test:", len(X_test), "| mean", round(y_test.mean(), 3))

# Task 3) Baselines
print("\n=== TASK 3) BASELINES ===")
for name, value in [("mean", y_train.mean()), ("median", y_train.median())]:
    p = np.full(len(y_test), value)
    print(f"{name} ({value:.3f}) | MAE {mae(y_test, p):.3f} | RMSE {rmse(y_test, p):.3f}")

# Task 4) Five pipelines
models = {
    "1) Linear Regression": pipe(LinearRegression()),
    "2) Ridge a=0.1": pipe(Ridge(alpha=0.1)),
    "3) Ridge a=1": pipe(Ridge(alpha=1)),
    "4) Ridge a=10": pipe(Ridge(alpha=10)),
    "5) Ridge a=1 + stopwords removed": pipe(Ridge(alpha=1), "english"),
}
print("\n=== TASK 4) FIVE PIPELINES ===")
rows, preds = [], {}
for name, m in models.items():
    m.fit(X_train, y_train)
    preds[name] = m.predict(X_test)
    rows.append({"model": name, "train MAE": mae(y_train, m.predict(X_train)), "test MAE": mae(y_test, preds[name]),
                 "test RMSE": rmse(y_test, preds[name]), "test R2": r2_score(y_test, preds[name])})
table = pd.DataFrame(rows).set_index("model")
table["gap"] = table["test MAE"] - table["train MAE"]

# Task 5) Table
print("\n=== TASK 5) COMPARISON TABLE ===")
print(table.round(3).to_string())
print("Largest gap:", table["gap"].idxmax(), "| Lowest test MAE:", table["test MAE"].idxmin())

m3, m5 = models["3) Ridge a=1"], models["5) Ridge a=1 + stopwords removed"]
raw = preds["3) Ridge a=1"]

# Task 6) By hand: first 5 test reviews, model 3
print("\n=== TASK 6) METRICS BY HAND ===")
t, p = y_test.iloc[:5].to_numpy(), raw[:5]
e = p - t
for i in range(5):
    print(f"{i+1}: true {t[i]:.2f} | pred {p[i]:.3f} | error {e[i]:.3f} | |e| {abs(e[i]):.3f} | e^2 {e[i]**2:.3f}")
h_mae, h_rmse = np.abs(e).sum() / 5, np.sqrt((e ** 2).sum() / 5)
print(f"MAE by hand = {np.abs(e).sum():.3f} / 5 = {h_mae:.4f}")
print(f"RMSE by hand = sqrt({(e**2).sum():.3f} / 5) = {h_rmse:.4f}")
print("sklearn:", round(mae(t, p), 4), round(rmse(t, p), 4), "| Match:", np.isclose(h_mae, mae(t, p)) and np.isclose(h_rmse, rmse(t, p)))

# Task 7) Clipping
c = clip(raw)
print("\n=== TASK 7) CLIPPING (model 3) ===")
print("Raw min/max:", round(raw.min(), 3), round(raw.max(), 3), "| outside 2.5-10:", int(((raw < LOW) | (raw > HIGH)).sum()))
print("Before | MAE", round(mae(y_test, raw), 4), "RMSE", round(rmse(y_test, raw), 4), "R2", round(r2_score(y_test, raw), 4))
print("After  | MAE", round(mae(y_test, c), 4), "RMSE", round(rmse(y_test, c), 4), "R2", round(r2_score(y_test, c), 4))
print("Within 1 point:", round((np.abs(c - y_test) <= 1).mean() * 100, 1), "%")

# Task 8) Negation: model 3 vs model 5
c5 = clip(m5.predict(X_test))
print("\n=== TASK 8) NEGATION ===")
print("Model 3 | MAE", round(mae(y_test, c), 3), "RMSE", round(rmse(y_test, c), 3))
print("Model 5 | MAE", round(mae(y_test, c5), 3), "RMSE", round(rmse(y_test, c5), 3))
for r in ["The breakfast was not good", "The room was not clean at all", "I would not recommend this hotel to anyone"]:
    print(r, "| model 3:", round(clip(m3.predict([r])[0]), 2), "| model 5:", round(clip(m5.predict([r])[0]), 2))

# Task 9) What model 3 learned
names = m3.named_steps["tfidf"].get_feature_names_out()
w = m3.named_steps["model"].coef_
order = w.argsort()
print("\n=== TASK 9) WHAT MODEL 3 LEARNED ===")
print("Most negative:", names[order[:10]].tolist())
print("Most positive:", names[order[-10:][::-1]].tolist())
idx = np.where(names == SURPRISING_WORD)[0]
print(f"Word '{SURPRISING_WORD}' weight:", round(float(w[idx[0]]), 4) if len(idx) else "not in vocabulary")
has = X_train[X_train.str.contains(rf"\b{SURPRISING_WORD}\b", case=False, regex=True)]
print("Training reviews with it:", len(has))
for text in has.sample(min(3, len(has)), random_state=7):
    print("  -", text[:250])

# Task 10) Error analysis
res = pd.DataFrame({"text": X_test, "true": y_test, "predicted": c})
res["error"] = res["predicted"] - res["true"]
print("\n=== TASK 10) ERROR ANALYSIS ===")
print(res.groupby(res["true"].round())["predicted"].mean().round(2))
for title, asc in [("Biggest overestimates", False), ("Biggest underestimates", True)]:
    print(title + ":")
    for _, r in res.sort_values("error", ascending=asc).head(5).iterrows():
        print("  - true", r["true"], "| pred", round(r["predicted"], 2), "|", r["text"][:200])

# Task 11) New reviews
print("\n=== TASK 11) NEW REVIEWS ===")
for r in ["Excellent hotel, the staff were lovely and the room was spotless and quiet",
          "Perfect location right next to the metro, comfortable bed and a great breakfast",
          "Terrible stay, the room smelled of smoke and the staff were rude",
          "Dirty bathroom, noisy air conditioning and the reception ignored our complaints",
          "Lovely staff and good location but the room was tiny and the wifi was slow"]:
    print(" ", round(clip(m3.predict([r])[0]), 2), "|", r)
