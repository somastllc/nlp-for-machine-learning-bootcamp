from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


df = pd.read_csv("dataset/cleaning_hotel_review.csv")

X = df["review_text"].astype(str)
y = df["Reviewer_Score"].astype(float).to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
       X , y,
        test_size=0.2,
        random_state=7,
    )
print(df.columns)

print("Training reviews:", len(X_train), "| mean score:", round(y_train.mean(), 3))
print("Test reviews:    ", len(X_test), "| mean score:", round(y_test.mean(), 3))
print(
        "Why no stratify: Reviewer_Score is a continuous/many-valued numeric target "
        "rather than a small set of discrete class labels, so stratified class-proportion "
        "splitting does not directly apply without binning."
    )
train_mean = np.mean(y_train)
train_median = np.median(y_train)

pred_mean = np.full(shape=len(y_test), fill_value=train_mean)
pred_median = np.full(shape=len(y_test), fill_value=train_median)

mae_mean = mean_absolute_error(y_test, pred_mean)
rmse_mean = root_mean_squared_error(y_test, pred_mean)

mae_median = mean_absolute_error(y_test, pred_median)
rmse_median = root_mean_squared_error(y_test, pred_median)

#Baselines
print(f"Train Mean ({train_mean:.4f}) -> MAE: {mae_mean:.4f}, RMSE: {rmse_mean:.4f}")
print(f"Train Median ({train_median:.4f}) -> MAE: {mae_median:.4f}, RMSE: {rmse_median:.4f}")

models = [
    ("1. TF-IDF + LinearRegression()", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("reg", LinearRegression())
    ])),
    ("2. TF-IDF + Ridge(alpha=0.1)", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("reg", Ridge(alpha=0.1))
    ])),
    ("3. TF-IDF + Ridge(alpha=1)", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("reg", Ridge(alpha=1.0))
    ])),
    ("4. TF-IDF + Ridge(alpha=10)", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("reg", Ridge(alpha=10.0))
    ])),
    ("5. TF-IDF (stop_words='english') + Ridge(alpha=1)", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("reg", Ridge(alpha=1.0))
    ])),
]

results = []
fitted_pipes = {}

for name, pipe in models:
    pipe.fit(X_train, y_train)
    fitted_pipes[name] = pipe

    train_pred = pipe.predict(X_train)
    test_pred = pipe.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae = mean_absolute_error(y_test, test_pred)
    test_rmse = root_mean_squared_error(y_test, test_pred)
    test_r2 = r2_score(y_test, test_pred)

    results.append({
        "Model": name,
        "Train MAE": round(train_mae, 4),
        "Test MAE": round(test_mae, 4),
        "Test RMSE": round(test_rmse, 4),
        "Test R2": round(test_r2, 4),
        "Gap (Test-Train)": round(test_mae - train_mae, 4),
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))


model3 = fitted_pipes["3. TF-IDF + Ridge(alpha=1)"]
y_test_pred_3 = model3.predict(X_test)

#Metrics
y_true_5 = np.asarray(y_test[:5], dtype=float)
y_pred_5 = np.asarray(y_test_pred_3[:5], dtype=float)

abs_errors_5 = np.abs(y_true_5 - y_pred_5)
sq_errors_5 = (y_true_5 - y_pred_5) ** 2

for i in range(5):
    review_preview = str(X_test.iloc[i])[:60].replace("\n", " ")
    print(
        f"Row {i+1}: true={y_true_5[i]:.4f}, pred={y_pred_5[i]:.4f}, "
        f"|err|={abs_errors_5[i]:.4f}, err^2={sq_errors_5[i]:.4f} | {review_preview}"
    )

hand_mae_5 = np.mean(abs_errors_5)
hand_rmse_5 = np.sqrt(np.mean(sq_errors_5))
sk_mae_5 = mean_absolute_error(y_true_5, y_pred_5)
sk_rmse_5 = root_mean_squared_error(y_true_5, y_pred_5)

print(f"Sum(|err|) = {np.sum(abs_errors_5):.4f} -> Hand MAE = {hand_mae_5:.4f} (sklearn: {sk_mae_5:.4f})")
print(f"Mean(err^2) = {np.mean(sq_errors_5):.4f} -> Hand RMSE = {hand_rmse_5:.4f} (sklearn: {sk_rmse_5:.4f})")


print(f"Unclipped min pred: {np.min(y_test_pred_3):.4f}, max pred: {np.max(y_test_pred_3):.4f}")

y_pred_3_clipped = np.clip(y_test_pred_3, 2.5, 10.0)
print(f"Clipped min pred: {np.min(y_pred_3_clipped):.4f}, max pred: {np.max(y_pred_3_clipped):.4f}")

clip_mae = mean_absolute_error(y_test, y_pred_3_clipped)
clip_rmse = root_mean_squared_error(y_test, y_pred_3_clipped)
clip_r2 = r2_score(y_test, y_pred_3_clipped)
within_1_pt = np.mean(np.abs(np.asarray(y_test, dtype=float) - y_pred_3_clipped) <= 1.0)

print(f"Clipped MAE: {clip_mae:.4f} (was {mean_absolute_error(y_test, y_test_pred_3):.4f})")
print(f"Clipped RMSE: {clip_rmse:.4f} (was {root_mean_squared_error(y_test, y_test_pred_3):.4f})")
print(f"Clipped R2: {clip_r2:.4f} (was {r2_score(y_test, y_test_pred_3):.4f})")
print(f"Proportion within 1 point of true score: {within_1_pt:.4f} ({within_1_pt*100:.2f}%)")


model5 = fitted_pipes["5. TF-IDF (stop_words='english') + Ridge(alpha=1)"]

#Negation
negated_reviews = [
    "the breakfast was not good",
    "the room was not clean at all",
    "staff were not helpful during check in",
]
preds_m3_neg = model3.predict(negated_reviews)
preds_m5_neg = model5.predict(negated_reviews)

for rev, p3, p5 in zip(negated_reviews, preds_m3_neg, preds_m5_neg):
    print(f"Review: '{rev}' -> Model 3: {p3:.4f} | Model 5 (stop_words): {p5:.4f}")

#What the Model Learned (Model 3 Weights)
vec3 = model3.named_steps["tfidf"]
reg3 = model3.named_steps["reg"]
feature_names = np.array(vec3.get_feature_names_out())
coefs = reg3.coef_

top_neg_idx = np.argsort(coefs)[:10]
top_pos_idx = np.argsort(coefs)[-10:][::-1]

print("Top 10 Negative Weights:")
for idx in top_neg_idx:
    print(f" {feature_names[idx]}: {coefs[idx]:.4f}")

print("Top 10 Positive Weights:")
for idx in top_pos_idx:
    print(f" {feature_names[idx]}: {coefs[idx]:.4f}")


chosen_word = feature_names[top_neg_idx[0]]
print(f"\nSample training reviews containing '{chosen_word}':")
matching_train = [(txt, sc) for txt, sc in zip(X_train, y_train) if chosen_word in str(txt).lower()][:3]
for txt, sc in matching_train:
    print(f" [Score: {sc}] {str(txt)[:140]}...")

#Error Analysis (Clipped Model 3 Predictions)
y_test_arr = np.asarray(y_test, dtype=float)
errors = y_pred_3_clipped - y_test_arr # positive = overestimate, negative = underestimate

error_df = pd.DataFrame({
    "review": X_test.values,
    "true": y_test_arr,
    "pred": y_pred_3_clipped,
    "error": errors,
    "rounded_true": np.round(y_test_arr),
})

print("Mean clipped prediction by rounded true score:")
print(error_df.groupby("rounded_true")["pred"].agg(["count", "mean"]).round(4))

print("\nTop 5 Overestimates (pred >> true):")
for _, row in error_df.sort_values(by="error", ascending=False).head(5).iterrows():
    print(f" true={row['true']:.1f}, pred={row['pred']:.4f}, err=+{row['error']:.4f} | {str(row['review'])[:110]}...")

print("\nTop 5 Underestimates (pred << true):")
for _, row in error_df.sort_values(by="error", ascending=True).head(5).iterrows():
    print(f" true={row['true']:.1f}, pred={row['pred']:.4f}, err={row['error']:.4f} | {str(row['review'])[:110]}...")

#New Reviews 
new_reviews = [
    ("Positive 1", "Amazing stay! Spotless room, super friendly staff, and a delicious breakfast."),
    ("Positive 2", "Loved the location near the station, comfortable bed, and quiet atmosphere."),
    ("Negative 1", "Terrible experience. Dirty bathroom, broken air conditioning, and rude reception."),
    ("Negative 2", "Worst hotel ever. Noisy street all night, stained sheets, and overpriced."),
    ("Mixed 1", "The staff were very welcoming and the location is great, but the room was tiny and outdated."),
]
new_texts = [r[1] for r in new_reviews]
new_preds = np.clip(model3.predict(new_texts), 2.5, 10.0)

for (label, text), pred in zip(new_reviews, new_preds):
    print(f"{label} -> Pred: {pred:.4f} | {text}")

