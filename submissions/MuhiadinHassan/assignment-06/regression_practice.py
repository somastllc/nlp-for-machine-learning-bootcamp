"""Fit and evaluate the required TF-IDF hotel-score regression models."""
from pathlib import Path
import csv
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

DATA = Path("dataset/clean_hotel_reviews_practice.csv")
VEC = dict(ngram_range=(1, 2), min_df=2)

def read_data():
    with DATA.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["review"] for r in rows], np.asarray([float(r["Reviewer_Score"]) for r in rows])

def metrics(y, pred):
    return mean_absolute_error(y, pred), root_mean_squared_error(y, pred), r2_score(y, pred)

def main():
    print("\n" + "=" * 72)
    print("ASSIGNMENT 6 | PART B | TF-IDF REVIEW SCORE REGRESSION")
    print("=" * 72)
    texts, y = read_data()
    X_train_text, X_test_text, y_train, y_test = train_test_split(texts, y, test_size=0.2, random_state=7)
    print("\n[1] Train/test split (test_size=0.2, random_state=7)")
    print(f"Training rows: {len(y_train):,}; mean score: {y_train.mean():.4f}")
    print(f"Test rows: {len(y_test):,}; mean score: {y_test.mean():.4f}")
    print("No stratify: this is a continuous regression target, not a class label. Random splitting preserves the intended score distribution without inventing bins.")

    print("\n[2] Baselines")
    for label, val in (("Training mean", y_train.mean()), ("Training median", np.median(y_train))):
        pred = np.full(len(y_test), val)
        mae, rmse, _ = metrics(y_test, pred)
        print(f"{label} prediction={val:.4f} | MAE={mae:.4f} | RMSE={rmse:.4f}")

    specs = [
        ("1. TF-IDF + LinearRegression", LinearRegression(), False),
        ("2. TF-IDF + Ridge(alpha=0.1)", Ridge(alpha=0.1), False),
        ("3. TF-IDF + Ridge(alpha=1)", Ridge(alpha=1), False),
        ("4. TF-IDF + Ridge(alpha=10)", Ridge(alpha=10), False),
        ("5. TF-IDF English stop words + Ridge(alpha=1)", Ridge(alpha=1), True),
    ]
    fitted = {}
    # The first four models share the same vectorization. Reusing this
    # training-fitted matrix is mathematically equivalent and avoids building
    # an identical 500k-document TF-IDF matrix four separate times.
    base_vec = TfidfVectorizer(**VEC)
    X_train_base = base_vec.fit_transform(X_train_text)
    X_test_base = base_vec.transform(X_test_text)
    print("\n[3] Five models (fit vectorizer on training text only)")
    print("Model | Train MAE | Test MAE | Test RMSE | Test R2")
    for name, model, stop in specs:
        if stop:
            vec = TfidfVectorizer(**VEC, stop_words="english")
            Xtr = vec.fit_transform(X_train_text)
            Xte = vec.transform(X_test_text)
        else:
            vec = base_vec
            Xtr, Xte = X_train_base, X_test_base
        model.fit(Xtr, y_train)
        train_pred, test_pred = model.predict(Xtr), model.predict(Xte)
        train_mae = mean_absolute_error(y_train, train_pred)
        mae, rmse, r2 = metrics(y_test, test_pred)
        print(f"{name} | {train_mae:.4f} | {mae:.4f} | {rmse:.4f} | {r2:.4f}")
        fitted[name] = (vec, model, train_pred, test_pred)

    names = [s[0] for s in specs]
    v3, m3, train_pred3, pred3 = fitted[names[2]]
    print("\n[4] First-five hand calculation: model 3")
    errors = pred3[:5] - y_test[:5]
    abs_errors = np.abs(errors)
    sq_errors = errors ** 2
    for i, (actual, pred, err, ae, se) in enumerate(zip(y_test[:5], pred3[:5], errors, abs_errors, sq_errors), 1):
        print(f"{i}: review={X_test_text[i-1][:250]} | actual={actual:.2f}, prediction={pred:.4f}, error=pred-actual={err:.4f}, |error|={ae:.4f}, squared error={se:.6f}")
    hand_mae, hand_rmse = abs_errors.mean(), np.sqrt(sq_errors.mean())
    print(f"Hand MAE = sum absolute errors / 5 = {abs_errors.sum():.6f} / 5 = {hand_mae:.6f}")
    print(f"Hand RMSE = sqrt(sum squared errors / 5) = sqrt({sq_errors.sum():.6f} / 5) = {hand_rmse:.6f}")
    print(f"sklearn check: MAE={mean_absolute_error(y_test[:5], pred3[:5]):.6f}; RMSE={root_mean_squared_error(y_test[:5], pred3[:5]):.6f}")

    print("\n[5] Prediction range and clipping (model 3)")
    print(f"Raw prediction min={pred3.min():.4f}; max={pred3.max():.4f}")
    clipped = np.clip(pred3, 2.5, 10)
    mae, rmse, r2 = metrics(y_test, clipped)
    within = np.mean(np.abs(clipped-y_test) <= 1)
    print(f"Clipped to [2.5, 10]: MAE={mae:.4f}; RMSE={rmse:.4f}; R2={r2:.4f}; within 1 point={within:.2%}")
    print(f"Raw model 3: MAE={metrics(y_test, pred3)[0]:.4f}; RMSE={metrics(y_test, pred3)[1]:.4f}; R2={metrics(y_test, pred3)[2]:.4f}")

    print("\n[6] Negation examples: model 3 vs model 5")
    negated = ["The breakfast was not good and the room was uncomfortable.", "The staff were not helpful, and the hotel was not clean.", "The location was not bad, but the room was not very quiet."]
    v5, m5, _, _ = fitted[names[4]]
    for text in negated:
        p3 = m3.predict(v3.transform([text]))[0]
        p5 = m5.predict(v5.transform([text]))[0]
        print(f"Review: {text}\n  model 3={p3:.4f}; model 5={p5:.4f}")
    print("Interpretation: sklearn's English stop-word list contains 'not', so model 5 loses an important negation cue; the effect depends on the other remaining words and training correlations.")

    print("\n[7] Most negative and positive model 3 feature weights")
    terms = np.asarray(v3.get_feature_names_out())
    coefs = m3.coef_
    for title, ids in (("10 most negative", np.argsort(coefs)[:10]), ("10 most positive", np.argsort(coefs)[-10:][::-1])):
        print(title + ":")
        for i in ids:
            print(f"  {terms[i]}: {coefs[i]:+.6f}")
    # Select a non-obvious, high-magnitude unigram with training examples to
    # inspect rather than an arbitrary near-zero coefficient.
    freq = np.asarray((X_train_base != 0).sum(axis=0)).ravel()
    sentiment_obvious = {"good", "great", "excellent", "bad", "poor", "terrible", "clean", "dirty", "friendly", "rude"}
    candidate_ids = np.argsort(np.abs(coefs))[::-1]
    selected = next((i for i in candidate_ids if " " not in terms[i] and terms[i].isalpha() and terms[i] not in sentiment_obvious and freq[i] >= 3), candidate_ids[0])
    salient = terms[selected]
    matching = [(t, s) for t, s in zip(X_train_text, y_train) if salient in t.lower().split()][:3]
    if len(matching) < 3:
        # substring fallback covers tokenization/phrase nuances
        matching = [(t, s) for t, s in zip(X_train_text, y_train) if salient in t.lower()][:3]
    print(f"Surprising feature selected for context: {salient} (weight {coefs[np.where(terms == salient)[0][0]]:+.6f})")
    for text, score in matching:
        print(f"  score={score:.1f} | {text[:500]}")

    print("\n[8] Error analysis using clipped model 3 predictions")
    rounded = np.rint(y_test).astype(int)
    for score in sorted(set(rounded)):
        mask = rounded == score
        print(f"Rounded true score {score}: n={mask.sum():,}; average clipped prediction={clipped[mask].mean():.4f}")
    err = clipped - y_test
    over = np.argsort(err)[-5:][::-1]
    under = np.argsort(err)[:5]
    for title, ids in (("Five biggest overestimates", over), ("Five biggest underestimates", under)):
        print(title + ":")
        for i in ids:
            print(f"  true={y_test[i]:.1f}, predicted={clipped[i]:.3f}, error={err[i]:+.3f} | {X_test_text[i][:350]}")

    print("\n[9] Five new reviews (model 3 clipped predictions)")
    new_reviews = [
        "The room was spotless, the bed was comfortable, and the staff made our stay wonderful.",
        "Excellent location beside the station, friendly reception, and a delicious breakfast.",
        "The room smelled damp, the shower barely worked, and nobody responded to our complaint.",
        "Dirty bathroom, noisy street, and an uncomfortable mattress made this an exhausting stay.",
        "The hotel was clean and well located, but breakfast was poor and the room was much smaller than expected.",
    ]
    for text in new_reviews:
        pred = np.clip(m3.predict(v3.transform([text]))[0], 2.5, 10)
        print(f"{pred:.3f} | {text}")

if __name__ == "__main__":
    main()
