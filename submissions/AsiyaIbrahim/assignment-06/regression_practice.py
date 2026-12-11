"""Assignment 6: TF-IDF hotel rating regression, diagnostics, and practical report.

Run from any working directory, after data_processing_practice.py.
Requirements: pandas, numpy, scikit-learn>=1.4 (root_mean_squared_error).
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE = Path(__file__).resolve().parent
# Work from the course repository root or from the submission folder.
def find_data_dir():
    for folder in (BASE, *BASE.parents):
        candidate = folder / "dataset" / "hotel_reviews.csv"
        if candidate.exists():
            return candidate.parent
    return BASE / "dataset"

DATA = find_data_dir()
CLEAN = DATA / "clean_hotel_reviews_practice.csv"
ANSWERS = BASE / "answers.md"
LOW, HIGH = 2.5, 10.0
SEED = 7


def heading(number, title):
    print(f"\n=== REGRESSION TASK {number}: {title} ===")


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}"


def metrics(y, pred):
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(root_mean_squared_error(y, pred)),
        "R2": float(r2_score(y, pred)),
    }


def make_model(regressor, stop_words=None):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words=stop_words)),
        ("model", regressor),
    ])


def short_review(s, max_chars=160):
    s = " ".join(str(s).split())
    return s if len(s) <= max_chars else s[:max_chars - 3] + "..."


def markdown_table(rows, fields):
    header = "| " + " | ".join(fields) + " |"
    line = "| " + " | ".join(["---"] * len(fields)) + " |"
    entries = ["| " + " | ".join(str(row[field]).replace("|", "\\|") for field in fields) + " |" for row in rows]
    return "\n".join([header, line, *entries])


def report(result):
    """Replace only the marked Practical section in answers.md with measured data."""
    d = result
    models = d["models"]
    # Numbered practical answers stay close to the assignment's task structure.
    lines = ["## Part B – Practical", "", "All numbers in this section were produced by the two Python scripts using the local hotel dataset and `random_state=7`.", ""]

    lines.extend([
        "### Task 1 – Explore", "",
        f"The raw dataset has **{d['raw_rows']:,} rows** and a mean review score of **{fmt(d['raw_mean'])}**. There are **{d['unique_scores']} different score values**, **{d['no_positive']:,}** `No Positive` placeholders, and **{d['no_negative']:,}** `No Negative` placeholders. Missing-value counts are in `output.txt` under Processing Task 1.", "",
        "### Task 2 – Clean and split", "",
        f"After removing placeholders, joining the two review fields, normalizing spaces, dropping empty reviews, and removing duplicate review texts, **{d['clean_rows']:,} reviews** remain. The 80/20 split gave **{d['train_size']:,} training reviews** (mean score **{fmt(d['train_mean'])}**) and **{d['test_size']:,} test reviews** (mean score **{fmt(d['test_mean'])}**). We did not use `stratify` because the target is a numeric regression score, not a category; exact-score stratification would change the task and may fail for rare scores.", "",
        "### Task 3 – Baselines", "",
        f"The mean baseline has MAE **{fmt(d['baseline_mean']['MAE'])}** and RMSE **{fmt(d['baseline_mean']['RMSE'])}**. The median baseline has MAE **{fmt(d['baseline_median']['MAE'])}** and RMSE **{fmt(d['baseline_median']['RMSE'])}**. " + ("The **median baseline** has the lower test MAE. Median predictions often reduce absolute error, although the training median is not guaranteed to win on every test set." if d['baseline_median']['MAE'] < d['baseline_mean']['MAE'] else ("The **mean baseline** has the lower test MAE. Even though the median minimizes absolute deviations on the training data, the test distribution may be different." if d['baseline_mean']['MAE'] < d['baseline_median']['MAE'] else "The two baselines have the same test MAE; the median minimizes absolute deviations on the training data.")), "",
        "### Task 4 – Five pipelines", "",
        "I trained the five required TF-IDF regression pipelines using the same 80/20 split. Model 5 removes English stopwords; models 1–4 keep them. The comparison below shows the training error and the evaluation results for each model.", "",
        "### Task 5 – Comparison and overfitting", "",
    ])
    table_rows = [{
        "Model": name,
        "Train MAE": fmt(data['train_MAE']),
        "Test MAE": fmt(data['MAE']),
        "Test RMSE": fmt(data['RMSE']),
        "Test R²": fmt(data['R2']),
    } for name, data in models.items()]
    lines.extend([markdown_table(table_rows, ["Model", "Train MAE", "Test MAE", "Test RMSE", "Test R²"]), ""])
    maxgap_name = max(models, key=lambda name: models[name]['MAE'] - models[name]['train_MAE'])
    gap01 = models['Ridge 0.1']['MAE'] - models['Ridge 0.1']['train_MAE']
    gap1 = models['Ridge 1']['MAE'] - models['Ridge 1']['train_MAE']
    gap10 = models['Ridge 10']['MAE'] - models['Ridge 10']['train_MAE']
    best_test_name = min(models, key=lambda name: models[name]['MAE'])
    lines.extend([
        f"The largest test-minus-training MAE gap belongs to **{maxgap_name}** in this run. For Ridge, the gaps at alpha 0.1, 1, and 10 are **{fmt(gap01)}**, **{fmt(gap1)}**, and **{fmt(gap10)}** rating points, respectively. "
        f"The smallest test MAE is from **{best_test_name}**, but choosing a model after inspecting test results can make the estimate too optimistic. A correct approach is to use cross-validation or a validation set on training data to choose alpha, and keep the test set untouched for final evaluation.", "",
        "### Task 6 – Manual metrics on five test reviews", "",
    ])
    handrows = [{"Review": i + 1, "True score": fmt(t), "Model 3 predicted": fmt(p), "Error (true − predicted)": fmt(e), "Absolute error": fmt(abs(e)), "Squared error": fmt(e * e)} for i, (t, p, e) in enumerate(d['first5'])]
    lines.extend([
        markdown_table(handrows, ["Review", "True score", "Model 3 predicted", "Error (true − predicted)", "Absolute error", "Squared error"]), "",
        f"Manual MAE = ({' + '.join(fmt(abs(e)) for _, _, e in d['first5'])}) / 5 = **{fmt(d['hand_mae'])}**. Manual RMSE = sqrt(({' + '.join(fmt(e*e) for _, _, e in d['first5'])}) / 5) = **{fmt(d['hand_rmse'])}**. Both match scikit-learn on the same five rows within floating-point precision.", "",
        "### Task 7 – Keep predictions on the score scale", "",
        f"Model 3's raw test predictions range from **{fmt(d['raw_min'])}** to **{fmt(d['raw_max'])}**. After clipping to 2.5–10, MAE is **{fmt(d['clip']['MAE'])}**, RMSE is **{fmt(d['clip']['RMSE'])}**, R² is **{fmt(d['clip']['R2'])}**, and **{fmt(d['within1'], 1)}%** of predictions are within one point. " + ("Clipping improved the MAE because it moved invalid predictions back into the valid score range." if d['clip']['MAE'] < models['Ridge 1']['MAE'] - 1e-10 else "Clipping did not change MAE in this run (or the change was too small to show). It still guarantees that no reported score falls outside the hotel's valid range."), "",
        "### Task 8 – Negation", "",
    ])
    negrows = [{"Review": s, "Stopwords kept (model 3)": fmt(a), "Stopwords removed (model 5)": fmt(b)} for s, a, b in d['negation']]
    lines.extend([
        markdown_table(negrows, ["Review", "Stopwords kept (model 3)", "Stopwords removed (model 5)"]), "",
        "English stopword removal can delete important words such as `not`, `no`, and `never`. This can hide a complaint when the model reads a phrase without its negative word. The table shows the actual differences for my three new examples; a difference in prediction does not by itself prove which score is correct.", "",
        "### Task 9 – What the model learned", "",
        f"Model 3's strongest negative features are: {', '.join('`'+x+'`' for x in d['negative_features'])}. Its strongest positive features are: {', '.join('`'+x+'`' for x in d['positive_features'])}. These words can make sense when they appear in the right context, but a word's weight is a pattern learned from the training data, not a fixed dictionary meaning.", "",
        f"I inspected the feature **`{d['surprising_feature']}`**, with weight **{fmt(d['surprising_weight'])}**, and training reviews containing it:", "",
    ])
    for s in d['surprising_examples']:
        lines.append(f"- “{short_review(s, 200)}”")
    lines.extend([
        "", f"This feature received its weight because of the scores and nearby words in its training examples. The model learns correlations, so a surprising weight can reflect the types of reviews in which a word appears instead of the word's meaning by itself.", "",
        "### Task 10 – Error analysis", "",
        markdown_table([{"Rounded true-score band": str(k), "Mean predicted score": fmt(v)} for k, v in d['band_means']], ["Rounded true-score band", "Mean predicted score"]), "",
        "**Five largest overestimates:**", "",
    ])
    for r in d['over']:
        lines.append(f"- True **{fmt(r['true'])}**, predicted **{fmt(r['predicted'])}**: “{short_review(r['text'], 170)}”")
    lines.extend(["", "**Five largest underestimates:**", ""])
    for r in d['under']:
        lines.append(f"- True **{fmt(r['true'])}**, predicted **{fmt(r['predicted'])}**: “{short_review(r['text'], 170)}”")
    lines.extend([
        "", f"In the largest overestimate, the model predicted **{fmt(d['over'][0]['predicted'])}** for a true score of **{fmt(d['over'][0]['true'])}**; in the largest underestimate, it predicted **{fmt(d['under'][0]['predicted'])}** for a true score of **{fmt(d['under'][0]['true'])}**. One pattern to check is whether the model moves unusually low or high scores toward the common middle scores. Review text and numeric score do not always agree because guests may leave short, mixed, or unclear comments.", "",
        "### Task 11 – Five new hotel reviews", "",
        markdown_table([{"Original review": s, "Type": label, "Model 3 clipped score": fmt(score)} for label, s, score in d['new_reviews']], ["Original review", "Type", "Model 3 clipped score"]), "",
        f"The five examples include two positive reviews, two negative reviews, and one mixed review. The lowest predicted score was **{fmt(min(x[2] for x in d['new_reviews']))}** and the highest was **{fmt(max(x[2] for x in d['new_reviews']))}**. "
        + ("One potentially surprising result is that the model gave the mixed review a higher score than at least one positive review; this may happen because word patterns cannot fully explain a guest's opinion." if next(x[2] for x in d['new_reviews'] if x[0] == 'mixed') > min(x[2] for x in d['new_reviews'] if x[0] == 'positive') else "The mixed review can be difficult because it contains both praise and a complaint; checking its prediction against the other reviews helps us see how the model handles this."), "",
        "### Practical conclusion – finding unhappy hotel guests", "",
    ])
    model3_mae = models['Ridge 1']['MAE']
    bad = d['over'][0]
    lines.extend([
        f"I would use model 3 only as an **early warning tool**, not as the final decision about a guest. In my test data, Ridge(alpha=1) had MAE **{fmt(model3_mae)}** before clipping, compared with the training-mean baseline MAE **{fmt(d['baseline_mean']['MAE'])}**. "
        f"An MAE around 0.9 means the average absolute error is about 0.9 rating points, which may be useful for trends but is not enough by itself to catch every unhappy guest. Overestimating a low score is worse for this business goal because the hotel may miss a guest who needs support; my biggest overestimate predicted **{fmt(bad['predicted'])}** instead of **{fmt(bad['true'])}**. "
        "I would review low-score predictions and suspicious complaints manually, and measure recall for unhappy guests before using the model in the hotel's workflow.", "",
    ])
    text = ANSWERS.read_text(encoding="utf-8")
    start = "<!-- PRACTICAL_START -->"
    end = "<!-- PRACTICAL_END -->"
    if start not in text or end not in text:
        raise ValueError("answers.md is missing its practical-section markers")
    left, rest = text.split(start, 1)
    _, right = rest.split(end, 1)
    ANSWERS.write_text(left + start + "\n" + "\n".join(lines).rstrip() + "\n" + end + right, encoding="utf-8")
    print("Updated answers.md with actual practical metrics and examples.")


def read_processing_snapshot():
    """Use raw dataset for exact counts from processing task 1; no fabricated counts."""
    raw = DATA / "hotel_reviews.csv"
    if not raw.exists():
        raise FileNotFoundError("Raw dataset is required to add its accurate counts to answers.md")
    raw_df = pd.read_csv(raw)
    return {
        "raw_rows": len(raw_df),
        "raw_mean": float(raw_df['Reviewer_Score'].mean()),
        "unique_scores": int(raw_df['Reviewer_Score'].nunique()),
        "no_positive": int(raw_df['Positive_Review'].fillna('').astype(str).str.strip().eq('No Positive').sum()),
        "no_negative": int(raw_df['Negative_Review'].fillna('').astype(str).str.strip().eq('No Negative').sum()),
    }


def main():
    if not CLEAN.exists():
        raise FileNotFoundError(f"Missing cleaned file: {CLEAN}\nRun: python data_processing_practice.py")
    df = pd.read_csv(CLEAN)
    if not {"text", "score"}.issubset(df.columns):
        raise ValueError("Clean file must have 'text' and 'score' columns")
    df = df.dropna(subset=["text", "score"])
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['score'], test_size=0.2, random_state=SEED
    )
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    d = read_processing_snapshot()
    d.update({
        "clean_rows": len(df), "train_size": len(X_train), "test_size": len(X_test),
        "train_mean": float(y_train.mean()), "test_mean": float(y_test.mean()),
    })

    heading(2, "LOAD CLEAN DATA AND SPLIT")
    print("Clean rows:", len(df))
    print("Train size:", len(X_train), "| train mean score:", fmt(y_train.mean()))
    print("Test size:", len(X_test), "| test mean score:", fmt(y_test.mean()))
    print("test_size=0.2 | random_state=7 | stratify=None (numeric regression target)")

    heading(3, "MEAN AND MEDIAN BASELINES")
    baselines = {}
    for name, value in [("mean", float(y_train.mean())), ("median", float(y_train.median()))]:
        pred = np.full(len(y_test), value)
        baselines[name] = metrics(y_test, pred)
        print(f"{name.capitalize()} baseline: always predict {fmt(value)}; MAE {fmt(baselines[name]['MAE'])}; RMSE {fmt(baselines[name]['RMSE'])}")
    d['baseline_mean'] = baselines['mean']
    d['baseline_median'] = baselines['median']

    heading(4, "FIVE TF-IDF + REGRESSION MODELS")
    configurations = [
        ("Linear Regression", LinearRegression(), None),
        ("Ridge 0.1", Ridge(alpha=0.1), None),
        ("Ridge 1", Ridge(alpha=1), None),
        ("Ridge 10", Ridge(alpha=10), None),
        ("Ridge 1 + stopwords", Ridge(alpha=1), 'english'),
    ]
    trained = {}
    model_stats = {}
    predictions = {}
    for name, regression, stops in configurations:
        model = make_model(regression, stops)
        model.fit(X_train, y_train)
        pred = np.asarray(model.predict(X_test), dtype=float)
        train_pred = np.asarray(model.predict(X_train), dtype=float)
        data = metrics(y_test, pred)
        data['train_MAE'] = float(mean_absolute_error(y_train, train_pred))
        trained[name] = model
        predictions[name] = pred
        model_stats[name] = data
        print(f"{name}: train MAE={fmt(data['train_MAE'])}, test MAE={fmt(data['MAE'])}, RMSE={fmt(data['RMSE'])}, R²={fmt(data['R2'])}")
    d['models'] = model_stats

    heading(5, "MODEL COMPARISON AND OVERFITTING")
    print("Model | Training MAE | Test MAE | Test RMSE | Test R² | Test−train MAE")
    for name, m in model_stats.items():
        print(f"{name} | {fmt(m['train_MAE'])} | {fmt(m['MAE'])} | {fmt(m['RMSE'])} | {fmt(m['R2'])} | {fmt(m['MAE'] - m['train_MAE'])}")
    biggest_gap = max(model_stats, key=lambda name: model_stats[name]['MAE'] - model_stats[name]['train_MAE'])
    print("Largest test-training MAE gap:", biggest_gap)
    print("IMPORTANT: select alpha using training-fold validation, not the test set.")

    heading(6, "METRICS BY HAND: FIRST FIVE MODEL 3 PREDICTIONS")
    model3 = trained['Ridge 1']
    pred3 = predictions['Ridge 1']
    first5 = []
    for i in range(min(5, len(y_test))):
        y, p = float(y_test.iloc[i]), float(pred3[i])
        e = y - p
        first5.append((y, p, e))
        print(f"Row {i+1}: true={y:.8f}, predicted={p:.8f}, error={e:.8f}, |error|={abs(e):.8f}, error²={e**2:.8f}")
    if len(first5) != 5:
        raise ValueError("Need at least five test reviews")
    hand_mae = sum(abs(e) for _, _, e in first5) / 5
    hand_rmse = np.sqrt(sum(e * e for _, _, e in first5) / 5)
    sklearn_mae = mean_absolute_error(y_test.iloc[:5], pred3[:5])
    sklearn_rmse = root_mean_squared_error(y_test.iloc[:5], pred3[:5])
    print("Manual MAE:", fmt(hand_mae, 8), "| sklearn MAE:", fmt(sklearn_mae, 8))
    print("Manual RMSE:", fmt(hand_rmse, 8), "| sklearn RMSE:", fmt(sklearn_rmse, 8))
    assert np.isclose(hand_mae, sklearn_mae) and np.isclose(hand_rmse, sklearn_rmse)
    d.update({"first5": first5, "hand_mae": hand_mae, "hand_rmse": hand_rmse})

    heading(7, "CLIP PREDICTIONS TO 2.5–10")
    clipped = np.clip(pred3, LOW, HIGH)
    d['raw_min'], d['raw_max'] = float(pred3.min()), float(pred3.max())
    d['clip'] = metrics(y_test, clipped)
    d['within1'] = float(np.mean(np.abs(clipped - y_test.to_numpy()) <= 1) * 100)
    print("Raw min prediction:", fmt(d['raw_min']), "| Raw max prediction:", fmt(d['raw_max']))
    print("Clipped MAE:", fmt(d['clip']['MAE']), "| RMSE:", fmt(d['clip']['RMSE']), "| R²:", fmt(d['clip']['R2']))
    print("Within 1 score point:", fmt(d['within1'], 2), "%")
    print("MAE difference (raw − clipped):", fmt(model_stats['Ridge 1']['MAE'] - d['clip']['MAE'], 6))

    heading(8, "NEGATION: KEEP VS REMOVE STOPWORDS")
    print("Stopword list includes not:", 'not' in ENGLISH_STOP_WORDS)
    print("Stopword list includes no:", 'no' in ENGLISH_STOP_WORDS)
    print("Stopword list includes never:", 'never' in ENGLISH_STOP_WORDS)
    print("Model 3 test MAE:", fmt(model_stats['Ridge 1']['MAE']))
    print("Model 5 test MAE:", fmt(model_stats['Ridge 1 + stopwords']['MAE']))
    negations = [
        "The corridor was not quiet at night and the curtains did not close properly.",
        "The receptionist was not polite, and the bathroom was never warm.",
        "The elevator did not arrive on time and the room was not ready.",
    ]
    d['negation'] = []
    for phrase in negations:
        kept = float(model3.predict([phrase])[0])
        removed = float(trained['Ridge 1 + stopwords'].predict([phrase])[0])
        d['negation'].append((phrase, kept, removed))
        print(f"Review: {phrase}\n  stopwords kept={fmt(kept)}, removed={fmt(removed)}")

    heading(9, "HIGHEST POSITIVE AND NEGATIVE WORD WEIGHTS")
    vocab = model3.named_steps['tfidf'].get_feature_names_out()
    coefs = np.asarray(model3.named_steps['model'].coef_)
    ordered = np.argsort(coefs)
    negative = [(str(vocab[i]), float(coefs[i])) for i in ordered[:10]]
    positive = [(str(vocab[i]), float(coefs[i])) for i in ordered[-10:][::-1]]
    print("Top 10 negative weights:")
    for word, weight in negative:
        print(f"  {word}: {fmt(weight, 6)}")
    print("Top 10 positive weights:")
    for word, weight in positive:
        print(f"  {word}: {fmt(weight, 6)}")
    d['negative_features'] = [w for w, v in negative]
    d['positive_features'] = [w for w, v in positive]

    # Pick an interesting feature; if none of these appear, use the largest positive one.
    common_surprises = ["complaint", "problem", "basic", "unfortunately", "nothing", "only", "small", "bad", "perfect"]
    extremes = positive + negative
    def containing(feature):
        pattern = re.compile(r"(?<!\w)" + re.escape(feature) + r"(?!\w)", flags=re.IGNORECASE)
        return [s for s in X_train if pattern.search(s)]
    # Pick an interesting feature with at least three examples whenever possible.
    preferred = [item for item in extremes if item[0] in common_surprises]
    surprising = next((item for item in preferred + extremes if len(containing(item[0])) >= 3), positive[0])
    feature, value = surprising
    matches = containing(feature)
    d['surprising_feature'], d['surprising_weight'] = feature, value
    d['surprising_examples'] = matches[:3]
    print("Chosen feature:", feature, "| weight:", fmt(value, 6))
    print("Training reviews containing this feature (up to 3):")
    for item in matches[:3]:
        print(" -", short_review(item, 500))
    if len(matches) < 3:
        print("Only", len(matches), "training reviews contain this feature. The script will not invent more.")

    heading(10, "ERROR ANALYSIS")
    results = pd.DataFrame({"text": X_test, "true": y_test, "predicted": clipped})
    results['error'] = results['predicted'] - results['true']
    results['score_band'] = results['true'].round().astype(int)
    means = results.groupby('score_band', sort=True)['predicted'].mean()
    d['band_means'] = [(int(k), float(v)) for k, v in means.items()]
    print("Mean prediction grouped by rounded TRUE score:")
    for band, val in d['band_means']:
        print(f"  true band {band}: mean predicted {fmt(val)}")
    over = results.nlargest(5, 'error')
    under = results.nsmallest(5, 'error')
    d['over'] = over.to_dict('records')
    d['under'] = under.to_dict('records')
    print("Five largest OVERestimates (predicted > actual):")
    for r in d['over']:
        print(f"  true={fmt(r['true'])}, predicted={fmt(r['predicted'])}, error={fmt(r['error'])} | {short_review(r['text'], 500)}")
    print("Five largest UNDERestimates (predicted < actual):")
    for r in d['under']:
        print(f"  true={fmt(r['true'])}, predicted={fmt(r['predicted'])}, error={fmt(r['error'])} | {short_review(r['text'], 500)}")

    heading(11, "FIVE NEW ORIGINAL HOTEL REVIEWS")
    new_reviews = [
        ('positive', "The rooftop garden was peaceful, the room had fresh towels, and check-in was very quick."),
        ('positive', "I enjoyed the quiet reading corner and the helpful luggage service throughout my stay."),
        ('negative', "The shower leaked onto the floor, and I waited a long time for a replacement room."),
        ('negative', "There was dust on the desk, the door lock failed twice, and nobody answered my calls."),
        ('mixed', "The view across the city was beautiful, but the hallway was noisy and the internet was unreliable."),
    ]
    d['new_reviews'] = []
    for label, review in new_reviews:
        score = float(np.clip(model3.predict([review])[0], LOW, HIGH))
        d['new_reviews'].append((label, review, score))
        print(f"  {label.upper()}: score={fmt(score)} | {review}")

    heading("REPORT", "SAVE REAL PRACTICAL RESULTS IN answers.md")
    report(d)
    print("Finished all 11 tasks. Full console output belongs in output.txt.")


if __name__ == '__main__':
    main()
