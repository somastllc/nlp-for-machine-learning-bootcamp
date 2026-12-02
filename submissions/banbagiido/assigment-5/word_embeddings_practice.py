"""
Assignment 5 – Word Embeddings
Run from the repository root:
    python word_embeddings_practice.py > output.txt

Prerequisites:
    pip install numpy pandas gensim nltk scikit-learn
    python code/download-nltk-data.py
    python code/sms-data-processing.py

The script intentionally uses only the supplied cleaned dataset and creates
one stratified split, reused by every model.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import nltk
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
)
from sklearn.model_selection import train_test_split

DATA_PATH = Path("dataset/clean_sms_spam.csv")
SEED = 7
LABEL_ORDER = ["spam", "ham"]


def heading(number, title):
    print(f"\n=== {number}) {title.upper()} ===")


def tokenize(message):
    """Lowercase, tokenize with NLTK, and keep word-like tokens only."""
    return [
        token for token in word_tokenize(str(message).lower())
        if re.search(r"\w", token, flags=re.UNICODE)
    ]


def average_vector(tokens, keyed_vectors, vector_size):
    vectors = [keyed_vectors[token] for token in tokens if token in keyed_vectors]
    if vectors:
        return np.mean(vectors, axis=0).astype(np.float32)
    return np.zeros(vector_size, dtype=np.float32)


def spam_scores(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Spam precision": precision_score(
            y_true, y_pred, pos_label="spam", zero_division=0
        ),
        "Spam recall": recall_score(
            y_true, y_pred, pos_label="spam", zero_division=0
        ),
        "Spam F1": f1_score(y_true, y_pred, pos_label="spam", zero_division=0),
    }


def show_confusion(title, y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    print(f"\n{title}")
    print(pd.DataFrame(
        matrix,
        index=["Actual: spam", "Actual: ham"],
        columns=["Predicted: spam", "Predicted: ham"],
    ).to_string())
    print("Missed spam (false negatives):", int(matrix[0, 1]))
    print("False alarms (ham flagged as spam):", int(matrix[1, 0]))


def main():
    if not DATA_PATH.exists():
        print(f"ERROR: Cannot find {DATA_PATH.resolve()}")
        print("Run code/sms-data-processing.py from the repository root first.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain columns {sorted(required)}; "
            f"found {list(df.columns)}"
        )
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(LABEL_ORDER)].reset_index(drop=True)
    if df.empty:
        raise ValueError("No rows with labels 'spam' or 'ham' were found.")

    # 1. Explore and split: this single split is reused for every experiment.
    heading(1, "Explore and split")
    print("Cleaned messages:", len(df))
    print("Label counts:")
    print(df["label"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_string())

    train_text, test_text, train_labels, test_labels = train_test_split(
        df["text"], df["label"], test_size=0.2,
        random_state=SEED, stratify=df["label"]
    )
    for name, labels in (("Training", train_labels), ("Test", test_labels)):
        spam_share = (labels == "spam").mean()
        print(
            f"{name} split: {len(labels)} messages | "
            f"spam={int((labels == 'spam').sum())} | "
            f"ham={int((labels == 'ham').sum())} | "
            f"spam share={spam_share:.3f}"
        )

    # 2. Tokenize.
    heading(2, "Tokenize")
    train_tokens = [tokenize(message) for message in train_text]
    test_tokens = [tokenize(message) for message in test_text]
    example = str(train_text.iloc[0])
    print("Before:", example)
    print("After: ", tokenize(example))
    print("Rules: lowercase makes case variants identical; NLTK separates "
          "punctuation; the regular expression keeps tokens containing "
          "letters, digits, or underscores and removes punctuation-only tokens.")

    # 3. Train CBOW and skip-gram on exactly the same training tokens.
    heading(3, "Train CBOW and skip-gram")
    common_parameters = dict(
        sentences=train_tokens, vector_size=50, window=3, min_count=2,
        epochs=20, workers=1, seed=SEED
    )
    cbow = Word2Vec(**common_parameters, sg=0)
    skipgram = Word2Vec(**common_parameters, sg=1)
    models = {"CBOW": cbow, "Skip-gram": skipgram}
    for name, model in models.items():
        print(f"{name} vocabulary size:", len(model.wv))
        chosen = next(iter(model.wv.index_to_key))
        print(f"{name} sample word:", chosen)
        print(f"{name} first five coordinates:",
              np.round(model.wv[chosen][:5], 4).tolist())

    # 4. Inspect embeddings and verify one cosine calculation manually.
    heading(4, "Inspect the embeddings")
    shared_words = set(cbow.wv.index_to_key) & set(skipgram.wv.index_to_key)
    if not shared_words:
        raise ValueError("CBOW and skip-gram have no shared vocabulary.")
    preferred = ["free", "call", "good", "win", "claim", "text", "now"]
    inspect_word = next((w for w in preferred if w in shared_words),
                        sorted(shared_words)[0])
    for name, model in models.items():
        print(f"{name} nearest neighbors to {inspect_word}:")
        neighbors = model.wv.most_similar(inspect_word, topn=5)
        print([(w, round(float(s), 4)) for w, s in neighbors])

    candidate_pairs = [
        ("good", "great"), ("free", "win"), ("call", "text"),
        ("claim", "prize"), ("home", "today")
    ]
    pairs = [(a, b) for a, b in candidate_pairs if a in shared_words and b in shared_words]
    if len(pairs) < 2:
        fallback = sorted(shared_words)
        for i in range(len(fallback) - 1):
            pair = (fallback[i], fallback[i + 1])
            if pair not in pairs:
                pairs.append(pair)
            if len(pairs) == 2:
                break
    for first, second in pairs[:2]:
        print(f"\nWord pair: {first} / {second}")
        for name, model in models.items():
            print(f"{name} cosine:", round(float(model.wv.similarity(first, second)), 6))

    if pairs:
        first, second = pairs[0]
        v1, v2 = cbow.wv[first], cbow.wv[second]
        manual = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        model_value = float(cbow.wv.similarity(first, second))
        print("\nManual CBOW cosine check for", first, "and", second)
        print("Dot product:", round(float(np.dot(v1, v2)), 8))
        print("Vector length 1:", round(float(np.linalg.norm(v1)), 8))
        print("Vector length 2:", round(float(np.linalg.norm(v2)), 8))
        print("Manual cosine:", round(manual, 8))
        print("Gensim cosine:", round(model_value, 8))
        print("Absolute difference:", f"{abs(manual - model_value):.12f}")

    # 5. Average CBOW word vectors into one fixed-size vector per SMS.
    heading(5, "Build message vectors")
    train_vectors = np.vstack([
        average_vector(tokens, cbow.wv, cbow.vector_size) for tokens in train_tokens
    ])
    test_vectors = np.vstack([
        average_vector(tokens, cbow.wv, cbow.vector_size) for tokens in test_tokens
    ])
    zero_test_count = sum(
        not any(token in cbow.wv for token in tokens) for tokens in test_tokens
    )
    print("Training message matrix shape:", train_vectors.shape)
    print("Test message matrix shape:", test_vectors.shape)
    print("Test messages represented by all-zero vectors:", zero_test_count)

    # 6. Train all three requested classifiers.
    heading(6, "Train three classifiers")
    model1 = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=SEED
    )
    model2 = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=SEED
    )
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_train = tfidf.fit_transform(train_text)
    tfidf_test = tfidf.transform(test_text)
    model3 = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=SEED
    )
    model1.fit(train_vectors, train_labels)
    model2.fit(train_vectors, train_labels)
    model3.fit(tfidf_train, train_labels)
    print("Model 1: mean CBOW + Random Forest (200 trees) — trained")
    print("Model 2: mean CBOW + Logistic Regression — trained")
    print("Model 3: TF-IDF (unigrams+bigrams) + Logistic Regression — trained")
    print("TF-IDF training matrix shape:", tfidf_train.shape)
    print("TF-IDF test matrix shape:", tfidf_test.shape)

    # 7. Evaluate with spam as the positive class.
    heading(7, "Evaluate and compare")
    predictions = {
        "Mean CBOW + Random Forest": model1.predict(test_vectors),
        "Mean CBOW + Logistic Regression": model2.predict(test_vectors),
        "TF-IDF + Logistic Regression": model3.predict(tfidf_test),
    }
    rows = []
    for name, pred in predictions.items():
        row = {"Model": name, **spam_scores(test_labels, pred)}
        matrix = confusion_matrix(test_labels, pred, labels=LABEL_ORDER)
        row["False alarms"] = int(matrix[1, 0])
        rows.append(row)
    comparison = pd.DataFrame(rows).set_index("Model")
    print(comparison.round(4).to_string())
    show_confusion("Model 2 — Mean CBOW + Logistic Regression", test_labels,
                   predictions["Mean CBOW + Logistic Regression"])
    show_confusion("Model 3 — TF-IDF + Logistic Regression", test_labels,
                   predictions["TF-IDF + Logistic Regression"])

    # 8. Inspect up to five false negatives and false positives for model 1.
    heading(8, "Analyze mistakes for model 1")
    pred1 = predictions["Mean CBOW + Random Forest"]
    errors = pd.DataFrame({
        "message": test_text.to_numpy(),
        "actual": test_labels.to_numpy(),
        "predicted": pred1,
    })
    missed_spam = errors[(errors.actual == "spam") & (errors.predicted == "ham")]
    false_alarms = errors[(errors.actual == "ham") & (errors.predicted == "spam")]
    print("Missed spam messages (actual spam, predicted ham):")
    if missed_spam.empty:
        print("None.")
    else:
        for i, message in enumerate(missed_spam.message.head(5), 1):
            print(f"{i}. {message}")
    print("False alarms (actual ham, predicted spam):")
    if false_alarms.empty:
        print("None.")
    else:
        for i, message in enumerate(false_alarms.message.head(5), 1):
            print(f"{i}. {message}")

    # 9. Demonstrate that mean pooling ignores token order.
    heading(9, "Inspect the effect of averaging")
    known = [w for w in ["good", "free", "today", "call", "now"] if w in cbow.wv]
    if len(known) < 2:
        known = list(cbow.wv.index_to_key[:2])
    message_a = " ".join(known)
    message_b = " ".join(reversed(known))
    vector_a = average_vector(tokenize(message_a), cbow.wv, cbow.vector_size)
    vector_b = average_vector(tokenize(message_b), cbow.wv, cbow.vector_size)
    print("Message A:", message_a)
    print("Message B:", message_b)
    print("Mean vector A, first five:", np.round(vector_a[:5], 6).tolist())
    print("Mean vector B, first five:", np.round(vector_b[:5], 6).tolist())
    print("Vectors equal with np.allclose():", bool(np.allclose(vector_a, vector_b)))

    # 10. Predict five new, manually written messages.
    heading(10, "Predict new messages")
    new_messages = [
        "Congratulations! You have won a free cash prize. Call now!",
        "URGENT: claim your reward today by clicking the link",
        "You have been selected for a free gift voucher",
        "Are you coming to class this afternoon?",
        "I will call you when I arrive at home",
    ]
    new_vectors = np.vstack([
        average_vector(tokenize(message), cbow.wv, cbow.vector_size)
        for message in new_messages
    ])
    new_predictions = model1.predict(new_vectors)
    for message, label in zip(new_messages, new_predictions):
        print(f"{label.upper():4} | {message}")

    print("\n=== END OF ASSIGNMENT 5 OUTPUT ===")


if __name__ == "__main__":
    main()
