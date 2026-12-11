import re

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 7


def tokenize(message: str) -> list[str]:
    """Lowercase text, tokenize with NLTK, and keep tokens starting with a word character."""
    tokens = word_tokenize(str(message).lower())
    return [token for token in tokens if re.match(r"\w", token)]


def average_vector(tokens: list[str], word_vectors) -> np.ndarray:
    """Average vectors of known tokens; return an all-zero vector if no token is known."""
    known_vectors = [word_vectors[token] for token in tokens if token in word_vectors]
    if known_vectors:
        return np.mean(known_vectors, axis=0)
    return np.zeros(word_vectors.vector_size, dtype=np.float32)


def manual_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity from dot product and vector lengths."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def evaluate_model(labels, predictions) -> dict[str, float]:
    matrix = confusion_matrix(labels, predictions, labels=["spam", "ham"])
    false_alarms = int(matrix[1, 0])  # Actual ham predicted as spam
    return {
        "Accuracy": accuracy_score(labels, predictions),
        "Spam precision": precision_score(labels, predictions, pos_label="spam", zero_division=0),
        "Spam recall": recall_score(labels, predictions, pos_label="spam", zero_division=0),
        "Spam F1": f1_score(labels, predictions, pos_label="spam", zero_division=0),
        "False alarms": false_alarms,
    }


def main() -> None:
    # ------------------------------------------------------------------
    # 1) Explore and split
    # ------------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)
    total_messages = len(df)
    label_counts = df["label"].value_counts()

    train_text, test_text, train_labels, test_labels = train_test_split(
        df["text"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    train_spam_share = (train_labels == "spam").mean()
    test_spam_share = (test_labels == "spam").mean()

    print("\n=== 1) EXPLORE AND SPLIT ===")
    print("Total cleaned messages:", total_messages)
    print("Label counts:\n", label_counts.to_string())
    print(
        f"Train size: {len(train_text)} | spam count: {(train_labels == 'spam').sum()} "
        f"| spam share: {train_spam_share:.4f} ({train_spam_share * 100:.2f}%)"
    )
    print(
        f"Test size:  {len(test_text)} | spam count: {(test_labels == 'spam').sum()} "
        f"| spam share: {test_spam_share:.4f} ({test_spam_share * 100:.2f}%)"
    )

    # ------------------------------------------------------------------
    # 2) Tokenize
    # ------------------------------------------------------------------
    sample_message = "URGENT! You won a $1,000 cash prize. Call 0800-123-456 now!"
    sample_tokens = tokenize(sample_message)

    train_tokens = [tokenize(msg) for msg in train_text]
    test_tokens = [tokenize(msg) for msg in test_text]

    print("\n=== 2) TOKENIZE ===")
    print("Before preprocessing:", sample_message)
    print("After preprocessing: ", sample_tokens)

    # ------------------------------------------------------------------
    # 3) Train CBOW and skip-gram
    # ------------------------------------------------------------------
    cbow_model = Word2Vec(
        sentences=train_tokens,
        vector_size=50,
        window=3,
        min_count=2,
        sg=0,
        epochs=20,
        workers=1,
        seed=RANDOM_STATE,
    )
    skipgram_model = Word2Vec(
        sentences=train_tokens,
        vector_size=50,
        window=3,
        min_count=2,
        sg=1,
        epochs=20,
        workers=1,
        seed=RANDOM_STATE,
    )

    cbow_wv = cbow_model.wv
    sg_wv = skipgram_model.wv

    chosen_word = "free"
    print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")
    print("CBOW vocabulary size:     ", len(cbow_wv))
    print("Skip-gram vocabulary size:", len(sg_wv))
    if chosen_word in cbow_wv and chosen_word in sg_wv:
        print(f"CBOW first 5 coords for '{chosen_word}':     ", cbow_wv[chosen_word][:5].round(4))
        print(f"Skip-gram first 5 coords for '{chosen_word}':", sg_wv[chosen_word][:5].round(4))
    else:
        print(f"Chosen word '{chosen_word}' not found in one of the vocabularies.")

    # ------------------------------------------------------------------
    # 4) Inspect the embeddings
    # ------------------------------------------------------------------
    probe_word = "free"
    pair_one = ("good", "great")
    pair_two = ("free", "win")

    print("\n=== 4) INSPECT THE EMBEDDINGS ===")
    if probe_word in cbow_wv and probe_word in sg_wv:
        cbow_neighbors = [w for w, _ in cbow_wv.most_similar(probe_word, topn=5)]
        sg_neighbors = [w for w, _ in sg_wv.most_similar(probe_word, topn=5)]
        print(f"Top 5 nearest to '{probe_word}' (CBOW):     ", cbow_neighbors)
        print(f"Top 5 nearest to '{probe_word}' (Skip-gram):", sg_neighbors)

    for w1, w2 in (pair_one, pair_two):
        if w1 in cbow_wv and w2 in cbow_wv and w1 in sg_wv and w2 in sg_wv:
            cbow_sim = float(cbow_wv.similarity(w1, w2))
            sg_sim = float(sg_wv.similarity(w1, w2))
            print(f"Cosine similarity ({w1}, {w2}) -> CBOW: {cbow_sim:.4f} | Skip-gram: {sg_sim:.4f}")

    # Manual calculation check on pair_one using CBOW vectors
    w1, w2 = pair_one
    if w1 in cbow_wv and w2 in cbow_wv:
        va = cbow_wv[w1]
        vb = cbow_wv[w2]
        dot_prod = float(np.dot(va, vb))
        norm_a = float(np.linalg.norm(va))
        norm_b = float(np.linalg.norm(vb))
        manual_sim = manual_cosine_similarity(va, vb)
        wv_sim = float(cbow_wv.similarity(w1, w2))
        print(f"Manual cosine check on CBOW ('{w1}', '{w2}'):")
        print(f"  Dot product: {dot_prod:.6f}, ||a||: {norm_a:.6f}, ||b||: {norm_b:.6f}")
        print(f"  Calculated:  {manual_sim:.6f} | wv.similarity: {wv_sim:.6f} | Diff: {abs(manual_sim - wv_sim):.2e}")

    # ------------------------------------------------------------------
    # 5) Build message vectors
    # ------------------------------------------------------------------
    train_vectors = np.vstack([average_vector(tokens, cbow_wv) for tokens in train_tokens])
    test_vectors = np.vstack([average_vector(tokens, cbow_wv) for tokens in test_tokens])
    zero_vec_test_count = sum(not any(token in cbow_wv for token in tokens) for tokens in test_tokens)

    print("\n=== 5) BUILD MESSAGE VECTORS ===")
    print("Train message vectors shape:", train_vectors.shape)
    print("Test message vectors shape: ", test_vectors.shape)
    print("Test messages requiring a zero vector (no known tokens):", zero_vec_test_count)

    # ------------------------------------------------------------------
    # 6) Train three models
    # ------------------------------------------------------------------
    rf_cbow = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    lr_cbow = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    tfidf = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
    )
    tfidf_train = tfidf.fit_transform(train_text)
    tfidf_test = tfidf.transform(test_text)

    lr_tfidf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    rf_cbow.fit(train_vectors, train_labels)
    lr_cbow.fit(train_vectors, train_labels)
    lr_tfidf.fit(tfidf_train, train_labels)

    rf_cbow_preds = rf_cbow.predict(test_vectors)
    lr_cbow_preds = lr_cbow.predict(test_vectors)
    lr_tfidf_preds = lr_tfidf.predict(tfidf_test)

    print("\n=== 6) TRAIN THREE MODELS ===")
    print("Trained models: 1) Mean CBOW + Random Forest (200 trees), "
          "2) Mean CBOW + Logistic Regression, 3) TF-IDF + Logistic Regression")

    # ------------------------------------------------------------------
    # 7) Evaluate and compare
    # ------------------------------------------------------------------
    results = {
        "1. Mean CBOW + Random Forest": evaluate_model(test_labels, rf_cbow_preds),
        "2. Mean CBOW + Logistic Regression": evaluate_model(test_labels, lr_cbow_preds),
        "3. TF-IDF + Logistic Regression": evaluate_model(test_labels, lr_tfidf_preds),
    }

    cm_lr_cbow = confusion_matrix(test_labels, lr_cbow_preds, labels=["spam", "ham"])
    cm_lr_tfidf = confusion_matrix(test_labels, lr_tfidf_preds, labels=["spam", "ham"])

    print("\n=== 7) EVALUATE AND COMPARE ===")
    print(pd.DataFrame.from_dict(results, orient="index").round(4).to_string())
    print("\nConfusion Matrix - Model 2 (Mean CBOW + Logistic Regression):")
    print(
        pd.DataFrame(
            cm_lr_cbow,
            index=["Actual: spam", "Actual: ham"],
            columns=["Pred: spam", "Pred: ham"],
        ).to_string()
    )
    print("\nConfusion Matrix - Model 3 (TF-IDF + Logistic Regression):")
    print(
        pd.DataFrame(
            cm_lr_tfidf,
            index=["Actual: spam", "Actual: ham"],
            columns=["Pred: spam", "Pred: ham"],
        ).to_string()
    )

    # ------------------------------------------------------------------
    # 8) Analyze mistakes (Model 1: Mean CBOW + Random Forest)
    # ------------------------------------------------------------------
    missed_spam = [
        msg
        for msg, actual, pred in zip(test_text, test_labels, rf_cbow_preds)
        if actual == "spam" and pred == "ham"
    ]
    false_alarms = [
        msg
        for msg, actual, pred in zip(test_text, test_labels, rf_cbow_preds)
        if actual == "ham" and pred == "spam"
    ]

    print("\n=== 8) ANALYZE MISTAKES (MODEL 1) ===")
    print(f"Total missed spam: {len(missed_spam)} (showing up to 5):")
    for idx, msg in enumerate(missed_spam[:5], start=1):
        print(f"  {idx}. {msg}")

    print(f"Total false alarms: {len(false_alarms)} (showing up to 5):")
    for idx, msg in enumerate(false_alarms[:5], start=1):
        print(f"  {idx}. {msg}")

    # ------------------------------------------------------------------
    # 9) Inspect the effect of averaging
    # ------------------------------------------------------------------
    msg_a = "Please send the free code today"
    msg_b = "Today code free the send please"
    vec_a = average_vector(tokenize(msg_a), cbow_wv)
    vec_b = average_vector(tokenize(msg_b), cbow_wv)
    vectors_match = bool(np.allclose(vec_a, vec_b))

    print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")
    print("Message A:", msg_a)
    print("  Tokens A:", tokenize(msg_a))
    print("  Mean vector A (first 8):", vec_a[:8].round(4))
    print("Message B:", msg_b)
    print("  Tokens B:", tokenize(msg_b))
    print("  Mean vector B (first 8):", vec_b[:8].round(4))
    print("np.allclose(vec_a, vec_b):", vectors_match)

    # ------------------------------------------------------------------
    # 10) Predict new messages (Model 1: Mean CBOW + Random Forest)
    # ------------------------------------------------------------------
    new_messages = [
        "Congratulations! You have won a free vacation voucher. Text WIN to 88088 now!",
        "Claim your exclusive cash reward today before the offer expires.",
        "Hey, are we still on for lunch at noon?",
        "Can you pick up milk and bread on your way home?",
        "Your verification code is 492810. Do not share it with anyone.",
    ]
    new_vectors = np.vstack([average_vector(tokenize(msg), cbow_wv) for msg in new_messages])
    new_preds = rf_cbow.predict(new_vectors)

    print("\n=== 10) PREDICT NEW MESSAGES (MODEL 1) ===")
    for msg, pred in zip(new_messages, new_preds):
        print(f"  [{pred.upper()}] {msg}")


if __name__ == "__main__":
    main()