"""
Assignment 5 - Word Embeddings
Run from the repository root after creating dataset/clean_sms_spam.csv:
    python word_embeddings_practice.py > output.txt

The Word2Vec models and TF-IDF vectorizer are fitted on training text only.
"""
from pathlib import Path
import re
import sys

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

DATA_PATH = Path("dataset/clean_sms_spam_practice.csv")
RANDOM_STATE = 7


def tokenize(message):
    """Lowercase, NLTK-tokenize, and keep tokens that begin with a word character."""
    # preserve_line=True still uses NLTK's Treebank word tokenizer but does not
    # require the optional Punkt sentence-tokenizer data to be installed.
    tokens = word_tokenize(str(message).lower(), preserve_line=True)
    return [token for token in tokens if re.match(r"\w", token, flags=re.UNICODE)]


def average_vector(tokens, keyed_vectors):
    """Average known token vectors; use zeros when a message has no known tokens."""
    known_vectors = [keyed_vectors[token] for token in tokens if token in keyed_vectors]
    if known_vectors:
        return np.mean(known_vectors, axis=0).astype(np.float32)
    return np.zeros(keyed_vectors.vector_size, dtype=np.float32)


def calculate_scores(y_true, y_pred):
    """Return classification metrics with spam as the positive class."""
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


def confusion_values(y_true, y_pred):
    """Return matrix [[TN, FP], [FN, TP]] with ham first, spam second."""
    matrix = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    tn, fp, fn, tp = matrix.ravel()
    return matrix, tn, fp, fn, tp


def safe_message_for_output(message):
    """Avoid printing explicit adult wording from a raw SMS example."""
    adult_terms = re.compile(r"\b(horny|fantasy|sticky|nudes?|sex|sexy|porn)\b", re.IGNORECASE)
    if adult_terms.search(str(message)):
        return "[Message redacted: explicit adult wording in the original SMS]"
    return str(message)


def print_confusion(name, matrix):
    print(f"\n{name}")
    print(
        pd.DataFrame(
            matrix,
            index=["Actual ham", "Actual spam"],
            columns=["Predicted ham", "Predicted spam"],
        ).to_string()
    )


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Run the course SMS cleaning script first "
            "so dataset/clean_sms_spam.csv exists."
        )

    df = pd.read_csv(DATA_PATH)
    required_columns = {"text", "label"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            "The cleaned CSV must contain columns named 'text' and 'label'."
        )

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])].copy()

    print("\n=== TASK 1: EXPLORE CLEANED DATA AND STRATIFIED SPLIT ===")
    print("Cleaned messages:", len(df))
    print("Label counts:", df["label"].value_counts().to_dict())
    print("Overall spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

    train_text, test_text, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    print(
        "Training messages:",
        len(train_text),
        "| spam:",
        int((y_train == "spam").sum()),
        "| spam share:",
        round((y_train == "spam").mean() * 100, 2),
        "%",
    )
    print(
        "Test messages:",
        len(test_text),
        "| spam:",
        int((y_test == "spam").sum()),
        "| spam share:",
        round((y_test == "spam").mean() * 100, 2),
        "%",
    )
    print("Split settings: test_size=0.2, random_state=7, stratify=label")

    print("\n=== TASK 2: NLTK TOKENIZATION AND PREPROCESSING ===")
    example_message = "Claim your FREE prize now!"
    print("Before:", example_message)
    print("After: ", tokenize(example_message))
    print("Rule: lowercase text, separate punctuation with NLTK,")
    print("      then retain tokens that begin with a letter, digit or underscore.")
    train_tokens = [tokenize(message) for message in train_text]
    test_tokens = [tokenize(message) for message in test_text]
    print("Tokenizer: nltk.word_tokenize(..., preserve_line=True)")

    print("\n=== TASK 3: TRAIN CBOW AND SKIP-GRAM WORD2VEC ===")
    common_parameters = {
        "sentences": train_tokens,
        "vector_size": 50,
        "window": 3,
        "min_count": 2,
        "epochs": 20,
        "workers": 1,
        "seed": RANDOM_STATE,
    }
    cbow_model = Word2Vec(**common_parameters, sg=0)
    skipgram_model = Word2Vec(**common_parameters, sg=1)
    cbow_vectors = cbow_model.wv
    skipgram_vectors = skipgram_model.wv
    print("Parameters: vector_size=50, window=3, min_count=2, epochs=20, workers=1, seed=7")
    print("CBOW setting: sg=0 | vocabulary size:", len(cbow_vectors))
    print("Skip-gram setting: sg=1 | vocabulary size:", len(skipgram_vectors))
    chosen_word = next(
        (word for word in ["free", "good", "claim", "call"] if word in cbow_vectors and word in skipgram_vectors),
        None,
    )
    if chosen_word is None:
        chosen_word = next(iter(cbow_vectors.key_to_index))
    print("Chosen word:", chosen_word)
    print("CBOW first five coordinates:", cbow_vectors[chosen_word][:5].round(4).tolist())
    print("Skip-gram first five coordinates:", skipgram_vectors[chosen_word][:5].round(4).tolist())

    print("\n=== TASK 4: INSPECT EMBEDDINGS AND COSINE SIMILARITY ===")
    print("Nearest neighbors for", chosen_word)
    print("CBOW:", cbow_vectors.most_similar(chosen_word, topn=5))
    print("Skip-gram:", skipgram_vectors.most_similar(chosen_word, topn=5))
    candidate_pairs = [("good", "great"), ("free", "win"), ("call", "phone"), ("home", "house")]
    known_pairs = [
        (first, second)
        for first, second in candidate_pairs
        if first in cbow_vectors
        and second in cbow_vectors
        and first in skipgram_vectors
        and second in skipgram_vectors
    ][:2]
    if len(known_pairs) < 2:
        vocab_words = list(cbow_vectors.key_to_index)
        for i in range(len(vocab_words) - 1):
            pair = (vocab_words[i], vocab_words[i + 1])
            if pair[0] in skipgram_vectors and pair[1] in skipgram_vectors:
                if pair not in known_pairs:
                    known_pairs.append(pair)
            if len(known_pairs) == 2:
                break
    for first, second in known_pairs:
        print(
            f"Cosine ({first}, {second}) | CBOW:",
            round(float(cbow_vectors.similarity(first, second)), 6),
            "| Skip-gram:",
            round(float(skipgram_vectors.similarity(first, second)), 6),
        )

    if known_pairs:
        first, second = known_pairs[0]
        vector_a = cbow_vectors[first]
        vector_b = cbow_vectors[second]
        dot = float(np.dot(vector_a, vector_b))
        length_a = float(np.linalg.norm(vector_a))
        length_b = float(np.linalg.norm(vector_b))
        manual_cosine = dot / (length_a * length_b)
        library_cosine = float(cbow_vectors.similarity(first, second))
        print("Manual cosine calculation using CBOW for", first, "and", second)
        print("Dot product:", round(dot, 8))
        print("Vector length A:", round(length_a, 8))
        print("Vector length B:", round(length_b, 8))
        print("Cosine = dot / (length A * length B):", round(manual_cosine, 8))
        print("Gensim cosine similarity:", round(library_cosine, 8))
        print("Manual calculation matches:", bool(np.isclose(manual_cosine, library_cosine)))

    print("\n=== TASK 5: BUILD MESSAGE VECTORS BY AVERAGING CBOW WORD VECTORS ===")
    train_vectors = np.vstack([average_vector(tokens, cbow_vectors) for tokens in train_tokens])
    test_vectors = np.vstack([average_vector(tokens, cbow_vectors) for tokens in test_tokens])
    zero_vector_messages = sum(
        not any(token in cbow_vectors for token in tokens) for tokens in test_tokens
    )
    print("Training message-vector matrix shape:", train_vectors.shape)
    print("Test message-vector matrix shape:", test_vectors.shape)
    print("Test messages represented by a zero vector:", zero_vector_messages)
    print("First training message vector, first five coordinates:", train_vectors[0, :5].round(4).tolist())

    print("\n=== TASK 6: TRAIN THREE CLASSIFIERS ===")
    model1 = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model2 = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model1.fit(train_vectors, y_train)
    model2.fit(train_vectors, y_train)

    tfidf_vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )
    tfidf_train = tfidf_vectorizer.fit_transform(train_text)
    tfidf_test = tfidf_vectorizer.transform(test_text)
    model3 = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model3.fit(tfidf_train, y_train)

    print("Model 1: mean CBOW vectors + RandomForest (200 trees, balanced)")
    print("Model 2: mean CBOW vectors + LogisticRegression (balanced)")
    print("Model 3: TF-IDF + LogisticRegression (balanced, English stop words, 1-2 grams)")
    print("TF-IDF vocabulary size:", len(tfidf_vectorizer.vocabulary_))

    print("\n=== TASK 7: EVALUATE AND COMPARE THE THREE MODELS ===")
    predictions1 = model1.predict(test_vectors)
    predictions2 = model2.predict(test_vectors)
    predictions3 = model3.predict(tfidf_test)

    all_predictions = {
        "1. Mean CBOW + Random Forest": predictions1,
        "2. Mean CBOW + Logistic Regression": predictions2,
        "3. TF-IDF + Logistic Regression": predictions3,
    }
    comparison_rows = []
    matrices = {}
    for name, predictions in all_predictions.items():
        metrics = calculate_scores(y_test, predictions)
        matrix, tn, fp, fn, tp = confusion_values(y_test, predictions)
        matrices[name] = matrix
        comparison_rows.append(
            {
                "Model": name,
                **metrics,
                "False alarms": int(fp),
            }
        )
        print(f"\n{name}")
        print("Accuracy:", round(metrics["Accuracy"], 4))
        print("Spam precision:", round(metrics["Spam precision"], 4))
        print("Spam recall:", round(metrics["Spam recall"], 4))
        print("Spam F1:", round(metrics["Spam F1"], 4))
        print("False alarms (ham predicted as spam):", int(fp))
        print("Confusion counts: TN=", int(tn), "FP=", int(fp), "FN=", int(fn), "TP=", int(tp))

    comparison_table = pd.DataFrame(comparison_rows)
    print("\nComparison table:")
    print(comparison_table.round(4).to_string(index=False))
    print_confusion("Model 2 confusion matrix", matrices["2. Mean CBOW + Logistic Regression"])
    print_confusion("Model 3 confusion matrix", matrices["3. TF-IDF + Logistic Regression"])

    print("\n=== TASK 8: ERROR ANALYSIS FOR MODEL 1 ===")
    results = pd.DataFrame(
        {"text": test_text.to_numpy(), "actual": y_test.to_numpy(), "predicted": predictions1}
    )
    missed_spam = results[(results["actual"] == "spam") & (results["predicted"] == "ham")]
    false_alarms = results[(results["actual"] == "ham") & (results["predicted"] == "spam")]
    print("Missed spam count:", len(missed_spam))
    print("False alarm count:", len(false_alarms))
    print("Up to five missed spam messages:")
    if missed_spam.empty:
        print("  None")
    for message in missed_spam["text"].head(5):
        print("  -", safe_message_for_output(message))
    print("Up to five false alarms:")
    if false_alarms.empty:
        print("  None")
    for message in false_alarms["text"].head(5):
        print("  -", safe_message_for_output(message))

    print("\n=== TASK 9: CHECK WHAT AVERAGING LOSES ABOUT WORD ORDER ===")
    message_a = "free prize claim now"
    message_b = "now claim prize free"
    tokens_a = tokenize(message_a)
    tokens_b = tokenize(message_b)
    mean_a = average_vector(tokens_a, cbow_vectors)
    mean_b = average_vector(tokens_b, cbow_vectors)
    print("Message A:", message_a)
    print("Message B:", message_b)
    print("Mean vector A:", np.round(mean_a, 4).tolist())
    print("Mean vector B:", np.round(mean_b, 4).tolist())
    print("np.allclose(mean_vector_A, mean_vector_B):", bool(np.allclose(mean_a, mean_b)))
    print("Both messages contain the same known tokens, so averaging ignores their order.")

    print("\n=== TASK 10: PREDICT FIVE NEW MESSAGES WITH MODEL 1 ===")
    new_messages = [
        "URGENT! You have won a free cash prize. Claim it now.",
        "Congratulations, claim your free reward today.",
        "Call now to receive a special bonus.",
        "Hi, are we still meeting at the library after class?",
        "Please bring your notebook tomorrow. See you soon.",
    ]
    new_tokens = [tokenize(message) for message in new_messages]
    new_vectors = np.vstack([average_vector(tokens, cbow_vectors) for tokens in new_tokens])
    new_predictions = model1.predict(new_vectors)
    for message, prediction in zip(new_messages, new_predictions):
        print("Prediction:", prediction, "| Message:", message)

    print("\n=== END OF WORD EMBEDDINGS PRACTICE ===")


if __name__ == "__main__":
    main()
