from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
from nltk import word_tokenize
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore")
SEED = 7
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DATA_PATH = REPO_ROOT / "dataset" / "sms_spam_raw.csv"

def clean_data(path):
    data = pd.read_csv(path)
    if not {"label", "text"}.issubset(data.columns):
        raise ValueError("CSV must contain columns named 'label' and 'text'.")
    data = data[["label", "text"]].dropna().copy()
    data["label"] = (data["label"].astype(str).str.strip().str.lower()
                     .str.rstrip("."))
    data["text"] = data["text"].astype(str).str.strip()
    data = data[(data["text"] != "") & data["label"].isin(["ham", "spam"])]
    before = len(data)
    data = data.drop_duplicates(subset=["label", "text"]).reset_index(drop=True)
    removed_duplicates = before - len(data)
    clean_path = HERE / "clean_sms_spam.csv"
    data.to_csv(clean_path, index=False)
    return data, clean_path, removed_duplicates

def tokenize(text):
    # preserve_line=True uses NLTK's word_tokenize without requiring downloaded Punkt files.
    tokens = word_tokenize(str(text), preserve_line=True)
    return [t.lower() for t in tokens if re.search(r"[a-z0-9]", t.lower())]

def mean_vectors(token_lists, model, vector_size):
    matrix = np.zeros((len(token_lists), vector_size), dtype=np.float32)
    zero_rows = 0
    for i, tokens in enumerate(token_lists):
        known = [model.wv[t] for t in tokens if t in model.wv]
        if known:
            matrix[i] = np.mean(known, axis=0)
        else:
            zero_rows += 1
    return matrix, zero_rows

def metrics_row(name, y_true, y_pred):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Spam precision": precision_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "Spam recall": recall_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "Spam F1": f1_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "False alarms (ham to spam)": int(((np.asarray(y_true) == "ham") & (np.asarray(y_pred) == "spam")).sum()),
    }

def show_confusion(title, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    print(title)
    print("Rows = actual [ham, spam]; columns = predicted [ham, spam]")
    print(pd.DataFrame(cm, index=["Actual ham", "Actual spam"],
                       columns=["Predicted ham", "Predicted spam"]).to_string())
    print()

def main():
    print("=" * 38)
    print("ASSIGNMENT 5: WORD EMBEDDINGS PRACTICE")
    print("=" * 38)

    raw_path = DATA_PATH
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset not found: {raw_path}")
    data, clean_path, duplicates_removed = clean_data(raw_path)
    print("\nTASK 1: DATA EXPLORATION AND TRAIN/TEST SPLIT")
    print(f"Source file: {raw_path.name}")
    print(f"Cleaned messages: {len(data)}")
    print(f"Duplicate rows removed: {duplicates_removed}")
    print("Label counts:")
    print(data["label"].value_counts().reindex(["ham", "spam"]).to_string())
    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.2,
        random_state=SEED, stratify=data["label"]
    )
    print(f"Training messages: {len(X_train)}")
    print(f"Testing messages: {len(X_test)}")
    print(f"Spam share in training: {(y_train == 'spam').mean():.4f}")
    print(f"Spam share in testing:  {(y_test == 'spam').mean():.4f}")
    print("Stratification keeps the ham/spam proportions approximately equal in both splits.")
    print(f"Cleaned dataset saved to: {clean_path}")

    print("\nTASK 2: TOKENIZATION AND PREPROCESSING")
    sample = X_train.iloc[0]
    print("Original message:", sample)
    sample_tokens = tokenize(sample)
    print("Processed tokens:", sample_tokens)
    print("Rules: NLTK word_tokenize separates words and punctuation; tokens are lowercased; "
          "tokens without letters or digits are removed.")

    print("\nTASK 3: TRAIN CBOW AND SKIP-GRAM WORD2VEC")
    train_tokens = [tokenize(message) for message in X_train]
    common_params = dict(vector_size=50, window=3, min_count=2, workers=1, seed=SEED, epochs=20)
    cbow = Word2Vec(sentences=train_tokens, sg=0, **common_params)
    skipgram = Word2Vec(sentences=train_tokens, sg=1, **common_params)
    print(f"CBOW vocabulary size: {len(cbow.wv)}")
    print(f"Skip-gram vocabulary size: {len(skipgram.wv)}")
    preferred = ["call", "text", "mobile", "phone", "please", "send", "message"]
    chosen = next((w for w in preferred if w in cbow.wv and w in skipgram.wv), None)
    if chosen is None:
        chosen = next(iter(cbow.wv.key_to_index))
    print(f"Chosen word for vector display: {chosen}")
    print("CBOW first five coordinates:", np.round(cbow.wv[chosen][:5], 4).tolist())
    print("Skip-gram first five coordinates:", np.round(skipgram.wv[chosen][:5], 4).tolist())

    print("\nTASK 4: INSPECT WORD EMBEDDINGS")
    print(f"Five CBOW nearest neighbours for '{chosen}':")
    print(cbow.wv.most_similar(chosen, topn=5))
    print(f"Five Skip-gram nearest neighbours for '{chosen}':")
    print(skipgram.wv.most_similar(chosen, topn=5))
    candidate_pairs = [("call", "text"), ("mobile", "phone"),
                       ("please", "send"), ("message", "reply"),
                       ("service", "account"), ("time", "week")]
    pairs = []
    for pair in candidate_pairs:
        if all(w in cbow.wv and w in skipgram.wv for w in pair):
            pairs.append(pair)
        if len(pairs) == 2:
            break
    if len(pairs) < 2:
        vocab = [w for w in cbow.wv.index_to_key if w in skipgram.wv]
        for i in range(len(vocab) - 1):
            pair = (vocab[i], vocab[i+1])
            if pair not in pairs:
                pairs.append(pair)
            if len(pairs) == 2:
                break
    print("Cosine similarities:")
    for a, b in pairs:
        c1 = float(cbow.wv.similarity(a, b))
        c2 = float(skipgram.wv.similarity(a, b))
        print(f"  {a!r} vs {b!r}: CBOW={c1:.6f}, Skip-gram={c2:.6f}")
    a, b = pairs[0]
    va, vb = cbow.wv[a], cbow.wv[b]
    dot = float(np.dot(va, vb))
    norm_a, norm_b = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    manual = dot / (norm_a * norm_b)
    library = float(cbow.wv.similarity(a, b))
    print(f"Manual CBOW cosine for {a!r} and {b!r}:")
    print(f"  dot product={dot:.6f}; length A={norm_a:.6f}; length B={norm_b:.6f}")
    print(f"  cosine={dot:.6f}/({norm_a:.6f}*{norm_b:.6f})={manual:.6f}")
    print(f"  Gensim similarity={library:.6f}; difference={abs(manual-library):.10f}")
    print("A high cosine means the vectors point in similar directions; it suggests similar "
          "context in this training corpus, not necessarily identical meaning.")

    print("\nTASK 5: BUILD MESSAGE VECTORS")
    train_vectors, train_zero = mean_vectors(train_tokens, cbow, 50)
    test_tokens = [tokenize(message) for message in X_test]
    test_vectors, test_zero = mean_vectors(test_tokens, cbow, 50)
    print("Training message-vector matrix shape:", train_vectors.shape)
    print("Testing message-vector matrix shape:", test_vectors.shape)
    print(f"Test messages represented by zero vectors (no known words): {test_zero}")
    print("Each message vector is the mean of its known CBOW word vectors.")

    print("\nTASK 6: TRAIN THREE CLASSIFIERS")
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                random_state=SEED)
    lr_embed = LogisticRegression(max_iter=1000, class_weight="balanced",
                                  random_state=SEED)
    rf.fit(train_vectors, y_train)
    lr_embed.fit(train_vectors, y_train)
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    train_tfidf = tfidf.fit_transform(X_train)
    test_tfidf = tfidf.transform(X_test)
    lr_tfidf = LogisticRegression(max_iter=1000, class_weight="balanced",
                                  random_state=SEED)
    lr_tfidf.fit(train_tfidf, y_train)
    print("Trained: CBOW mean + Random Forest; CBOW mean + Logistic Regression; "
          "TF-IDF unigram/bigram + Logistic Regression.")

    print("\nTASK 7: EVALUATION")
    pred_rf = rf.predict(test_vectors)
    pred_lr_embed = lr_embed.predict(test_vectors)
    pred_lr_tfidf = lr_tfidf.predict(test_tfidf)
    rows = [
        metrics_row("Mean CBOW + Random Forest", y_test, pred_rf),
        metrics_row("Mean CBOW + Logistic Regression", y_test, pred_lr_embed),
        metrics_row("TF-IDF + Logistic Regression", y_test, pred_lr_tfidf),
    ]
    report = pd.DataFrame(rows)
    print(report.to_string(index=False, formatters={
        "Accuracy": "{:.4f}".format, "Spam precision": "{:.4f}".format,
        "Spam recall": "{:.4f}".format, "Spam F1": "{:.4f}".format
    }))
    print()
    show_confusion("Confusion matrix: Mean CBOW + Logistic Regression", y_test, pred_lr_embed)
    show_confusion("Confusion matrix: TF-IDF + Logistic Regression", y_test, pred_lr_tfidf)
    print("Keeping Logistic Regression fixed makes the TF-IDF vs CBOW comparison fairer "
          "because the classifier is the same; differences mainly reflect representation.")

    print("\nTASK 8: ERROR ANALYSIS FOR MODEL 1")
    error_frame = pd.DataFrame({"message": X_test.values, "actual": y_test.values,
                                "predicted": pred_rf})
    missed = error_frame[(error_frame.actual == "spam") & (error_frame.predicted == "ham")]
    false_alarms = error_frame[(error_frame.actual == "ham") & (error_frame.predicted == "spam")]
    print(f"Missed spam messages (up to 5): {len(missed)} total")
    if len(missed):
        for _, row in missed.head(5).iterrows():
            print(f"  [actual={row.actual}, predicted={row.predicted}] {row.message}")
    else:
        print("  None in this test split.")
    print(f"False alarms (up to 5): {len(false_alarms)} total")
    if len(false_alarms):
        for _, row in false_alarms.head(5).iterrows():
            print(f"  [actual={row.actual}, predicted={row.predicted}] {row.message}")
    else:
        print("  None in this test split.")
    print("Inspect whether mistakes rely on unusual wording, short messages, links, numbers, "
          "or words that appear in both classes.")

    print("\nTASK 9: EFFECT OF WORD ORDER ON AVERAGING")
    known_words = [w for w in ["customer", "account", "service", "call", "today", "please"]
                   if w in cbow.wv]
    if len(known_words) < 3:
        known_words = [w for w in cbow.wv.index_to_key if w.isalpha()][:3]
    words = known_words[:3]
    message_one = " ".join(words)
    message_two = " ".join(reversed(words))
    v1, _ = mean_vectors([tokenize(message_one)], cbow, 50)
    v2, _ = mean_vectors([tokenize(message_two)], cbow, 50)
    print("Message 1:", message_one)
    print("Message 2:", message_two)
    print("Message 1 mean vector (first 5):", np.round(v1[0][:5], 6).tolist())
    print("Message 2 mean vector (first 5):", np.round(v2[0][:5], 6).tolist())
    print("np.allclose():", bool(np.allclose(v1, v2)))
    print("The same words produce the same average vector even when their order changes; "
          "averaging loses word order and sentence structure.")

    print("\nTASK 10: PREDICT FIVE NEW MESSAGES")
    new_messages = [
        "Your parcel is waiting. Pay the delivery fee using this link today.",
        "Congratulations, you have been selected for a cash reward. Reply now.",
        "Can we meet at the library after the lecture?",
        "I will call you when I reach the bus station.",
        "Your account needs verification. Send your details to avoid suspension."
    ]
    new_tokens = [tokenize(m) for m in new_messages]
    new_vectors, _ = mean_vectors(new_tokens, cbow, 50)
    new_predictions = rf.predict(new_vectors)
    for i, (message, prediction) in enumerate(zip(new_messages, new_predictions), start=1):
        print(f"{i}. Prediction={prediction.upper()} | {message}")
    print("Review predictions carefully: a model prediction is not proof that a message is "
          "genuine or fraudulent.")

    print("\nEND OF ASSIGNMENT 5 PRACTICAL")
    print("=" * 38)

if __name__ == "__main__":
    main()
