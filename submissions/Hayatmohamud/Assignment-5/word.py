from pathlib import Path
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def ensure_nltk_punkt():
    for resource in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
            return
        except LookupError:
            pass
    try:
        nltk.download("punkt_tab", quiet=True)
    except Exception:
        nltk.download("punkt", quiet=True)


def preprocess_text(text: str) -> list[str]:
    """Lowercase, tokenize with NLTK word_tokenize(), and keep alphanumeric tokens."""
    tokens = word_tokenize(str(text).lower())
    return [tok for tok in tokens if tok.isalnum()]


def message_to_mean_vector(tokens: list[str], wv, vector_size: int) -> tuple[np.ndarray, bool]:
    """Average known Word2Vec vectors for a token list; return zero vector if none known."""
    known_vecs = [wv[tok] for tok in tokens if tok in wv]
    if not known_vecs:
        return np.zeros(vector_size, dtype=np.float32), False
    return np.mean(known_vecs, axis=0).astype(np.float32), True


def pick_known_word(wv, candidates: list[str]) -> str:
    for w in candidates:
        if w in wv:
            return w
    return wv.index_to_key[0]


def main():
    ensure_nltk_punkt()

    data_path = Path("dataset/clean_sms_spam.csv")
    if not data_path.exists():
        raise FileNotFoundError(
            f"Could not find {data_path}. Run the SMS cleaning script first to generate dataset/clean_sms_spam.csv."
        )

    df = pd.read_csv(data_path)
    # Normalize expected columns flexibly if needed
    if "label" not in df.columns or "text" not in df.columns:
        raise ValueError(f"Expected 'label' and 'text' columns in {data_path}, found: {list(df.columns)}")

    df = df.dropna(subset=["label", "text"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)

    # 1. Explore and split
    print("=== 1. EXPLORE AND SPLIT ===")
    total_messages = len(df)
    label_counts = df["label"].value_counts().to_dict()
    print(f"Total cleaned messages: {total_messages}")
    print(f"Label counts: {label_counts}")

    y_binary = (df["label"] == "spam").astype(int).values
    texts = df["text"].tolist()

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts,
        y_binary,
        test_size=0.2,
        random_state=7,
        stratify=y_binary,
    )

    train_spam_share = y_train.mean() * 100.0
    test_spam_share = y_test.mean() * 100.0
    print(f"Train size: {len(X_train_text)} | Spam share: {train_spam_share:.2f}% ({y_train.sum()} spam)")
    print(f"Test size:  {len(X_test_text)} | Spam share: {test_spam_share:.2f}% ({y_test.sum()} spam)")
    print(
        "Stratification preserves the spam-to-ham class ratio across both train and test splits "
        "so evaluation is not skewed by random sampling variance.\n"
    )

    # 2. Tokenize
    print("=== 2. TOKENIZE ===")
    sample_idx = 0
    for idx, msg in enumerate(X_train_text):
        if len(word_tokenize(msg.lower())) >= 6:
            sample_idx = idx
            break

    sample_raw = X_train_text[sample_idx]
    sample_tokens = preprocess_text(sample_raw)
    print(f"Original message: {sample_raw}")
    print(f"Preprocessed tokens: {sample_tokens}")
    print(
        "Preprocessing lowercases all characters so case variants share one token and removes "
        "standalone punctuation/non-alphanumeric tokens after word_tokenize().\n"
    )

    train_tokens = [preprocess_text(msg) for msg in X_train_text]
    test_tokens = [preprocess_text(msg) for msg in X_test_text]

    # 3. Train CBOW and skip-gram
    print("=== 3. TRAIN CBOW AND SKIP-GRAM ===")
    cbow_model = Word2Vec(
        sentences=train_tokens,
        vector_size=50,
        window=3,
        min_count=2,
        epochs=20,
        workers=1,
        seed=7,
        sg=0,
    )
    skipgram_model = Word2Vec(
        sentences=train_tokens,
        vector_size=50,
        window=3,
        min_count=2,
        epochs=20,
        workers=1,
        seed=7,
        sg=1,
    )

    cbow_vocab_size = len(cbow_model.wv)
    sg_vocab_size = len(skipgram_model.wv)
    print(f"CBOW vocabulary size:      {cbow_vocab_size}")
    print(f"Skip-gram vocabulary size: {sg_vocab_size}")

    chosen_word = pick_known_word(
        cbow_model.wv,
        ["free", "call", "claim", "prize", "win", "get", "go", "ok"],
    )
    if chosen_word not in skipgram_model.wv:
        chosen_word = pick_known_word(skipgram_model.wv, list(cbow_model.wv.index_to_key))

    print(f"Chosen word: '{chosen_word}'")
    print(f"CBOW first 5 dims for '{chosen_word}':      {np.round(cbow_model.wv[chosen_word][:5], 6)}")
    print(f"Skip-gram first 5 dims for '{chosen_word}': {np.round(skipgram_model.wv[chosen_word][:5], 6)}\n")

    # 4. Inspect the embeddings
    print("=== 4. INSPECT THE EMBEDDINGS ===")
    common_vocab = [w for w in cbow_model.wv.index_to_key if w in skipgram_model.wv]
    neighbor_word = pick_known_word(
        cbow_model.wv,
        [w for w in ["free", "call", "text", "prize", "claim", "now", "mobile", "urgent"] if w in common_vocab],
    )
    if neighbor_word not in common_vocab:
        neighbor_word = common_vocab[0]

    cbow_neighbors = cbow_model.wv.most_similar(neighbor_word, topn=5)
    sg_neighbors = skipgram_model.wv.most_similar(neighbor_word, topn=5)
    print(f"Top 5 neighbors for '{neighbor_word}' (CBOW):      {[(w, round(s, 4)) for w, s in cbow_neighbors]}")
    print(f"Top 5 neighbors for '{neighbor_word}' (Skip-gram): {[(w, round(s, 4)) for w, s in sg_neighbors]}")

    pair_candidates_1 = ("free", "claim")
    pair_candidates_2 = ("call", "text")
    w1_a, w1_b = pair_candidates_1
    w2_a, w2_b = pair_candidates_2
    if not (w1_a in common_vocab and w1_b in common_vocab):
        w1_a, w1_b = common_vocab[0], common_vocab[1]
    if not (w2_a in common_vocab and w2_b in common_vocab):
        w2_a, w2_b = common_vocab[2], common_vocab[3]

    sim_p1_cbow = float(cbow_model.wv.similarity(w1_a, w1_b))
    sim_p1_sg = float(skipgram_model.wv.similarity(w1_a, w1_b))
    sim_p2_cbow = float(cbow_model.wv.similarity(w2_a, w2_b))
    sim_p2_sg = float(skipgram_model.wv.similarity(w2_a, w2_b))

    print(f"Pair 1 ('{w1_a}', '{w1_b}') -> CBOW: {sim_p1_cbow:.6f} | Skip-gram: {sim_p1_sg:.6f}")
    print(f"Pair 2 ('{w2_a}', '{w2_b}') -> CBOW: {sim_p2_cbow:.6f} | Skip-gram: {sim_p2_sg:.6f}")

    # Manual cosine similarity check on Pair 1 using CBOW vectors
    vec_a = cbow_model.wv[w1_a].astype(np.float64)
    vec_b = cbow_model.wv[w1_b].astype(np.float64)
    dot_ab = float(np.dot(vec_a, vec_b))
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    manual_cos = dot_ab / (norm_a * norm_b)
    print(
        f"Manual cosine check on CBOW ('{w1_a}', '{w1_b}'): "
        f"dot={dot_ab:.6f}, ||a||={norm_a:.6f}, ||b||={norm_b:.6f}, "
        f"manual_cos={manual_cos:.6f}, wv.similarity={sim_p1_cbow:.6f}, "
        f"diff={abs(manual_cos - sim_p1_cbow):.2e}\n"
    )

    # 5. Build message vectors
    print("=== 5. BUILD MESSAGE VECTORS ===")
    X_train_cbow = np.vstack([message_to_mean_vector(toks, cbow_model.wv, 50)[0] for toks in train_tokens])
    test_results = [message_to_mean_vector(toks, cbow_model.wv, 50) for toks in test_tokens]
    X_test_cbow = np.vstack([res[0] for res in test_results])
    zero_vec_test_count = sum(1 for _, has_known in test_results if not has_known)

    print(f"Train CBOW matrix shape: {X_train_cbow.shape}")
    print(f"Test CBOW matrix shape:  {X_test_cbow.shape}")
    print(f"Test messages requiring a zero vector (no known tokens): {zero_vec_test_count}\n")

    # 6. Train three models
    print("=== 6. TRAIN THREE MODELS ===")
    rf_cbow = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=7,
    )
    rf_cbow.fit(X_train_cbow, y_train)

    lr_cbow = LogisticRegression(
        class_weight="balanced",
        random_state=7,
        max_iter=1000,
    )
    lr_cbow.fit(X_train_cbow, y_train)

    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )
    X_train_tfidf = tfidf.fit_transform(X_train_text)
    X_test_tfidf = tfidf.transform(X_test_text)

    lr_tfidf = LogisticRegression(
        class_weight="balanced",
        random_state=7,
        max_iter=1000,
    )
    lr_tfidf.fit(X_train_tfidf, y_train)
    print("Trained Model 1 (Mean CBOW + Random Forest, 200 trees), Model 2 (Mean CBOW + Logistic Regression), "
          "and Model 3 (TF-IDF 1-2 grams + Logistic Regression).\n")

    # 7. Evaluate and compare
    print("=== 7. EVALUATE AND COMPARE ===")
    models_info = [
        ("Model 1: CBOW + RF", rf_cbow, X_test_cbow),
        ("Model 2: CBOW + LogReg", lr_cbow, X_test_cbow),
        ("Model 3: TF-IDF + LogReg", lr_tfidf, X_test_tfidf),
    ]

    predictions = {}
    rows = []
    for name, clf, X_eval in models_info:
        y_pred = clf.predict(X_eval)
        predictions[name] = y_pred
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        rows.append((name, acc, prec, rec, f1, fp))

    print(f"{'Model':<26} {'Accuracy':>9} {'Spam Prec':>10} {'Spam Rec':>9} {'Spam F1':>9} {'False Alarms':>13}")
    print("-" * 82)
    for name, acc, prec, rec, f1, fp in rows:
        print(f"{name:<26} {acc:>9.4f} {prec:>10.4f} {rec:>9.4f} {f1:>9.4f} {fp:>13d}")
    print()

    for name in ("Model 2: CBOW + LogReg", "Model 3: TF-IDF + LogReg"):
        cm = confusion_matrix(y_test, predictions[name], labels=[0, 1])
        print(f"Confusion Matrix - {name} (rows=Actual, cols=Predicted):")
        print(f"              Pred Ham (0)   Pred Spam (1)")
        print(f"Actual Ham (0)      {cm[0, 0]:>8d}       {cm[0, 1]:>8d}")
        print(f"Actual Spam (1)     {cm[1, 0]:>8d}       {cm[1, 1]:>8d}\n")

    # 8. Analyze mistakes (Model 1: CBOW + Random Forest)
    print("=== 8. ANALYZE MISTAKES (MODEL 1) ===")
    pred_m1 = predictions["Model 1: CBOW + RF"]
    missed_spam = [msg for msg, y_t, y_p in zip(X_test_text, y_test, pred_m1) if y_t == 1 and y_p == 0]
    false_alarms = [msg for msg, y_t, y_p in zip(X_test_text, y_test, pred_m1) if y_t == 0 and y_p == 1]

    print(f"Total missed spam (False Negatives) in Model 1: {len(missed_spam)}")
    for i, msg in enumerate(missed_spam[:5], 1):
        print(f"  Missed Spam {i}: {msg}")

    print(f"Total false alarms (False Positives) in Model 1: {len(false_alarms)}")
    for i, msg in enumerate(false_alarms[:5], 1):
        print(f"  False Alarm {i}: {msg}\n")

    # 9. Inspect the effect of averaging
    print("=== 9. INSPECT THE EFFECT OF AVERAGING ===")
    msg_order_1 = "free prize claim now"
    msg_order_2 = "now claim prize free"
    toks_1 = preprocess_text(msg_order_1)
    toks_2 = preprocess_text(msg_order_2)
    vec_1, _ = message_to_mean_vector(toks_1, cbow_model.wv, 50)
    vec_2, _ = message_to_mean_vector(toks_2, cbow_model.wv, 50)

    print(f"Message A: '{msg_order_1}' -> tokens {toks_1}")
    print(f"Mean vector A (first 8 dims): {np.round(vec_1[:8], 6)}")
    print(f"Message B: '{msg_order_2}' -> tokens {toks_2}")
    print(f"Mean vector B (first 8 dims): {np.round(vec_2[:8], 6)}")
    print(f"np.allclose(vec_1, vec_2): {np.allclose(vec_1, vec_2)}\n")

    # 10. Predict new messages
    print("=== 10. PREDICT NEW MESSAGES ===")
    new_messages = [
        ("SPAM_1", "URGENT! You won a free iPhone voucher. Call 0800123456 now to claim!"),
        ("SPAM_2", "Congratulations! Your mobile number won 5000 cash prize. Reply WIN today."),
        ("HAM_1", "Hey, are we still meeting at the library around 4 pm today?"),
        ("HAM_2", "I just got home safely, thanks for checking in."),
        ("MIXED_3", "Free coffee coupon at the campus shop if you bring your student card."),
    ]

    new_tokens = [preprocess_text(m) for _, m in new_messages]
    X_new_cbow = np.vstack([message_to_mean_vector(toks, cbow_model.wv, 50)[0] for toks in new_tokens])
    new_preds = rf_cbow.predict(X_new_cbow)
    new_probs = rf_cbow.predict_proba(X_new_cbow)[:, 1]

    for (tag, msg), p, prob in zip(new_messages, new_preds, new_probs):
        pred_label = "SPAM" if p == 1 else "HAM"
        print(f"[{tag}] Pred={pred_label} (spam_prob={prob:.3f}) | {msg}")


if __name__ == "__main__":
    main()