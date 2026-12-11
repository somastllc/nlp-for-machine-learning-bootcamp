import re

import numpy as np
import pandas as pd
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


path = "dataset/clean_sms.csv"



df = pd.read_csv(path)

print("Cleaned messages:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", int(df["text"].isna().sum()))
print("Duplicate text:", int(df["text"].duplicated().sum()))
print("Label counts:")
print(df["label"].value_counts().to_string())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")


xtrain , xtest , ytrain , ytest = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=7, stratify=df["label"]
)
print("Training messages:", len(xtrain))
print("Training spam:", int((ytrain == "spam").sum()))
print("Training ham:", int((ytrain == "ham").sum()))
print("Training spam share:", round((ytrain == "spam").mean() * 100, 2), "%")

print("Test messages:", len(xtest))
print("Test spam:", int((ytest == "spam").sum()))
print("Test ham:", int((ytest == "ham").sum()))
print("Test spam share:", round((ytest == "spam").mean() * 100, 2), "%")

def process_text(text: str) -> list[str]:
    tokens = word_tokenize(str(text).lower())
    return [token for token in tokens if token.isalpha()]

tr_tokens = [process_text(msg) for msg in xtrain]
te_tokens = [process_text(msg) for msg in xtest]

sample_msg= xtrain.iloc[0] if hasattr(xtrain, "iloc") else xtrain[0]
sample_tokens = process_text(sample_msg)
print(sample_msg)
print(sample_tokens)

#train CBOW & SKIP_GRAM 
cbow_model = Word2Vec(
    sentences=tr_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    epochs=20,
    workers=1,
    seed=7,
    sg=0,
)

skipgram_model = Word2Vec(
    sentences=tr_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    epochs=20,
    workers=1,
    seed=7,
    sg=1,
)

print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))

chosen_word = "free"
if chosen_word in cbow_model.wv and chosen_word in skipgram_model.wv:
    print(f"CBOW first 5 coordinates for '{chosen_word}':", cbow_model.wv[chosen_word][:5])
    print(f"Skip-gram first 5 coordinates for '{chosen_word}':", skipgram_model.wv[chosen_word][:5])
else:
    print(f"Word '{chosen_word}' not found in both vocabularies.")



#inspect 
def manual_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    dot_product = float(np.dot(vec_a, vec_b))
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


inspect_word = "free"
if inspect_word in cbow_model.wv and inspect_word in skipgram_model.wv:
    print(f"Top 5 nearest neighbors for '{inspect_word}' (CBOW):")
    for neighbor, score in cbow_model.wv.most_similar(inspect_word, topn=5):
        print(f" {neighbor}: {score:.4f}")

    print(f"Top 5 nearest neighbors for '{inspect_word}' (Skip-gram):")
    for neighbor, score in skipgram_model.wv.most_similar(inspect_word, topn=5):
        print(f" {neighbor}: {score:.4f}")
else:
    print(f"Word '{inspect_word}' not in both vocabularies.")

pairs = [("free", "win"), ("call", "text")]

for idx, (w1, w2) in enumerate(pairs, start=1):
    if (
        w1 in cbow_model.wv
        and w2 in cbow_model.wv
        and w1 in skipgram_model.wv
        and w2 in skipgram_model.wv
    ):
        cbow_sim = float(cbow_model.wv.similarity(w1, w2))
        sg_sim = float(skipgram_model.wv.similarity(w1, w2))
        print(f"Pair {idx} ('{w1}', '{w2}') -> CBOW sim: {cbow_sim:.4f} | Skip-gram sim: {sg_sim:.4f}")

        if idx == 1:
            cbow_v1 = cbow_model.wv[w1]
            cbow_v2 = cbow_model.wv[w2]
            cbow_manual = manual_cosine_similarity(cbow_v1, cbow_v2)

            sg_v1 = skipgram_model.wv[w1]
            sg_v2 = skipgram_model.wv[w2]
            sg_manual = manual_cosine_similarity(sg_v1, sg_v2)

            print(
                f" Manual calculation Pair 1 (CBOW) -> dot: {np.dot(cbow_v1, cbow_v2):.4f}, "
                f"||v1||: {np.linalg.norm(cbow_v1):.4f}, ||v2||: {np.linalg.norm(cbow_v2):.4f}, "
                f"manual cos: {cbow_manual:.4f} vs model: {cbow_sim:.4f}"
            )
            print(
                f" Manual calculation Pair 1 (Skip-gram) -> dot: {np.dot(sg_v1, sg_v2):.4f}, "
                f"||v1||: {np.linalg.norm(sg_v1):.4f}, ||v2||: {np.linalg.norm(sg_v2):.4f}, "
                f"manual cos: {sg_manual:.4f} vs model: {sg_sim:.4f}"
            )
    else:
        print(f"Pair {idx} ('{w1}', '{w2}') contains out-of-vocabulary word(s).")


# building massege

vector_size = cbow_model.vector_size
wv = cbow_model.wv


def message_to_mean_vector(tokens: list[str], model_wv, dim: int) -> tuple[np.ndarray, bool]:
    known_vectors = [model_wv[tok] for tok in tokens if tok in model_wv]
    if not known_vectors:
        return np.zeros(dim, dtype=np.float32), True
    return np.mean(known_vectors, axis=0).astype(np.float32), False


def build_message_matrix(token_lists: list[list[str]], model_wv, dim: int) -> tuple[np.ndarray, int]:
    vectors = []
    zero_count = 0
    for tokens in token_lists:
        vec, used_zero = message_to_mean_vector(tokens, model_wv, dim)
        vectors.append(vec)
        if used_zero:
            zero_count += 1
    return np.vstack(vectors), zero_count


X_train_cbow, train_zero_vectors = build_message_matrix(tr_tokens, wv, vector_size)
X_test_cbow, test_zero_vectors = build_message_matrix(te_tokens, wv, vector_size)

print("X_train CBOW shape:", X_train_cbow.shape)
print("X_test CBOW shape:", X_test_cbow.shape)
print("Test messages using zero vector:", test_zero_vectors)
print("Train messages using zero vector:", train_zero_vectors)


# 1. TF-IDF + Logistic Regression (fit vectorizer & classifier on training data only)
tfidf_vectorizer = TfidfVectorizer()
X_train_tfidf = tfidf_vectorizer.fit_transform(xtrain)
X_test_tfidf = tfidf_vectorizer.transform(xtest)

tfidf_lr_clf = LogisticRegression(max_iter=1000, random_state=7)
tfidf_lr_clf.fit(X_train_tfidf, ytrain)

# 2. CBOW mean vectors + Logistic Regression
cbow_lr_clf = LogisticRegression(max_iter=1000, random_state=7)
cbow_lr_clf.fit(X_train_cbow, ytrain)

# 3. CBOW mean vectors + Random Forest
cbow_rf_clf = RandomForestClassifier(n_estimators=100, random_state=7)
cbow_rf_clf.fit(X_train_cbow, ytrain)

print("Trained Model 1: TF-IDF + Logistic Regression")
print("Trained Model 2: CBOW mean vectors + Logistic Regression")
print("Trained Model 3: CBOW mean vectors + Random Forest")

#Evaluate and compare

models_and_inputs = [
    ("TF-IDF + Logistic Regression", tfidf_lr_clf, X_test_tfidf),
    ("CBOW mean vectors + Logistic Regression", cbow_lr_clf, X_test_cbow),
    ("CBOW mean vectors + Random Forest", cbow_rf_clf, X_test_cbow),
]

for name, clf, X_te in models_and_inputs:
    y_pred = clf.predict(X_te)

    acc = accuracy_score(ytest, y_pred)
    prec = precision_score(ytest, y_pred, pos_label="spam", zero_division=0)
    rec = recall_score(ytest, y_pred, pos_label="spam", zero_division=0)
    f1 = f1_score(ytest, y_pred, pos_label="spam", zero_division=0)
    cm = confusion_matrix(ytest, y_pred, labels=["ham", "spam"])

    print(f"\nModel: {name}")
    print(f" Accuracy : {acc:.4f}")
    print(f" Precision (spam): {prec:.4f}")
    print(f" Recall (spam): {rec:.4f}")
    print(f" F1-score (spam): {f1:.4f}")
    print(" Confusion Matrix [rows=true (ham, spam), cols=pred (ham, spam)]:")
    print(cm)

#ANALYZE MISTAKES
y_pred_model1 = tfidf_lr_clf.predict(X_test_tfidf)

missed_spam = []
false_alarms = []

for msg, true_label, pred_label in zip(xtest, ytest, y_pred_model1):
    if true_label == "spam" and pred_label == "ham":
        missed_spam.append(msg)
    elif true_label == "ham" and pred_label == "spam":
        false_alarms.append(msg)

print(f"Total missed spam (Model 1): {len(missed_spam)}")
print("Up to 5 missed spam messages:")
for i, msg in enumerate(missed_spam[:5], start=1):
    print(f" {i}. {msg}")

print(f"\nTotal false alarms (Model 1): {len(false_alarms)}")
print("Up to 5 false alarms:")
for i, msg in enumerate(false_alarms[:5], start=1):
    print(f" {i}. {msg}")


#inspect the effect
candidate_words = ["free", "win", "call", "now", "txt", "ur"]
known_sample_words = [w for w in candidate_words if w in cbow_model.wv][:4]

if len(known_sample_words) < 2:
    known_sample_words = list(cbow_model.wv.key_to_index.keys())[:4]

msg_a_tokens = known_sample_words
msg_b_tokens = list(reversed(known_sample_words))

vec_a, _ = message_to_mean_vector(msg_a_tokens, cbow_model.wv, cbow_model.vector_size)
vec_b, _ = message_to_mean_vector(msg_b_tokens, cbow_model.wv, cbow_model.vector_size)

are_equal = np.allclose(vec_a, vec_b)

print("Message A tokens:", msg_a_tokens)
print("Message B tokens:", msg_b_tokens)
print("Mean vector A (first 5 values):", vec_a[:5])
print("Mean vector B (first 5 values):", vec_b[:5])
print("Do the mean vectors match (np.allclose)?:", are_equal)


#Predict new messages
new_messages = [
    ("URGENT! You won a FREE £1000 prize claim now at http://claim-win.example", "spam"),
    ("Congratulations! Your mobile number has been selected for a cash reward. Reply WIN now.", "spam"),
    ("Hey, are we still meeting at 4 pm for study and review?", "ham"),
    ("Thanks for sending the notes earlier, I will check them tonight.", "ham"),
    ("Can you confirm when you arrive home safely?", "ham"),
]

new_texts = [msg for msg, _ in new_messages]


new_tokens_preview = [process_text(msg) for msg in new_texts]
X_new_tfidf = tfidf_vectorizer.transform(new_texts)
new_preds = tfidf_lr_clf.predict(X_new_tfidf)

for idx, ((msg, expected_type), toks, pred) in enumerate(
    zip(new_messages, new_tokens_preview, new_preds), start=1
):
    print(f"\nNew message {idx} (intended: {expected_type}):")
    print(f" Text : {msg}")
    print(f" Tokens : {toks}")
    print(f" Prediction: {pred}")




