# ============================================================
# Assignment 5 - Word embeddings
# Student: Abdrihman Hussein
# Trains CBOW and skip-gram on SMS text, averages word vectors into
# message vectors, and compares three spam classifiers.
#
# Run from the repository root after code/sms-data-processing.py:
#   python submissions/Abdrihman-Hussein/assignment-05/word_embeddings_practice.py > output.txt
#
# The script finds the repository root from its own location, so it can also
# be run from inside this assignment folder.
# ============================================================

import re
import sys
from pathlib import Path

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

# Windows does not use UTF-8 by default, and some SMS contain special characters.
sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
CLEAN_PATH = REPO_ROOT / "dataset" / "clean_sms_spam.csv"

if not CLEAN_PATH.exists():
    raise SystemExit(
        "Clean data not found. Run code/sms-data-processing.py first, "
        "then run this script."
    )

RANDOM_STATE = 7
TEST_SIZE = 0.2
VECTOR_SIZE = 50
WINDOW = 3
MIN_COUNT = 2
EPOCHS = 20

# --------------------------------
# 1) Explore the cleaned data and make one stratified split
# The split is created once and reused by every model, so differences in the
# results come from the representation or the classifier, not from new data.
# --------------------------------
df = pd.read_csv(CLEAN_PATH, encoding="utf-8")

print("=" * 70)
print("ASSIGNMENT 5 - WORD EMBEDDINGS (student: Abdrihman Hussein)")
print("=" * 70)

print("\n=== 1) EXPLORE THE CLEANED DATA AND SPLIT ===")
print("File:", "dataset/clean_sms_spam.csv")
print("Cleaned messages:", len(df))
print("Label counts:")
print(df["label"].value_counts().to_string())

train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"],
    df["label"],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["label"],
)

print("\nTraining messages:", len(train_text), "| spam:", int((train_labels == "spam").sum()),
      "| spam share:", round((train_labels == "spam").mean() * 100, 2), "%")
print("Test messages:    ", len(test_text), "| spam:", int((test_labels == "spam").sum()),
      "| spam share:", round((test_labels == "spam").mean() * 100, 2), "%")
print("Spam share in the full data:", round((df["label"] == "spam").mean() * 100, 2), "%")
print("Stratification keeps the spam share close to", round((df["label"] == "spam").mean() * 100, 2),
      "% in both splits.")

# --------------------------------
# 2) Tokenize
# Rules: lowercase every message (so "FREE" and "free" are one token), use
# NLTK to separate punctuation from words, then keep only tokens whose first
# character is a letter, digit or underscore. This drops "!", ".", "?" and
# other punctuation marks. Numbers such as 80086 are kept because they can be
# a spam signal (short codes and phone numbers).
# --------------------------------
def tokenize(message):
    tokens = word_tokenize(message.lower())
    return [token for token in tokens if re.match(r"\w", token)]


train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]

example_message = "Claim your FREE prize now! Text WIN to 80086, or call 09061701461."

print("\n=== 2) TOKENIZE ONE MESSAGE ===")
print("Before:", example_message)
print("Lowercase and split on spaces:", example_message.lower().split())
print("After word_tokenize + filter:  ", tokenize(example_message))
print("Rules: lowercase, separate punctuation with word_tokenize(), keep tokens that start")
print("with a word character. Punctuation is dropped; digits and short codes stay.")

# --------------------------------
# 3) Train CBOW and skip-gram on the same training tokens
# sg=0 is CBOW (context predicts the target word). sg=1 is skip-gram (the
# target word predicts each nearby context word). Everything else is fixed so
# the comparison isolates the training objective. Fitting on training text
# only keeps the test vocabulary out of the embedding model.
# --------------------------------
cbow = Word2Vec(
    train_tokens,
    vector_size=VECTOR_SIZE,
    window=WINDOW,
    min_count=MIN_COUNT,
    sg=0,
    epochs=EPOCHS,
    workers=1,
    seed=RANDOM_STATE,
)
skipgram = Word2Vec(
    train_tokens,
    vector_size=VECTOR_SIZE,
    window=WINDOW,
    min_count=MIN_COUNT,
    sg=1,
    epochs=EPOCHS,
    workers=1,
    seed=RANDOM_STATE,
)

cbow_vectors = cbow.wv
skipgram_vectors = skipgram.wv

# Choose a word that both models learned. "free" is a common spam cue.
chosen_word = "free"
if chosen_word not in cbow_vectors or chosen_word not in skipgram_vectors:
    chosen_word = next(
        word for word in cbow_vectors.index_to_key if word in skipgram_vectors
    )

print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")
print(f"Settings: vector_size={VECTOR_SIZE}, window={WINDOW}, "
      f"min_count={MIN_COUNT}, epochs={EPOCHS}, workers=1, seed={RANDOM_STATE}")
print("CBOW (sg=0) vocabulary size:    ", len(cbow_vectors))
print("Skip-gram (sg=1) vocabulary size:", len(skipgram_vectors))
print("Dimensions per word:", cbow_vectors.vector_size)
print(f"First five CBOW coordinates for '{chosen_word}':    ",
      cbow_vectors[chosen_word][:5].round(3))
print(f"First five skip-gram coordinates for '{chosen_word}':",
      skipgram_vectors[chosen_word][:5].round(3))

# --------------------------------
# 4) Inspect the embeddings
# Nearest neighbors are ranked by cosine similarity. Two word pairs are
# compared under both models, then one pair is recalculated by hand from the
# dot product and vector lengths.
# --------------------------------
print("\n=== 4) INSPECT THE EMBEDDINGS ===")
print(f"Five nearest neighbors of '{chosen_word}' in CBOW:    ",
      [word for word, _ in cbow_vectors.most_similar(chosen_word, topn=5)])
print(f"Five nearest neighbors of '{chosen_word}' in skip-gram:",
      [word for word, _ in skipgram_vectors.most_similar(chosen_word, topn=5)])

candidate_pairs = [("good", "great"), ("free", "win"), ("home", "house"), ("call", "text")]
pairs = []
for first, second in candidate_pairs:
    if (first in cbow_vectors and second in cbow_vectors
            and first in skipgram_vectors and second in skipgram_vectors):
        pairs.append((first, second))
pairs = pairs[:2]

print("\nCosine similarities under both models:")
for first, second in pairs:
    print(f"  {first!r} vs {second!r}: CBOW = "
          f"{cbow_vectors.similarity(first, second):.4f} | skip-gram = "
          f"{skipgram_vectors.similarity(first, second):.4f}")

first, second = pairs[0]
vector_a = cbow_vectors[first].astype(float)
vector_b = cbow_vectors[second].astype(float)
dot_product = float(np.dot(vector_a, vector_b))
length_a = float(np.linalg.norm(vector_a))
length_b = float(np.linalg.norm(vector_b))
manual_cosine = dot_product / (length_a * length_b)
model_cosine = float(cbow_vectors.similarity(first, second))

print(f"\nManual cosine calculation for '{first}' and '{second}' (CBOW):")
print(f"  dot product = {dot_product:.4f}")
print(f"  length({first}) = {length_a:.4f} | length({second}) = {length_b:.4f}")
print(f"  cosine = {dot_product:.4f} / ({length_a:.4f} x {length_b:.4f}) = {manual_cosine:.4f}")
print(f"  model similarity = {model_cosine:.4f}")
print("  matches:", bool(np.isclose(manual_cosine, model_cosine, atol=1e-6)))

# --------------------------------
# 5) Average the known CBOW word vectors into one message vector
# Every message becomes 50 features: the mean of the vectors of the tokens
# that the model knows. Unknown tokens are skipped. If no token is known, the
# message gets an all-zero vector, which carries no word information.
# --------------------------------
def average_vector(tokens, word_vectors):
    known = [word_vectors[token] for token in tokens if token in word_vectors]
    if known:
        return np.mean(known, axis=0)
    return np.zeros(word_vectors.vector_size, dtype=np.float32)


train_vectors = np.vstack([average_vector(tokens, cbow_vectors) for tokens in train_tokens])
test_vectors = np.vstack([average_vector(tokens, cbow_vectors) for tokens in test_tokens])

zero_vector_test = int(np.sum(~np.any(test_vectors, axis=1)))

print("\n=== 5) AVERAGE WORD VECTORS INTO MESSAGE VECTORS ===")
print("Training matrix shape:", train_vectors.shape)
print("Test matrix shape:    ", test_vectors.shape)
print("Test messages that need a zero vector (no known tokens):", zero_vector_test)
print("First five values of the first training message:",
      train_vectors[0, :5].round(3))

# --------------------------------
# 6) Train three models on the same split
# Models 1 and 2 use the same averaged CBOW message vectors. Model 3 changes
# only the representation to TF-IDF and keeps Logistic Regression, which makes
# the effect of the representation visible. All three use balanced class
# weights and the same random seed.
# --------------------------------
tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)

models = [
    (
        "1) Mean CBOW + RandomForest(200)",
        RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE
        ),
        train_vectors,
        test_vectors,
    ),
    (
        "2) Mean CBOW + LogisticRegression",
        LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        train_vectors,
        test_vectors,
    ),
    (
        "3) TF-IDF + LogisticRegression",
        LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        tfidf_train,
        tfidf_test,
    ),
]

print("\n=== 6) TRAIN THREE MODELS ===")
print("Model 1: mean CBOW vectors + Random Forest (200 trees)")
print("Model 2: mean CBOW vectors + Logistic Regression (max_iter=1000)")
print("Model 3: TF-IDF (stop_words=english, ngram_range=(1, 2)) + "
      "Logistic Regression (max_iter=1000)")
print("All use class_weight='balanced' and random_state=7.")
print("TF-IDF vocabulary size:", len(tfidf.vocabulary_))
print("TF-IDF training matrix shape:", tfidf_train.shape)

fitted = {}
for name, model, train_matrix, test_matrix in models:
    model.fit(train_matrix, train_labels)
    fitted[name] = (model, test_matrix)
    print(f"  trained: {name}")

# --------------------------------
# 7) Evaluate and compare
# Spam is the positive class. A false alarm is a ham message predicted as
# spam. The confusion matrices for models 2 and 3 keep spam first, so
# [0, 0] = TP, [0, 1] = FN, [1, 0] = FP, [1, 1] = TN.
# --------------------------------
results = []
predictions = {}

print("\n=== 7) EVALUATE AND COMPARE (positive class = spam) ===")
for name, model, _, _ in models:
    y_pred = model.predict(fitted[name][1])
    predictions[name] = y_pred
    cm = confusion_matrix(test_labels, y_pred, labels=["spam", "ham"])
    results.append({
        "model": name,
        "accuracy": accuracy_score(test_labels, y_pred),
        "spam_precision": precision_score(test_labels, y_pred, pos_label="spam", zero_division=0),
        "spam_recall": recall_score(test_labels, y_pred, pos_label="spam", zero_division=0),
        "spam_f1": f1_score(test_labels, y_pred, pos_label="spam", zero_division=0),
        "false_alarms": cm[1, 0],
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

for name in ("2) Mean CBOW + LogisticRegression", "3) TF-IDF + LogisticRegression"):
    cm = confusion_matrix(test_labels, predictions[name], labels=["spam", "ham"])
    print("\nConfusion matrix -", name)
    print(pd.DataFrame(
        cm,
        index=["Actual: spam", "Actual: ham"],
        columns=["Pred: spam", "Pred: ham"],
    ))
    print("TP =", cm[0, 0], "| FP =", cm[1, 0], "| FN =", cm[0, 1], "| TN =", cm[1, 1])

# --------------------------------
# 8) Analyze model 1's mistakes
# Print up to five missed spam messages and five false alarms. Describing a
# pattern is only possible if there are enough errors to see one.
# --------------------------------
error_table = pd.DataFrame({
    "text": test_text.values,
    "true": test_labels.values,
    "predicted": predictions["1) Mean CBOW + RandomForest(200)"],
})
missed_spam = error_table[(error_table["true"] == "spam") & (error_table["predicted"] == "ham")]
false_alarms = error_table[(error_table["true"] == "ham") & (error_table["predicted"] == "spam")]

print("\n=== 8) MODEL 1 MISTAKES ===")
print("Missed spam:", len(missed_spam), "| False alarms:", len(false_alarms))

print("\nUp to five missed spam messages:")
if missed_spam.empty:
    print("  None in this test split.")
else:
    for number, (_, row) in enumerate(missed_spam.head(5).iterrows(), start=1):
        print(f"  {number}. {row['text']}")

print("\nUp to five false alarms:")
if false_alarms.empty:
    print("  None in this test split.")
else:
    for number, (_, row) in enumerate(false_alarms.head(5).iterrows(), start=1):
        print(f"  {number}. {row['text']}")

# --------------------------------
# 9) Effect of averaging: word order disappears
# Both messages contain the same known words in a different order, so their
# mean vectors are identical. The classifier therefore cannot tell them apart
# from these features even when the order changes the meaning.
# --------------------------------
first_message = "free prize claim now"
second_message = "now claim prize free"
first_vector = average_vector(tokenize(first_message), cbow_vectors)
second_vector = average_vector(tokenize(second_message), cbow_vectors)

print("\n=== 9) EFFECT OF AVERAGING (WORD ORDER) ===")
print("Message A:", first_message, "| tokens:", tokenize(first_message))
print("Message B:", second_message, "| tokens:", tokenize(second_message))
print("Mean vector A:", np.array2string(first_vector, precision=3, suppress_small=False))
print("Mean vector B:", np.array2string(second_vector, precision=3, suppress_small=False))
print("np.allclose(A, B):", bool(np.allclose(first_vector, second_vector)))

# --------------------------------
# 10) Predict five new messages with model 1
# At least two spam and two ham, written by me. The same tokenizer and the
# same fitted CBOW vectors are used, so new messages go through the same
# pipeline as the training data.
# --------------------------------
new_messages = [
    ("spam", "WIN a free £500 Tesco voucher! Text CLAIM to 80086 now."),
    ("spam", "Urgent: your mobile number won a prize. Call 09061701461 to claim."),
    ("ham", "Hi Mum, I'll be home by 7. Do you need anything from the shop?"),
    ("ham", "Can we move our meeting to Thursday at 10? I have an appointment."),
    ("unsure", "Free football tickets for students tonight, bring your student ID."),
]

rf_model = fitted["1) Mean CBOW + RandomForest(200)"][0]
new_vectors = np.vstack([
    average_vector(tokenize(message), cbow_vectors) for _, message in new_messages
])
new_predictions = rf_model.predict(new_vectors)
new_probabilities = rf_model.predict_proba(new_vectors)
spam_index = list(rf_model.classes_).index("spam")

print("\n=== 10) PREDICT FIVE NEW MESSAGES WITH MODEL 1 ===")
for (my_label, message), predicted, probabilities in zip(
    new_messages, new_predictions, new_probabilities
):
    print(f"  My label: {my_label:<6} | Predicted: {predicted:<4} | "
          f"spam probability: {probabilities[spam_index]:.3f} | {message}")

print("\nDone.")
