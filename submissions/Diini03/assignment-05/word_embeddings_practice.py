import re
import sys

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding="utf-8")
np.set_printoptions(linewidth=110)

DATA_PATH = "dataset/clean_sms_spam.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 7

NEW_MESSAGES = {
    "Spam 1": "WINNER! You have won a free prize. Call 09061234567 now to claim your cash",
    "Spam 2": "URGENT! Your mobile number was selected for a 500 pound reward. Text WIN to 80082",
    "Ham 1": "Hey, are we still meeting for lunch tomorrow?",
    "Ham 2": "I will call you when I get home, please save me some dinner",
    "Tricky": "Free entry to the lecture tonight, just bring your student card",
}


def heading(number, title):
    print("\n=== " + str(number) + ") " + title + " ===")


def tokenize(message):
    tokens = word_tokenize(message.lower())
    return [token for token in tokens if re.match(r"\w", token)]


def average_vector(tokens, word_vectors):
    known_vectors = [word_vectors[token] for token in tokens if token in word_vectors]
    if known_vectors:
        return np.mean(known_vectors, axis=0)
    return np.zeros(word_vectors.vector_size, dtype=np.float32)


def has_known_token(tokens, word_vectors):
    return any(token in word_vectors for token in tokens)


def spam_scores(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=["ham", "spam"]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Spam precision": precision_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "Spam recall": recall_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "Spam F1": f1_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "False alarms": int(fp),
        "Missed spam": int(fn),
    }


def matrix_table(y_true, y_pred):
    return pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=["spam", "ham"]),
        index=["Actual: spam", "Actual: ham"],
        columns=["Pred: spam", "Pred: ham"],
    )


df = pd.read_csv(DATA_PATH)
train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"], df["label"], test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
)

heading(1, "EXPLORE AND SPLIT")
print("Cleaned messages:", len(df))
print("Label counts:", df["label"].value_counts().to_dict())
print("Spam share of all messages:", round((df["label"] == "spam").mean() * 100, 2), "%")
print("Settings: test_size =", TEST_SIZE, "| random_state =", RANDOM_STATE, "| stratify = label")
print("Training messages:", len(train_text), "| spam:", int((train_labels == "spam").sum()), "| spam share:", round((train_labels == "spam").mean() * 100, 2), "%")
print("Test messages:    ", len(test_text), "| spam:", int((test_labels == "spam").sum()), "| spam share:", round((test_labels == "spam").mean() * 100, 2), "%")

heading(2, "TOKENIZE")
example_message = train_text[train_labels == "spam"].iloc[0]
print("Original message:", example_message)
print("Lowercase and split on spaces:", example_message.lower().split())
raw_tokens = word_tokenize(example_message.lower())
kept_tokens = tokenize(example_message)
print("NLTK word_tokenize on the lowercase text:", raw_tokens)
print("After keeping only tokens that start with a letter or digit:", kept_tokens)
print("Tokens dropped:", [token for token in raw_tokens if not re.match(r"\w", token)])

train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]
print("Training messages with no tokens at all:", sum(len(tokens) == 0 for tokens in train_tokens))
print("Average tokens per training message:", round(sum(len(tokens) for tokens in train_tokens) / len(train_tokens), 2))

heading(3, "TRAIN CBOW AND SKIP GRAM")
cbow = Word2Vec(train_tokens, vector_size=50, window=3, min_count=2, sg=0, epochs=20, workers=1, seed=RANDOM_STATE)
skipgram = Word2Vec(train_tokens, vector_size=50, window=3, min_count=2, sg=1, epochs=20, workers=1, seed=RANDOM_STATE)
cbow_vectors = cbow.wv
skipgram_vectors = skipgram.wv
print("Settings: vector_size=50, window=3, min_count=2, epochs=20, workers=1, seed=7")
print("CBOW vocabulary size:     ", len(cbow_vectors))
print("Skip gram vocabulary size:", len(skipgram_vectors))
chosen_word = "free"
print("Chosen word:", chosen_word, "| known by both:", chosen_word in cbow_vectors and chosen_word in skipgram_vectors)
print("CBOW first five coordinates:     ", cbow_vectors[chosen_word][:5].round(3))
print("Skip gram first five coordinates:", skipgram_vectors[chosen_word][:5].round(3))

heading(4, "INSPECT THE EMBEDDINGS")
for name, vectors in (("CBOW", cbow_vectors), ("Skip gram", skipgram_vectors)):
    neighbors = [(word, round(float(score), 3)) for word, score in vectors.most_similar(chosen_word, topn=5)]
    print("Five nearest neighbors of '" + chosen_word + "' in " + name + ":", neighbors)

pairs = [("free", "win"), ("good", "great")]
print("\nCosine similarity of two pairs")
for first, second in pairs:
    known = all(word in cbow_vectors and word in skipgram_vectors for word in (first, second))
    if known:
        print("  " + first + " vs " + second + " | CBOW:", round(float(cbow_vectors.similarity(first, second)), 3),
              "| Skip gram:", round(float(skipgram_vectors.similarity(first, second)), 3))
    else:
        print("  " + first + " vs " + second + " | at least one word is unknown")

first, second = "free", "win"
vector_a = cbow_vectors[first]
vector_b = cbow_vectors[second]
dot_product = float(np.dot(vector_a, vector_b))
length_a = float(np.linalg.norm(vector_a))
length_b = float(np.linalg.norm(vector_b))
by_hand = dot_product / (length_a * length_b)
print("\nCosine by hand for '" + first + "' and '" + second + "' in CBOW")
print("  dot product:", round(dot_product, 4))
print("  length of", first + ":", round(length_a, 4), "| length of", second + ":", round(length_b, 4))
print("  cosine = dot / (length a * length b) =", round(dot_product, 4), "/ (" + str(round(length_a, 4)), "*", str(round(length_b, 4)) + ") =", round(by_hand, 4))
print("  gensim similarity:", round(float(cbow_vectors.similarity(first, second)), 4))
print("  Same result:", bool(np.isclose(by_hand, float(cbow_vectors.similarity(first, second)), atol=1e-5)))

heading(5, "MESSAGE VECTORS FROM CBOW")
train_vectors = np.vstack([average_vector(tokens, cbow_vectors) for tokens in train_tokens])
test_vectors = np.vstack([average_vector(tokens, cbow_vectors) for tokens in test_tokens])
print("Training matrix shape:", train_vectors.shape)
print("Test matrix shape:    ", test_vectors.shape)
print("First five values of the first training message:", train_vectors[0, :5].round(3))
print("Training messages that need a zero vector:", sum(not has_known_token(tokens, cbow_vectors) for tokens in train_tokens))
zero_test = [index for index, tokens in enumerate(test_tokens) if not has_known_token(tokens, cbow_vectors)]
print("Test messages that need a zero vector:", len(zero_test))
for index in zero_test[:5]:
    print("  -", test_text.iloc[index], "| label:", test_labels.iloc[index])

heading(6, "TRAIN THREE MODELS")
forest = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE)
forest.fit(train_vectors, train_labels)
embedding_logistic = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
embedding_logistic.fit(train_vectors, train_labels)
tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)
tfidf_logistic = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
tfidf_logistic.fit(tfidf_train, train_labels)
print("1) Mean CBOW vectors + Random Forest (200 trees, balanced)")
print("2) Mean CBOW vectors + Logistic Regression (balanced)")
print("3) TF IDF (stop words, bigrams) + Logistic Regression (balanced)")
print("Feature size of models 1 and 2:", train_vectors.shape[1], "| feature size of model 3:", tfidf_train.shape[1])
print("Share of non zero cells in the TF IDF training matrix:", round(tfidf_train.nnz / (tfidf_train.shape[0] * tfidf_train.shape[1]) * 100, 3), "%")

predictions = {
    "1) CBOW mean + Random Forest": forest.predict(test_vectors),
    "2) CBOW mean + Logistic Regression": embedding_logistic.predict(test_vectors),
    "3) TF IDF + Logistic Regression": tfidf_logistic.predict(tfidf_test),
}
names = list(predictions)

heading(7, "EVALUATE AND COMPARE")
table = pd.DataFrame({name: spam_scores(test_labels, predictions[name]) for name in names}).T
table_print = table.copy()
for column in ["Accuracy", "Spam precision", "Spam recall", "Spam F1"]:
    table_print[column] = table_print[column].round(3)
table_print["False alarms"] = table_print["False alarms"].astype(int)
table_print["Missed spam"] = table_print["Missed spam"].astype(int)
print(table_print.to_string())
for name in (names[1], names[2]):
    print("\nConfusion matrix of model " + name + " (rows actual, columns predicted)")
    print(matrix_table(test_labels, predictions[name]))
print("\nModels 2 and 3 use the same classifier, Logistic Regression, on the same split.")
print("Spam recall changed from", round(table.loc[names[1], "Spam recall"], 3), "to", round(table.loc[names[2], "Spam recall"], 3))
print("False alarms changed from", int(table.loc[names[1], "False alarms"]), "to", int(table.loc[names[2], "False alarms"]))
print("Spam F1 changed from", round(table.loc[names[1], "Spam F1"], 3), "to", round(table.loc[names[2], "Spam F1"], 3))

heading(8, "MISTAKES OF MODEL 1")
results = pd.DataFrame({"text": test_text, "true": test_labels, "predicted": predictions[names[0]]})
missed_spam = results[(results["true"] == "spam") & (results["predicted"] == "ham")]
false_alarms = results[(results["true"] == "ham") & (results["predicted"] == "spam")]
print("Missed spam:", len(missed_spam), "| False alarms:", len(false_alarms))
print("\nUp to five missed spam messages:")
for text in missed_spam["text"].head(5):
    print("  -", text, "| known tokens:", sum(token in cbow_vectors for token in tokenize(text)), "of", len(tokenize(text)))
print("\nUp to five false alarms:")
for text in false_alarms["text"].head(5):
    print("  -", text, "| known tokens:", sum(token in cbow_vectors for token in tokenize(text)), "of", len(tokenize(text)))

heading(9, "WHAT AVERAGING LOSES")
message_a = "call me to win a free prize"
message_b = "prize free a win to me call"
tokens_a = tokenize(message_a)
tokens_b = tokenize(message_b)
mean_a = average_vector(tokens_a, cbow_vectors)
mean_b = average_vector(tokens_b, cbow_vectors)
print("Message A:", message_a)
print("Message B:", message_b)
print("Known tokens in A:", [token for token in tokens_a if token in cbow_vectors])
print("Known tokens in B:", [token for token in tokens_b if token in cbow_vectors])
print("Mean vector A:", mean_a.round(3))
print("Mean vector B:", mean_b.round(3))
print("np.allclose(mean A, mean B):", bool(np.allclose(mean_a, mean_b)))
print("Model 1 prediction for A:", forest.predict([mean_a])[0], "| for B:", forest.predict([mean_b])[0])
print("Model 2 prediction for A:", embedding_logistic.predict([mean_a])[0], "| for B:", embedding_logistic.predict([mean_b])[0])

heading(10, "NEW MESSAGES WITH MODEL 1")
spam_column = list(forest.classes_).index("spam")
for label, message in NEW_MESSAGES.items():
    tokens = tokenize(message)
    vector = average_vector(tokens, cbow_vectors).reshape(1, -1)
    predicted = forest.predict(vector)[0]
    spam_probability = forest.predict_proba(vector)[0][spam_column]
    known = sum(token in cbow_vectors for token in tokens)
    print(label.ljust(7), "|", predicted.ljust(4), "| spam probability:", round(float(spam_probability), 2), "| known tokens:", str(known) + "/" + str(len(tokens)), "|", message)
