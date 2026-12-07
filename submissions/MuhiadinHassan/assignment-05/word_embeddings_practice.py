"""Train Word2Vec embeddings and compare SMS classification models."""

import re
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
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


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


DATA_PATH = Path(__file__).resolve().parent / "dataset" / "clean_sms_spam.csv"
RANDOM_STATE = 7
POSITIVE_LABEL = "spam"


def heading(title):
    print("\n" + "=" * 82)
    print(title)
    print("=" * 82)


class WordVectors:
    """Small keyed-vector interface for the trained input embedding table."""

    def __init__(self, words, vectors):
        self.index_to_key = words
        self.key_to_index = {word: index for index, word in enumerate(words)}
        self.vectors = vectors
        self.vector_size = vectors.shape[1]

    def __contains__(self, word):
        return word in self.key_to_index

    def __len__(self):
        return len(self.index_to_key)

    def __getitem__(self, word):
        return self.vectors[self.key_to_index[word]]

    def similarity(self, first, second):
        vector_a, vector_b = self[first], self[second]
        denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
        return float(np.dot(vector_a, vector_b) / denominator) if denominator else 0.0

    def most_similar(self, word, topn=5):
        vector = self[word]
        norms = np.linalg.norm(self.vectors, axis=1)
        denominator = norms * np.linalg.norm(vector)
        similarities = np.divide(
            self.vectors @ vector,
            denominator,
            out=np.zeros_like(norms),
            where=denominator != 0,
        )
        similarities[self.key_to_index[word]] = -np.inf
        indices = np.argsort(similarities)[-topn:][::-1]
        return [(self.index_to_key[i], float(similarities[i])) for i in indices]


class Word2VecNS:
    """Word2Vec CBOW/skip-gram with negative sampling, trained in NumPy batches."""

    def __init__(self, sentences, vector_size=50, window=3, min_count=2,
                 epochs=20, workers=1, seed=7, sg=0, negative=5):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.workers = workers
        self.seed = seed
        self.sg = sg
        self.negative = negative
        self._fit(sentences)

    def _fit(self, sentences):
        from collections import Counter

        frequencies = Counter(token for sentence in sentences for token in sentence)
        self.words = sorted(
            (word for word, count in frequencies.items() if count >= self.min_count),
            key=lambda word: (-frequencies[word], word),
        )
        self.word_to_index = {word: index for index, word in enumerate(self.words)}
        encoded = [
            [self.word_to_index[token] for token in sentence if token in self.word_to_index]
            for sentence in sentences
        ]
        frequencies_array = np.asarray([frequencies[word] for word in self.words], dtype=np.float64)
        self.negative_probabilities = frequencies_array ** 0.75
        self.negative_probabilities /= self.negative_probabilities.sum()
        rng = np.random.default_rng(self.seed)
        scale = 0.5 / max(1, self.vector_size)
        self.input_vectors = rng.uniform(
            -scale, scale, size=(len(self.words), self.vector_size)
        ).astype(np.float32)
        self.output_vectors = np.zeros_like(self.input_vectors)
        contexts, centers = [], []
        pairs_in, pairs_out = [], []
        for sentence in encoded:
            for position, center in enumerate(sentence):
                left = max(0, position - self.window)
                right = min(len(sentence), position + self.window + 1)
                context = sentence[left:position] + sentence[position + 1:right]
                if not context:
                    continue
                contexts.append(context)
                centers.append(center)
                for context_word in context:
                    pairs_in.append(center)
                    pairs_out.append(context_word)
        self.contexts = contexts
        self.centers = np.asarray(centers, dtype=np.int32)
        self.pair_inputs = np.asarray(pairs_in, dtype=np.int32)
        self.pair_outputs = np.asarray(pairs_out, dtype=np.int32)
        self._train(rng)
        self.wv = WordVectors(self.words, self.input_vectors)

    def _sample_targets(self, positives, rng):
        negatives = rng.choice(
            len(self.words), size=(len(positives), self.negative),
            p=self.negative_probabilities,
        )
        matches = negatives == positives[:, None]
        while matches.any():
            negatives[matches] = rng.choice(
                len(self.words), size=int(matches.sum()), p=self.negative_probabilities
            )
            matches = negatives == positives[:, None]
        return np.column_stack((positives, negatives)).astype(np.int32)

    @staticmethod
    def _sigmoid(values):
        return 1.0 / (1.0 + np.exp(-np.clip(values, -15, 15)))

    def _train(self, rng):
        batch_size = 1024
        if self.sg:
            examples = list(zip(self.pair_inputs.tolist(), self.pair_outputs.tolist()))
        else:
            examples = list(zip(self.contexts, self.centers.tolist()))
        total_steps = max(1, self.epochs * int(np.ceil(len(examples) / batch_size)))
        step = 0
        for epoch in range(self.epochs):
            rng.shuffle(examples)
            for start in range(0, len(examples), batch_size):
                batch = examples[start:start + batch_size]
                step += 1
                progress = step / total_steps
                learning_rate = max(0.0005, 0.025 * (1.0 - progress))
                if self.sg:
                    input_ids = np.fromiter((item[0] for item in batch), dtype=np.int32)
                    positives = np.fromiter((item[1] for item in batch), dtype=np.int32)
                    hidden = self.input_vectors[input_ids]
                    targets = self._sample_targets(positives, rng)
                    output = self.output_vectors[targets]
                    scores = np.einsum("bkd,bd->bk", output, hidden)
                    labels = np.zeros_like(scores)
                    labels[:, 0] = 1.0
                    grad = labels - self._sigmoid(scores)
                    grad_hidden = np.einsum("bk,bkd->bd", grad, output)
                    grad_output = grad[:, :, None] * hidden[:, None, :]
                    np.add.at(self.output_vectors, targets.ravel(),
                              learning_rate * grad_output.reshape(-1, self.vector_size))
                    np.add.at(self.input_vectors, input_ids,
                              learning_rate * grad_hidden)
                else:
                    context_lists = [item[0] for item in batch]
                    positives = np.fromiter((item[1] for item in batch), dtype=np.int32)
                    width = 2 * self.window
                    context_ids = np.zeros((len(batch), width), dtype=np.int32)
                    mask = np.zeros((len(batch), width), dtype=np.float32)
                    for index, words in enumerate(context_lists):
                        context_ids[index, :len(words)] = words
                        mask[index, :len(words)] = 1.0
                    lengths = mask.sum(axis=1)
                    hidden = (self.input_vectors[context_ids] * mask[:, :, None]).sum(axis=1)
                    hidden /= lengths[:, None]
                    targets = self._sample_targets(positives, rng)
                    output = self.output_vectors[targets]
                    scores = np.einsum("bkd,bd->bk", output, hidden)
                    labels = np.zeros_like(scores)
                    labels[:, 0] = 1.0
                    grad = labels - self._sigmoid(scores)
                    grad_hidden = np.einsum("bk,bkd->bd", grad, output)
                    grad_output = grad[:, :, None] * hidden[:, None, :]
                    np.add.at(self.output_vectors, targets.ravel(),
                              learning_rate * grad_output.reshape(-1, self.vector_size))
                    context_updates = (
                        learning_rate * grad_hidden[:, None, :] /
                        lengths[:, None, None] * mask[:, :, None]
                    )
                    np.add.at(self.input_vectors, context_ids.ravel(),
                              context_updates.reshape(-1, self.vector_size))


def tokenize(message):
    """Lowercase/tokenize with NLTK, retaining word-like tokens and numbers."""
    # preserve_line=True uses NLTK's word tokenizer without requiring an
    # externally downloaded Punkt sentence-boundary model for each SMS.
    tokens = word_tokenize(str(message).lower(), preserve_line=True)
    return [token for token in tokens if re.match(r"\w", token, flags=re.UNICODE)]


def mean_vector(tokens, keyed_vectors):
    known = [keyed_vectors[token] for token in tokens if token in keyed_vectors]
    if known:
        return np.mean(known, axis=0)
    return np.zeros(keyed_vectors.vector_size, dtype=np.float32)


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "spam_precision": precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "spam_recall": recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "spam_f1": f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
    }


if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Missing {DATA_PATH}. Run the course SMS cleaning script first."
    )
with DATA_PATH.open("r", encoding="utf-8-sig", newline="") as input_file:
    rows = [row for row in csv.DictReader(input_file) if row.get("text") and row.get("label")]
if not rows or not {"text", "label"}.issubset(rows[0]):
    raise ValueError("Clean CSV must have columns 'text' and 'label'.")
texts = [row["text"] for row in rows]
labels = np.asarray([row["label"].strip().lower() for row in rows])


heading("1. EXPLORE CLEAN DATA AND MAKE STRATIFIED SPLIT")
print("Clean messages:", len(texts))
print("Label counts:", dict(Counter(str(label) for label in labels)))
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=labels,
)
for name, labels in [("Train", y_train), ("Test", y_test)]:
    print(f"{name} messages: {len(labels)}")
    print(f"{name} spam share: {(labels == POSITIVE_LABEL).mean():.4%}")


heading("2. TOKENIZE AND PREPROCESS AN EXAMPLE")
example = "Claim your FREE prize now!"
print("Before:", example)
print("After:", tokenize(example))
print("Rules: lowercase text, use NLTK word_tokenize, and keep tokens beginning with a word character.")
train_tokens = [tokenize(text) for text in X_train]
test_tokens = [tokenize(text) for text in X_test]


heading("3. TRAIN CBOW AND SKIP-GRAM WORD2VEC MODELS")
print("Parameters: vector_size=50, window=3, min_count=2, epochs=20, workers=1, seed=7, negative_samples=5")
common_parameters = {
    "sentences": train_tokens,
    "vector_size": 50,
    "window": 3,
    "min_count": 2,
    "epochs": 20,
    "workers": 1,
    "seed": RANDOM_STATE,
}
models = {
    "CBOW": Word2VecNS(**common_parameters, sg=0),
    "Skip-gram": Word2VecNS(**common_parameters, sg=1),
}
inspection_word = "free"
for name, model in models.items():
    keyed = model.wv
    print(f"{name} vocabulary size:", len(keyed))
    if inspection_word in keyed:
        print(f"{name} '{inspection_word}' first five coordinates:", keyed[inspection_word][:5].round(5).tolist())
    else:
        print(f"{inspection_word!r} is not in the {name} vocabulary.")


heading("4. INSPECT NEIGHBORS AND WORD COSINE SIMILARITIES")
for name, model in models.items():
    keyed = model.wv
    if inspection_word in keyed:
        print(f"{name} five nearest to {inspection_word}:", keyed.most_similar(inspection_word, topn=5))
    for first, second in [("free", "win"), ("good", "great")]:
        if first in keyed and second in keyed:
            print(f"{name} cosine({first}, {second}) = {keyed.similarity(first, second):.6f}")

cbow_vectors = models["CBOW"].wv
hand_pair = ("free", "win")
if all(word in cbow_vectors for word in hand_pair):
    vector_a, vector_b = (cbow_vectors[word] for word in hand_pair)
    dot = float(np.dot(vector_a, vector_b))
    norm_a = float(np.linalg.norm(vector_a))
    norm_b = float(np.linalg.norm(vector_b))
    hand_cosine = dot / (norm_a * norm_b)
    model_cosine = float(cbow_vectors.similarity(*hand_pair))
    print(f"Hand cosine for {hand_pair}: dot={dot:.8f}; |a|={norm_a:.8f}; |b|={norm_b:.8f}; cosine={hand_cosine:.8f}")
    print(f"CBOW similarity() check: {model_cosine:.8f}; matches={np.isclose(hand_cosine, model_cosine)}")


heading("5. AVERAGE CBOW WORD VECTORS INTO MESSAGE VECTORS")
train_vectors = np.vstack([mean_vector(tokens, cbow_vectors) for tokens in train_tokens])
test_vectors = np.vstack([mean_vector(tokens, cbow_vectors) for tokens in test_tokens])
print("Training vector matrix shape:", train_vectors.shape)
print("Test vector matrix shape:", test_vectors.shape)
zero_test_count = sum(not any(token in cbow_vectors for token in tokens) for tokens in test_tokens)
print("Test messages represented by zero vectors (no known tokens):", zero_test_count)


heading("6. TRAIN THREE CLASSIFIERS")
models_for_classification = {
    "Mean CBOW + Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "Mean CBOW + Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    ),
}
for name, classifier in models_for_classification.items():
    classifier.fit(train_vectors, y_train)
    print(name, "trained.")

tfidf_vectorizer = TfidfVectorizer(
    stop_words="english", ngram_range=(1, 2)
)
tfidf_train = tfidf_vectorizer.fit_transform(X_train)
tfidf_test = tfidf_vectorizer.transform(X_test)
tfidf_classifier = LogisticRegression(
    max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
)
tfidf_classifier.fit(tfidf_train, y_train)
models_for_classification["TF-IDF + Logistic Regression"] = tfidf_classifier
print("TF-IDF feature matrix shapes:", tfidf_train.shape, tfidf_test.shape)


heading("7. EVALUATE AND COMPARE REPRESENTATIONS")
predictions = {
    "Mean CBOW + Random Forest": models_for_classification["Mean CBOW + Random Forest"].predict(test_vectors),
    "Mean CBOW + Logistic Regression": models_for_classification["Mean CBOW + Logistic Regression"].predict(test_vectors),
    "TF-IDF + Logistic Regression": tfidf_classifier.predict(tfidf_test),
}
comparison = {}
print(f"{'Model':38} {'Accuracy':>10} {'Spam P':>9} {'Spam R':>9} {'Spam F1':>9} {'False alarms':>13}")
for name, pred in predictions.items():
    values = scores(y_test, pred)
    matrix = confusion_matrix(y_test, pred, labels=["spam", "ham"])
    false_alarms = int(matrix[1, 0])
    comparison[name] = {**values, "false_alarms": false_alarms}
    print(f"{name:38} {values['accuracy']:10.4f} {values['spam_precision']:9.4f} {values['spam_recall']:9.4f} {values['spam_f1']:9.4f} {false_alarms:13d}")

for name in ["Mean CBOW + Logistic Regression", "TF-IDF + Logistic Regression"]:
    matrix = confusion_matrix(y_test, predictions[name], labels=["ham", "spam"])
    print(f"\n{name} confusion matrix (rows=true [ham, spam], columns=predicted [ham, spam]):")
    print(matrix)


heading("8. ERROR ANALYSIS FOR MEAN CBOW + RANDOM FOREST")
rf_predictions = predictions["Mean CBOW + Random Forest"]
missed_spam = [(text, pred) for text, true, pred in zip(X_test, y_test, rf_predictions) if true == "spam" and pred == "ham"]
false_alarms = [(text, pred) for text, true, pred in zip(X_test, y_test, rf_predictions) if true == "ham" and pred == "spam"]
print("Missed spam messages (up to five):")
for text, _ in missed_spam[:5]:
    print(" -", text)
print("False alarms (up to five):")
for text, _ in false_alarms[:5]:
    print(" -", text)
print(f"Total missed spam: {len(missed_spam)}; total false alarms: {len(false_alarms)}")


heading("9. TEST WHAT AVERAGING DOES TO WORD ORDER")
message_a = "free cash win"
message_b = "win free cash"
vector_a = mean_vector(tokenize(message_a), cbow_vectors)
vector_b = mean_vector(tokenize(message_b), cbow_vectors)
print("Message A:", message_a)
print("Mean vector A (first five coordinates):", vector_a[:5].round(6).tolist())
print("Message B:", message_b)
print("Mean vector B (first five coordinates):", vector_b[:5].round(6).tolist())
print("Full vectors match with np.allclose:", bool(np.allclose(vector_a, vector_b)))


heading("10. PREDICT FIVE NEW MESSAGES WITH MEAN CBOW + RANDOM FOREST")
new_examples = [
    ("Congratulations! You won a free cash prize. Reply CLAIM now.", "spam"),
    ("URGENT: verify your account details using this link to avoid closure.", "spam"),
    ("Hi, are we still meeting for lunch at noon?", "ham"),
    ("Your appointment is confirmed for tomorrow morning.", "ham"),
    ("Can you call me when you get home? Thanks.", "ham"),
]
new_vectors = np.vstack([mean_vector(tokenize(message), cbow_vectors) for message, _ in new_examples])
new_predictions = models_for_classification["Mean CBOW + Random Forest"].predict(new_vectors)
for (message, intended), prediction in zip(new_examples, new_predictions):
    print(f"Expected={intended}; predicted={prediction}; message={message}")
