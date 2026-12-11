import re

import pandas as pd
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = "dataset/sms_spam_clean.csv"
RANDOM_STATE = 42


# load the cleaned dataset
df = pd.read_csv(DATA_PATH)

print("\ninitial snapshot")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("missing text:", df.isnull().sum(), "| Duplicates:", df.duplicated().sum())
print("Median words per message:", df["text"].str.split().str.len().median())
print("Label values:", df["label"].value_counts())
print("spam share:", round((df["label"] == "spam").mean() * 100, 3), "%")
print("Example spam:", df.loc[df["label"] == "spam", "text"].sample(1).values[0])
print("Example ham:", df.loc[df["label"] == "ham", "text"].sample(1).values[0])


# Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.3, random_state=RANDOM_STATE, stratify=df["label"]
)

print("\nStratified train/test split")
print("Training messages:", len(X_train), "| spam share:", round((y_train == "spam").mean() * 100, 1), "%")
print("Test messages:", len(X_test), "| spam share:", round((y_test == "spam").mean() * 100, 1), "%")

# Pipelines: TF-IDF + classifier
logistic_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
])
naive_bayes_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
    ("model", MultinomialNB()),
])
logistic_model.fit(X_train, y_train)
naive_bayes_model.fit(X_train, y_train)

print("\nTF-IDF + classifier pipelines")
print("Pipeline steps:",[name for name, _ in logistic_model.steps])
print("Vocabulary size learned from training data:", len(logistic_model.named_steps["tfidf"].vocabulary_))

# Logistic Regression results
logistic_predictions = logistic_model.predict(X_test)

print("\nLogistic Regression results")
print("Accuracy:", round(accuracy_score(y_test, logistic_predictions), 3))
print("Precision:", round(precision_score(y_test, logistic_predictions, pos_label="spam"), 3), " (positive = spam)")
print("Recall:", round(recall_score(y_test, logistic_predictions, pos_label="spam"), 3), " (positive = spam)")
print("F1-Score:", round(f1_score(y_test, logistic_predictions, pos_label="spam"), 3), " (positive = spam)")
print(pd.DataFrame(
    confusion_matrix(y_test, logistic_predictions, labels=["spam", "ham"]),
    index=["Actual: spam", "Actual: ham"],
    columns=["Pred: spam", "Pred: ham"],
))

# Naive Bayes results
naive_bayes_predictions = naive_bayes_model.predict(X_test)

print("\nNaive Bayes results")
print("Accuracy:", round(accuracy_score(y_test, naive_bayes_predictions), 3))
print("Precision:", round(precision_score(y_test, naive_bayes_predictions, pos_label="spam"), 3), " (positive = spam)")
print("Recall:", round(recall_score(y_test, naive_bayes_predictions, pos_label="spam"), 3), " (positive = spam)")
print("F1-Score:", round(f1_score(y_test, naive_bayes_predictions, pos_label="spam"), 3), " (positive = spam)")
print(pd.DataFrame(
    confusion_matrix(y_test, naive_bayes_predictions, labels=["spam", "ham"]),
    index=["Actual: spam", "Actual: ham"],
    columns=["Pred: spam", "Pred: ham"],
))

# Handling class imbalance: class_weight="balanced"
balanced_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
])
balanced_model.fit(X_train, y_train)
balanced_predictions = balanced_model.predict(X_test)

print("\nBalanced Logistic Regression results")
print("Accuracy:", round(accuracy_score(y_test, balanced_predictions), 3))
print("Precision:", round(precision_score(y_test, balanced_predictions, pos_label="spam"), 3), " (positive = spam)")
print("Recall:", round(recall_score(y_test, balanced_predictions, pos_label="spam"), 3), " (positive = spam)")
print("F1-Score:", round(f1_score(y_test, balanced_predictions, pos_label="spam"), 3), " (positive = spam)")
print(pd.DataFrame(
    confusion_matrix(y_test, balanced_predictions, labels=["spam", "ham"]),
    index=["Actual: spam", "Actual: ham"],
    columns=["Pred: spam", "Pred: ham"],
))

# Does preprocessing help? (Lesson 2 in action)
lemmatizer = WordNetLemmatizer()

def clean_letters_only(text):
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return " ".join(lemmatizer.lemmatize(token) for token in word_tokenize(text))


def clean_with_markers(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"\d{5,}", " phonenumber ", text)
    text = re.sub(r"£\s?\d+|\d+p\b", " money ", text)
    return " ".join(lemmatizer.lemmatize(token) for token in word_tokenize(text))


example = "Call 08712345678 to claim your £1000 prize! www.win.com"

print("\nDoes preprocessing help?")
print("Original:", example)
print("Letters only:", clean_letters_only(example))
print("With markers:", clean_with_markers(example))


for name, train_text, test_text in [
    ("Raw text    ", X_train, X_test),
    ("Letters only", X_train.apply(clean_letters_only), X_test.apply(clean_letters_only)),
    ("Markers     ", X_train.apply(clean_with_markers), X_test.apply(clean_with_markers)),
]:
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    model.fit(train_text, y_train)
    predictions = model.predict(test_text)
    print(" ", name,
          "| Precision:", round(precision_score(y_test, predictions, pos_label="spam"), 3),
          "| Recall:", round(recall_score(y_test, predictions, pos_label="spam"), 3),
          "| F1:", round(f1_score(y_test, predictions, pos_label="spam"), 3))


# What the model learned
feature_names = balanced_model.named_steps["tfidf"].get_feature_names_out()
weights = balanced_model.named_steps["model"].coef_[0]
order = weights.argsort()

print("\n WHAT THE MODEL LEARNED (balanced Logistic Regression)")
print("Top 10 spam words:", feature_names[order[-10:][::-1]].tolist())
print("Top 10 ham words: ", feature_names[order[:10]].tolist())

# Error analysis: read the mistakes

results = pd.DataFrame({"text": X_test, "true": y_test, "predicted": balanced_predictions})
missed_spam = results[(results["true"] == "spam") & (results["predicted"] == "ham")]
false_alarms = results[(results["true"] == "ham") & (results["predicted"] == "spam")]

print("\nERROR ANALYSIS (balanced Logistic Regression) ")
print("Missed spam:", len(missed_spam), "| False alarms:", len(false_alarms))
print("Three missed spam messages:")
for text in missed_spam["text"].head(3):
    print("  -", text)
print("Three false alarms:")
for text in false_alarms["text"].head(3):
    print("  -", text)

# Single-message check and new messages
i = 64
one_message = X_test.iloc[i]

print("\n 10) SINGLE-MESSAGE CHECK ")
print("Message:", one_message)
print("Actual label:", y_test.iloc[i])
print("Logistic Regression:", logistic_model.predict([one_message])[0])
print("Naive Bayes:", naive_bayes_model.predict([one_message])[0])
print("Balanced LR:", balanced_model.predict([one_message])[0])

new_messages = [
    "URGENT! You have won a free reward, claim now",
    "Are we still meeting for lunch tomorrow?",
    "Call this number to get your prize today",
]

print("\nNEW MESSAGES (balanced Logistic Regression) ")
for message in new_messages:
    label = balanced_model.predict([message])[0]
    spam_probability = balanced_model.predict_proba([message])[0][1]
    print(" ", label, "| spam probability:", round(spam_probability, 2), "|", message)