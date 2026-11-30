import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7



# SMS Classical Classification Practice
# Trains and evaluates five text classification pipelines.
# Run after data_processing_practice.py

import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7

# --------------------------------
# 1) Load the clean dataset
# --------------------------------
df = pd.read_csv(DATA_PATH)

print("\n=== 1) LOAD THE CLEAN DATASET ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 1), "%")

# --------------------------------
# 2) Stratified train/test split
# 80% training, 20% test.
# stratify keeps the same spam share in both parts.
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

print("\n=== 2) STRATIFIED TRAIN/TEST SPLIT ===")
print(
    "Training messages:", len(X_train),
    "| spam share:", round((y_train == "spam").mean() * 100, 1), "%"
)
print(
    "Test messages:", len(X_test),
    "| spam share:", round((y_test == "spam").mean() * 100, 1), "%"
)

# --------------------------------
# 3) Build five classification pipelines
# Each pipeline uses the same training and test split.
# --------------------------------
models = {
    "Model 1 - Count + Naive Bayes": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("model", MultinomialNB())
    ]),

    "Model 2 - TF-IDF + Naive Bayes": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", MultinomialNB())
    ]),

    "Model 3 - TF-IDF + Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Model 4 - Balanced Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Model 5 - TF-IDF + Stop Words + Balanced LR": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])
}

# --------------------------------
# 4) Train models and print classification reports
# --------------------------------
predictions = {}
comparison = {}

for name, model in models.items():

    print(f"\n=== {name} ===")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    print(classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        zero_division=0
    ))

    comparison[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Spam Precision": precision_score(
            y_test, y_pred, pos_label="spam", zero_division=0
        ),
        "Spam Recall": recall_score(
            y_test, y_pred, pos_label="spam", zero_division=0
        ),
        "Spam F1": f1_score(
            y_test, y_pred, pos_label="spam", zero_division=0
        )
    }

# --------------------------------
# 5) Model comparison table
# --------------------------------
comparison_df = pd.DataFrame(comparison).T

print("\n=== 5) MODEL COMPARISON ===")
print(comparison_df.round(3))

print("\nBest spam recall:")
print(comparison_df["Spam Recall"].idxmax())

print("\nNaive Bayes comparison:")
print(comparison_df.loc[
    ["Model 1 - Count + Naive Bayes",
     "Model 2 - TF-IDF + Naive Bayes"],
    ["Accuracy", "Spam Precision", "Spam Recall", "Spam F1"]
].round(3))

# --------------------------------
# 6) Confusion matrices for Model 3 and Model 4
# Rows = actual, columns = predicted.
# Labels order: spam first, ham second.
# --------------------------------
model3_name = "Model 3 - TF-IDF + Logistic Regression"
model4_name = "Model 4 - Balanced Logistic Regression"

cm3 = confusion_matrix(
    y_test, predictions[model3_name], labels=["spam", "ham"]
)

cm4 = confusion_matrix(
    y_test, predictions[model4_name], labels=["spam", "ham"]
)

print("\n=== 6) MODEL 3 CONFUSION MATRIX ===")
print(pd.DataFrame(
    cm3,
    index=["Actual: spam", "Actual: ham"],
    columns=["Pred: spam", "Pred: ham"]
))

print("\n=== 7) MODEL 4 CONFUSION MATRIX ===")
print(pd.DataFrame(
    cm4,
    index=["Actual: spam", "Actual: ham"],
    columns=["Pred: spam", "Pred: ham"]
))

# Extract TP, FP, FN and TN from Model 4.
TP = cm4[0, 0]
FN = cm4[0, 1]
FP = cm4[1, 0]
TN = cm4[1, 1]

print("\n=== 8) MODEL 4 CONFUSION MATRIX VALUES ===")
print("TP:", TP)
print("FP:", FP)
print("FN:", FN)
print("TN:", TN)

# --------------------------------
# 9) Metrics by hand using Model 4
# --------------------------------
precision_hand = TP / (TP + FP) if (TP + FP) else 0
recall_hand = TP / (TP + FN) if (TP + FN) else 0
f1_hand = (
    2 * precision_hand * recall_hand / (precision_hand + recall_hand)
    if (precision_hand + recall_hand) else 0
)

print("\n=== 9) METRICS BY HAND ===")
print("Precision:", TP, "/", TP + FP, "=", round(precision_hand, 3))
print("Recall:", TP, "/", TP + FN, "=", round(recall_hand, 3))
print("F1:", round(f1_hand, 3))

# --------------------------------
# 10) Class imbalance comparison
# Compare Model 3 and Model 4.
# --------------------------------
cm3_TP = cm3[0, 0]
cm3_FP = cm3[1, 0]

cm4_TP = cm4[0, 0]
cm4_FP = cm4[1, 0]

print("\n=== 10) CLASS IMBALANCE COMPARISON ===")
print("Additional spam messages caught:", cm4_TP - cm3_TP)
print("Additional false alarms:", cm4_FP - cm3_FP)

# --------------------------------
# 11) What the model learned
# Positive weights push toward spam.
# Negative weights push toward ham.
# --------------------------------
vectorizer = models[model4_name].named_steps["vectorizer"]
classifier = models[model4_name].named_steps["model"]

feature_names = vectorizer.get_feature_names_out()
weights = classifier.coef_[0]

order = weights.argsort()

print("\n=== 11) WHAT THE MODEL LEARNED ===")
print("Top 10 spam words:")
print(feature_names[order[-10:][::-1]].tolist())

print("\nTop 10 ham words:")
print(feature_names[order[:10]].tolist())

# --------------------------------
# 12) Error analysis
# Find missed spam and false alarms.
# --------------------------------
results = pd.DataFrame({
    "text": X_test,
    "true": y_test,
    "predicted": predictions[model4_name]
})

missed_spam = results[
    (results["true"] == "spam") &
    (results["predicted"] == "ham")
]

false_alarms = results[
    (results["true"] == "ham") &
    (results["predicted"] == "spam")
]

print("\n=== 12) ERROR ANALYSIS ===")
print("Missed spam:", len(missed_spam))
print("False alarms:", len(false_alarms))

print("\nFive missed spam messages:")
for text in missed_spam["text"].head(5):
    print("-", text)

print("\nFive false alarms:")
for text in false_alarms["text"].head(5):
    print("-", text)

# --------------------------------
# 13) New messages
# Test five new messages using Model 4.
# Probability is the model's estimated spam probability.
# --------------------------------
new_messages = [
    "URGENT! You have won a free prize. Claim now!",
    "Congratulations! You have been selected to receive cash.",
    "Win a free mobile phone today. Call now!",
    "Hi, are you coming to class tomorrow?",
    "I will meet you at the library after lunch."
]

print("\n=== 13) NEW MESSAGE PREDICTIONS ===")

for message in new_messages:

    prediction = models[model4_name].predict([message])[0]

    probabilities = models[model4_name].predict_proba([message])[0]
    spam_index = list(models[model4_name].named_steps["model"].classes_).index("spam")
    spam_probability = probabilities[spam_index]

    print(
        prediction,
        "| Spam probability:", round(spam_probability, 3),
        "|", message
    )
