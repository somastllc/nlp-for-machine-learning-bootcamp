
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


DATA_PATH = "dataset/clean_sms_spam.csv"

TEST_SIZE = 0.2
RANDOM_STATE = 7


# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)
df["label"] = df["label"].replace({"ham.": "ham"})

print("\n" + "=" * 60)
print("1. DATASET INFORMATION")
print("=" * 60)

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())

print("\nLabel counts:")
print(df["label"].value_counts())

print(
    "\nSpam percentage:",
    round((df["label"] == "spam").mean() * 100, 2),
    "%"
)

# 2. TRAIN / TEST SPLIT
#======================

X = df["text"].astype(str)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n" + "=" * 40)
print("2. TRAIN / TEST SPLIT")
print("=" * 40)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print(
    "Training spam share:",
    round((y_train == "spam").mean() * 100, 2),
    "%"
)

print(
    "Testing spam share:",
    round((y_test == "spam").mean() * 100, 2),
    "%"
)


# ==========================================
# 3. CREATE FIVE MODELS
# ==========================================

models = {

    "Model 1 - Count + NB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("model", MultinomialNB())
    ]),

    "Model 2 - TFIDF + NB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", MultinomialNB())
    ]),

    "Model 3 - TFIDF + Logistic": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Model 4 - Balanced Logistic": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Model 5 - Stopwords + Balanced": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])
}


# ==========================================
# 4. TRAIN AND EVALUATE MODELS
# ==========================================

results = {}
predictions = {}

print("\n" + "=" * 40)
print("3. CLASSIFICATION REPORTS")
print("=" * 40)

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    print("\n", name)
    print(classification_report(y_test, y_pred, zero_division=0))

    results[name] = {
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


# ==========================================
# 5. MODEL COMPARISON TABLE
# ==========================================

comparison = pd.DataFrame(results).T

print("\n" + "=" * 60)
print("4. MODEL COMPARISON")
print("=" * 60)

print(comparison.round(3))


# ==========================================
# 6. CONFUSION MATRICES
# Models 3 and 4
# ==========================================

model3_name = "Model 3 - TFIDF + Logistic"
model4_name = "Model 4 - Balanced Logistic"

def get_counts(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=["ham", "spam"]
    ).ravel()

    return tn, fp, fn, tp


# Model 3
tn3, fp3, fn3, tp3 = get_counts(
    y_test, predictions[model3_name]
)

print("\n" + "=" * 60)
print("5. CONFUSION MATRIX - MODEL 3")
print("=" * 60)

print(confusion_matrix(
    y_test,
    predictions[model3_name],
    labels=["ham", "spam"]
))

print("TN:", tn3)
print("FP:", fp3)
print("FN:", fn3)
print("TP:", tp3)


# Model 4
tn4, fp4, fn4, tp4 = get_counts(
    y_test, predictions[model4_name]
)

print("\n" + "=" * 60)
print("6. CONFUSION MATRIX - MODEL 4")
print("=" * 60)

print(confusion_matrix(
    y_test,
    predictions[model4_name],
    labels=["ham", "spam"]
))

print("TN:", tn4)
print("FP:", fp4)
print("FN:", fn4)
print("TP:", tp4)


# ==========================================
# 7. MANUAL METRICS - MODEL 4
# ==========================================

precision = tp4 / (tp4 + fp4) if (tp4 + fp4) else 0

recall = tp4 / (tp4 + fn4) if (tp4 + fn4) else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)

print("\n" + "=" * 60)
print("7. MANUAL CALCULATIONS - MODEL 4")
print("=" * 60)

print("Precision = TP / (TP + FP)")
print(f"Precision = {tp4} / ({tp4} + {fp4}) = {precision:.4f}")

print("\nRecall = TP / (TP + FN)")
print(f"Recall = {tp4} / ({tp4} + {fn4}) = {recall:.4f}")

print("\nF1 = 2 * (Precision * Recall) / (Precision + Recall)")
print("F1 =", round(f1, 4))

print("\nCompare with sklearn:")

print("Precision:", precision_score(
    y_test, predictions[model4_name],
    pos_label="spam", zero_division=0
))

print("Recall:", recall_score(
    y_test, predictions[model4_name],
    pos_label="spam", zero_division=0
))

print("F1:", f1_score(
    y_test, predictions[model4_name],
    pos_label="spam", zero_division=0
))


# ==========================================
# 8. COMPARE MODEL 3 AND MODEL 4
# ==========================================

print("\n" + "=" * 60)
print("8. MODEL 3 VS MODEL 4")
print("=" * 60)

print("Additional spam caught:", fn3 - fn4)
print("Additional false alarms:", fp4 - fp3)

print("Model 3 missed spam:", fn3)
print("Model 4 missed spam:", fn4)

print("Model 3 false alarms:", fp3)
print("Model 4 false alarms:", fp4)


# ==========================================
# 9. FEATURE WEIGHTS - MODEL 4
# ==========================================

balanced_model = models[model4_name]

feature_names = balanced_model.named_steps[
    "vectorizer"
].get_feature_names_out()

weights = balanced_model.named_steps[
    "model"
].coef_[0]

feature_table = pd.DataFrame({
    "word": feature_names,
    "weight": weights
})

print("\n" + "=" * 60)
print("9. FEATURE WEIGHTS - MODEL 4")
print("=" * 60)

print("\nTop 10 spam words:")
print(
    feature_table.nlargest(10, "weight").to_string(index=False)
)

print("\nTop 10 ham words:")
print(
    feature_table.nsmallest(10, "weight").to_string(index=False)
)


# ==========================================
# 10. ERROR ANALYSIS
# ==========================================

error_data = pd.DataFrame({
    "text": X_test,
    "actual": y_test,
    "predicted": predictions[model4_name]
})

missed_spam = error_data[
    (error_data["actual"] == "spam") &
    (error_data["predicted"] == "ham")
]

false_alarms = error_data[
    (error_data["actual"] == "ham") &
    (error_data["predicted"] == "spam")
]

print("\n" + "=" * 60)
print("10. ERROR ANALYSIS")
print("=" * 60)

print("\nFive missed spam messages:")

for message in missed_spam["text"].head(5):
    print("-", message)

print("\nFive false alarms:")

for message in false_alarms["text"].head(5):
    print("-", message)


# ==========================================
# 11. TEST FIVE NEW MESSAGES
# ==========================================

new_messages = [

    "Congratulations! You won a free prize. Call now!",

    "URGENT! Claim your cash reward today.",

    "You have been selected for a free gift. Reply now.",

    "Hi, are we meeting at the library today?",

    "Please send me the notes after class."

]

spam_index = list(balanced_model.classes_).index("spam")

print("\n" + "=" * 60)
print("11. NEW MESSAGE PREDICTIONS")
print("=" * 60)

for message in new_messages:

    prediction = balanced_model.predict([message])[0]

    probability = balanced_model.predict_proba(
        [message]
    )[0][spam_index]

    print("\nMessage:", message)
    print("Prediction:", prediction)
    print("Spam probability:", round(probability, 3))

