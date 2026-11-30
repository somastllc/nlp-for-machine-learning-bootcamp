
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay



import pandas as pd
from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("dataset/clean_sms_spam_practice.csv")

# Separate features and target
X = df["text"]
y = df["label"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

# Display dataset sizes
print("TRAINING AND TESTING SIZES:")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Display label distribution
print("\nTRAINING LABEL DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING LABEL DISTRIBUTION:")
print(y_test.value_counts())

# Display spam percentages
train_spam_percentage = (y_train == "spam").mean() * 100
test_spam_percentage = (y_test == "spam").mean() * 100

print("\nSPAM PERCENTAGES:")
print(f"Training: {train_spam_percentage:.2f}%")
print(f"Testing: {test_spam_percentage:.2f}%")




# MODEL 1: CountVectorizer + MultinomialNB
model1 = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

# MODEL 2: TfidfVectorizer + MultinomialNB
model2 = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# MODEL 3: TfidfVectorizer + LogisticRegression
model3 = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# MODEL 4: Balanced LogisticRegression
model4 = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# MODEL 5: Balanced LogisticRegression with stop words
model5 = Pipeline([
    ("vectorizer", TfidfVectorizer(stop_words="english")),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Store all models
models = {
    "Count + NB": model1,
    "TF-IDF + NB": model2,
    "TF-IDF + LR": model3,
    "Balanced LR": model4,
    "Balanced LR + Stopwords": model5
}

# Train all models
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name} trained successfully!")




# TASK 4: MODEL EVALUATION

print("\nMODEL COMPARISON")

results = []

for name, model in models.items():

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label="spam")
    recall = recall_score(y_test, y_pred, pos_label="spam")
    f1 = f1_score(y_test, y_pred, pos_label="spam")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Spam Precision": precision,
        "Spam Recall": recall,
        "Spam F1": f1
    })

# Display comparison table
results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

# Find model with highest spam recall
best_model = results_df.loc[
    results_df["Spam Recall"].idxmax()
]

print("\nBEST MODEL FOR SPAM RECALL:")
print(best_model)




# TASK 5: CONFUSION MATRICES

for name in ["TF-IDF + LR", "Balanced LR"]:

    model = models[name]
    y_pred = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["ham", "spam"]
    )

    tn, fp, fn, tp = cm.ravel()

    print(f"\nCONFUSION MATRIX: {name}")
    print(cm)

    print("True Negative (TN):", tn)
    print("False Positive (FP):", fp)
    print("False Negative (FN):", fn)
    print("True Positive (TP):", tp)



# TASK 6: MANUAL METRICS CALCULATION

TP = 119
FP = 10
FN = 9
TN = 890

# Manual calculations
manual_precision = TP / (TP + FP)
manual_recall = TP / (TP + FN)

manual_f1 = (
    2 * manual_precision * manual_recall
    / (manual_precision + manual_recall)
)

print("\nTASK 6: MANUAL METRICS")
print(f"Precision: {manual_precision:.5f}")
print(f"Recall: {manual_recall:.5f}")
print(f"F1-score: {manual_f1:.5f}")

# Verify using sklearn
print("\nSKLEARN VERIFICATION:")
print(f"Precision: {precision_score(y_test, models['Balanced LR'].predict(X_test), pos_label='spam'):.5f}")
print(f"Recall: {recall_score(y_test, models['Balanced LR'].predict(X_test), pos_label='spam'):.5f}")
print(f"F1-score: {f1_score(y_test, models['Balanced LR'].predict(X_test), pos_label='spam'):.5f}")




# TASK 8: FEATURE WEIGHTS

# Get the trained Balanced LR model
balanced_model = models["Balanced LR"]

# Get words from TF-IDF vectorizer
vectorizer = balanced_model.named_steps["vectorizer"]
classifier = balanced_model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
coefficients = classifier.coef_[0]

# Create a DataFrame
feature_weights = pd.DataFrame({
    "Word": feature_names,
    "Weight": coefficients
})

# 10 strongest positive weights (Spam)
top_spam_words = feature_weights.sort_values(
    by="Weight", ascending=False
).head(10)

# 10 strongest negative weights (Ham)
top_ham_words = feature_weights.sort_values(
    by="Weight", ascending=True
).head(10)

print("\nTOP 10 SPAM WORDS:")
print(top_spam_words.to_string(index=False))

print("\nTOP 10 HAM WORDS:")
print(top_ham_words.to_string(index=False))



# TASK 9: ERROR ANALYSIS

# Use Balanced LR
balanced_model = models["Balanced LR"]

# Predictions on test data
y_pred = balanced_model.predict(X_test)

# Create error analysis DataFrame
error_df = pd.DataFrame({
    "Message": X_test,
    "Actual": y_test,
    "Predicted": y_pred
})

# Missed spam: actual spam, predicted ham
missed_spam = error_df[
    (error_df["Actual"] == "spam") &
    (error_df["Predicted"] == "ham")
]

# False alarms: actual ham, predicted spam
false_alarms = error_df[
    (error_df["Actual"] == "ham") &
    (error_df["Predicted"] == "spam")
]

print("\n5 MISSED SPAM MESSAGES:")
print(missed_spam["Message"].head(5).to_string(index=False))

print("\n5 FALSE ALARMS:")
print(false_alarms["Message"].head(5).to_string(index=False))



# TASK 10: PREDICT NEW MESSAGES

new_messages = [
    "Congratulations! You have won a free prize. Call now to claim.",
    "Hey, are you coming to class tomorrow?",
    "URGENT! You have won 1000 dollars. Reply WIN now.",
    "I will meet you at the university after lunch.",
    "Your account has been selected for a free gift. Click here."
]

# Use Balanced LR
balanced_model = models["Balanced LR"]

# Predict labels
predictions = balanced_model.predict(new_messages)

# Predict spam probabilities
probabilities = balanced_model.predict_proba(new_messages)

# Find spam class position
spam_index = list(balanced_model.classes_).index("spam")

print("\nTASK 10: NEW MESSAGE PREDICTIONS")

for message, prediction, probability in zip(
    new_messages,
    predictions,
    probabilities
):
    spam_probability = probability[spam_index]

    print("\nMessage:", message)
    print("Predicted label:", prediction)
    print(f"Spam probability: {spam_probability:.4f}")
