import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# STEP 1: LOAD CLEANED DATASET

print("=" * 50)
print("STEP 1: LOADING CLEANED DATASET")
print("=" * 50)

df = pd.read_csv("dataset/clean_sms_spam_practice.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 messages:")
print(df.head())

# STEP 2: SEPARATE FEATURES AND LABELS

print("\n" + "=" * 50)
print("STEP 2: SEPARATING FEATURES AND LABELS")
print("=" * 50)


X = df["text"]


y = df["label"]

print("Features (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

print("\nNumber of messages:", len(X))
print("Number of labels:", len(y))

# STEP 3: TRAIN TEST SPLIT

print("\n" + "=" * 50)
print("STEP 3: TRAIN TEST SPLIT")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

print("\nTraining spam percentage:",
      round((y_train == "spam").mean() * 100, 2), "%")

print("Testing spam percentage:",
      round((y_test == "spam").mean() * 100, 2), "%")


# STEP 4: BUILD FIVE CLASSIFICATION PIPELINES

print("\n" + "=" * 50)
print("STEP 4: BUILDING FIVE CLASSIFICATION MODELS")
print("=" * 50)

models = {

    "Model 1: CountVectorizer + MultinomialNB":
        Pipeline([
            ("vectorizer", CountVectorizer()),
            ("classifier", MultinomialNB())
        ]),

    "Model 2: TF-IDF + MultinomialNB":
        Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("classifier", MultinomialNB())
        ]),

    "Model 3: TF-IDF + Logistic Regression":
        Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=1000))
        ]),

    "Model 4: TF-IDF + Balanced Logistic Regression":
        Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            ))
        ]),

    "Model 5: TF-IDF + Stop Words + Balanced Logistic Regression":
        Pipeline([
            ("vectorizer", TfidfVectorizer(stop_words="english")),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            ))
        ])
}

# TRAIN ALL FIVE MODELS

print("\nTRAINING FIVE MODELS")

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

  

# STEP 5: EVALUATE FIVE MODELS

print("\n" + "=" * 50)
print("STEP 5: EVALUATING FIVE MODELS")
print("=" * 50)

predictions = {}
results = []

for name, model in models.items():

    # Predict test messages
    y_pred = model.predict(X_test)

    # Save predictions for later analysis
    predictions[name] = y_pred

    # Generate classification report
    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    print("\n", name)
    print(report)

    # Collect metrics for comparison
    report_dict = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": report_dict["accuracy"],
        "Spam Precision": report_dict["spam"]["precision"],
        "Spam Recall": report_dict["spam"]["recall"],
        "Spam F1": report_dict["spam"]["f1-score"]
    })

# MODEL COMPARISON TABLE

print("\n" + "=" * 50)
print("MODEL COMPARISON TABLE")
print("=" * 50)

results_df = pd.DataFrame(results)

print(results_df.round(4).to_string(index=False))

# STEP 6: CONFUSION MATRICES

print("\n" + "=" * 50)
print("STEP 6: CONFUSION MATRICES")
print("=" * 50)

# Model 3
cm3 = confusion_matrix(
    y_test,
    predictions["Model 3: TF-IDF + Logistic Regression"],
    labels=["ham", "spam"]
)

print("\nModel 3 Confusion Matrix:")
print(cm3)

# Model 4
cm4 = confusion_matrix(
    y_test,
    predictions["Model 4: TF-IDF + Balanced Logistic Regression"],
    labels=["ham", "spam"]
)

print("\nModel 4 Confusion Matrix:")
print(cm4)

# EXTRACT CONFUSION MATRIX VALUES

tn3, fp3, fn3, tp3 = cm3.ravel()

tn4, fp4, fn4, tp4 = cm4.ravel()

print("\nMODEL 3 RESULTS")
print("TP:", tp3)
print("FP:", fp3)
print("FN:", fn3)
print("TN:", tn3)

print("\nMODEL 4 RESULTS")
print("TP:", tp4)
print("FP:", fp4)
print("FN:", fn4)
print("TN:", tn4)

# CALCULATION FOR MODEL 4

print("\nMODEL 4: CALCULATIONS")

precision = tp4 / (tp4 + fp4)

recall = tp4 / (tp4 + fn4)

f1 = 2 * (precision * recall) / (precision + recall)

print("Precision =", tp4, "/", tp4 + fp4, "=", round(precision, 4))

print("Recall =", tp4, "/", tp4 + fn4, "=", round(recall, 4))

print("F1-score =", round(f1, 4))

# COMPARE MODEL 3 AND MODEL 4

print("\n" + "=" * 50)
print("STEP 9: CLASS IMBALANCE (MODEL 3 VS MODEL 4)")
print("=" * 50)

extra_spam_caught = tp4 - tp3

extra_false_alarms = fp4 - fp3

print("Extra spam messages caught:", extra_spam_caught)

print("Extra false alarms:", extra_false_alarms)

# ERROR ANALYSIS FOR MODEL 4

print("\n" + "=" * 50)
print("ERROR ANALYSIS - MODEL 4")
print("=" * 50)

error_df = pd.DataFrame({
    "text": X_test,
    "actual": y_test,
    "predicted": predictions[
        "Model 4: TF-IDF + Balanced Logistic Regression"
    ]
})

# Missed spam messages
missed_spam = error_df[
    (error_df["actual"] == "spam") &
    (error_df["predicted"] == "ham")
]

print("\n5 MISSED SPAM MESSAGES:")
print(missed_spam["text"].head(5).to_string(index=False))

# False alarms
false_alarms = error_df[
    (error_df["actual"] == "ham") &
    (error_df["predicted"] == "spam")
]

print("\n5 FALSE ALARMS:")
print(false_alarms["text"].head(5).to_string(index=False))

print("\nSTEP 7A: MODEL INTERPRETATION")

model4 = models["Model 4: TF-IDF + Balanced Logistic Regression"]

vectorizer = model4.named_steps["vectorizer"]
classifier = model4.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()

# Positive weights are associated with spam
spam_weights = (
    classifier.coef_[0]
    if classifier.classes_[1] == "spam"
    else -classifier.coef_[0]
)

# Get the 10 strongest spam-related words
top_spam_indices = spam_weights.argsort()[-10:][::-1]

# Get the 10 strongest ham-related words
top_ham_indices = spam_weights.argsort()[:10]

print("\nTop 10 Spam-related words:")
for index in top_spam_indices:
    print(feature_names[index], spam_weights[index])

print("\nTop 10 Ham-related words:")
for index in top_ham_indices:
    print(feature_names[index], spam_weights[index])


print("\nSTEP 7B: TESTING NEW SMS MESSAGES")

new_messages = [
    "Hey, are we still meeting at the library after school?",
    "I will send you the class notes tonight.",
    "Congratulations! You have won a free gift!",
    "Limited offer! Get a free entry in our prize draw today.",
    "Can you call me when you finish your homework?"
]

new_predictions = model4.predict(new_messages)
new_probabilities = model4.predict_proba(new_messages)

spam_index = list(classifier.classes_).index("spam")

for message, prediction, probabilities in zip(
    new_messages, new_predictions, new_probabilities
):
    spam_probability = probabilities[spam_index]

    print("\nMessage:", message)
    print("Prediction:", prediction)
    print(
        "Spam probability:",
        round(spam_probability * 100, 2),
        "%"
    )