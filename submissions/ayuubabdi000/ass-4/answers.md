
# Supervised Text Classification

### 1. Types of Supervised Text Classification

Supervised text classification is a machine learning technique that trains a model using labeled text data to predict the correct category of new text.

- **Binary Classification:** Assigns text to one of two classes. For example, classifying emails as spam or not spam.
- **Multiclass Classification:** Assigns text to one of three or more classes. For example, classifying news articles as sports, politics, or business.
- **Multilabel Classification:** Assigns multiple labels to one text. For example, tagging a customer review as both positive and about product quality.

### 2. Train/Test Split, Stratification, and Data Leakage

A train/test split divides a dataset into training data (used to teach the model) and testing data (used to evaluate its performance on unseen data).

Stratification ensures that both sets maintain approximately the same class proportions as the original dataset.

Duplicates must be removed before splitting to prevent identical or very similar examples from appearing in both sets, which causes data leakage and misleadingly high accuracy.

The test set must never influence model choices because it must remain unseen until final evaluation to provide an honest measure of how well the model generalizes to new data.

### 3. Multinomial Naive Bayes

Multinomial Naive Bayes classifies text by calculating the probability of each class based on how frequently words appear in that class.

The naive assumption is that words are conditionally independent of each other given the class.

It still works well for text because word frequencies often provide strong clues about a document's category, even when the independence assumption is not fully true.

It is also fast, simple, and effective for high-dimensional text data.

### 4. Logistic Regression and Feature Weights

Logistic Regression classifies text by converting words into numerical features (such as TF-IDF) and calculating the probability that the text belongs to a particular class.

Feature weights show how strongly each word influences the prediction:

- **Positive weights:** Support a class.
- **Negative weights:** Support the opposite class.
- **Large positive or negative weights:** Indicate words that strongly influence the model's decisions.

By inspecting the highest positive and negative weights, we can understand which words the model learned to associate with each class.

### 5. Classification Evaluation Metrics

- **Accuracy:** Measures the proportion of all predictions that are correct.

  Formula: (TP + TN) / (TP + TN + FP + FN)

- **Precision:** Measures how many predicted positives are actually positive.

  Formula: TP / (TP + FP)

- **Recall:** Measures how many actual positives are correctly identified.

  Formula: TP / (TP + FN)

- **F1-score:** Is the harmonic mean of precision and recall.

  Formula: 2 × (Precision × Recall) / (Precision + Recall)

Accuracy can be misleading on imbalanced datasets because a model can achieve high accuracy by predicting only the majority class while failing to identify the minority class.

### 6. Methods for Handling Class Imbalance

Researchers use different methods to handle class imbalance:

1. **Class Weights:** Give more importance to the minority class during training. This helps the model identify minority-class examples but may increase false positives.

2. **Oversampling:** Increases the number of minority-class examples. It helps the model learn minority patterns but may cause overfitting.

3. **Undersampling:** Reduces the number of majority-class examples. It balances the dataset but may remove useful information.

4. **Changing the Decision Threshold:** Changes the probability threshold used to classify examples. Lowering the threshold can increase recall but may reduce precision.

### 7. Case Study: SMS Spam Detection (2026)

Researchers compared six machine learning models using the UCI SMS Spam Collection dataset (5,574 messages: 4,827 legitimate and 747 spam).

- **Features:** TF-IDF, Bag of Words, word bigrams, character 3-grams and others.
- **Models:** Naive Bayes, SVM, Random Forest, KNN and Logistic Regression.
- **Best model:** Character 3-grams + Logistic Regression.

**Results:**

| Metric | Score |
|---|---:|
| Accuracy | 98.55% |
| Precision | 98.55% |
| Recall | 90.50% |
| F1-score | 94.32% |

**Conclusion:** Character-level features combined with Logistic Regression achieved the best performance in the experiment.
