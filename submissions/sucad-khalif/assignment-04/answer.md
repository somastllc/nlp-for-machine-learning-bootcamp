

### 1. Supervised Text Classification

Supervised text classification is a Machine Learning technique that learns from labeled text data to predict categories for new text.

- **Binary classification:** Two classes. Example: SMS spam or ham.
- **Multiclass classification:** More than two classes, but each text belongs to one class. Example: classifying news as sports, politics or business.
- **Multilabel classification:** One text can belong to multiple classes. Example: an article labeled as technology and education.

### 2. Train/Test Split and Stratification

Train/test split divides data into training data (80%) and testing data (20%). The model learns from training data and is evaluated using test data.

Stratification preserves the class proportions in both sets. Duplicates must be removed before splitting to prevent data leakage. The test set must not influence model choices because it should provide an unbiased final evaluation.

### 3. Multinomial Naive Bayes

Multinomial Naive Bayes classifies text using word frequencies and probability. Its naive assumption is that words are conditionally independent given the class. It works well for text because word frequencies often provide useful information for predicting categories.

### 4. Logistic Regression

Logistic Regression uses text features to calculate the probability of each class and predict a category.

Feature weights show how words influence predictions:

- Positive weights indicate words associated with spam.
- Negative weights indicate words associated with ham.

The weights help us understand what the model has learned.

### 5. Precision, Recall, F1 and Accuracy

- **Precision:** TP / (TP + FP) — How many predicted spam messages are actually spam?
- **Recall:** TP / (TP + FN) — How many actual spam messages were detected?
- **F1-score:** Harmonic mean of precision and recall.
- **Accuracy:** (TP + TN) / (TP + TN + FP + FN) — Overall correct predictions.

Accuracy can be misleading on imbalanced data because a model may predict mostly the majority class and still achieve high accuracy while missing many minority-class examples.

### 6. Methods for Handling Class Imbalance

Class imbalance occurs when one class has many more examples than another. Common methods include:

1. **Class Weights:** Gives more importance to the minority class. It improves minority-class detection but may increase false positives.
2. **Oversampling:** Adds more minority-class examples. It improves learning but may cause overfitting.
3. **Undersampling:** Reduces majority-class examples. It balances data but may remove useful information.
4. **Decision Threshold:** Changes the probability threshold for classification. A lower threshold can increase recall but may reduce precision.

### 7. Case Study: SMS Spam Detection

A research study titled *Revisiting SMS Spam Detection: The Impact of Feature Representation on Classical Machine Learning Models* used the SMS Spam Collection dataset containing 5,574 messages (747 spam and 4,827 ham).

- **Features:** Word frequency, TF-IDF and character-level n-grams.
- **Models:** Six classifiers, including Logistic Regression, Naive Bayes and Support Vector Machine.
- **Evaluation:** 10-fold cross-validation across 42 configurations.
- **Results:** Character-level 3-grams with Logistic Regression achieved 98.55% accuracy, 90.50% spam recall and 94.32% F1-score.

**Reference:**

Şahin, M. S., Şahin, D. Ö., & Salah, A. F. (2026).
Revisiting SMS spam detection: The impact of feature representation on classical machine learning models.
Electronics, 15(4), 894.
https://doi.org/10.3390/electronics15040894