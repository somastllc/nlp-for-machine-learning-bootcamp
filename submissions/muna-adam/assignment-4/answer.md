# Assignment 4 – Classical Classification

## Part A – Research

### 1. Supervised Text Classification

Supervised text classification is a machine learning technique that trains a model using labeled text data to predict categories for new messages.

There are three types:

- **Binary Classification:** Classifies text into two categories. Example: SMS messages classified as Spam or Ham.
- **Multiclass Classification:** Classifies text into one of three or more categories. Example: News classified as Sports, Politics, or Business.
- **Multilabel Classification:** Allows one text to have multiple labels. Example: A movie review classified as both Action and Comedy.

### 2. Train/Test Split and Stratification

A train/test split divides data into two parts. The training set teaches the model, while the testing set evaluates its performance on unseen data. An 80/20 split uses 80% for training and 20% for testing.

**Stratification** maintains approximately the same class proportions in both sets.

Duplicates should be removed before splitting because identical messages in training and testing can cause data leakage and produce misleading results.

The test set must not influence model selection because it should remain unseen until final evaluation.

### 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic algorithm that classifies text using word frequencies and Bayes' theorem.

It calculates the probability that a message belongs to each class and selects the most likely one.

Its "naive" assumption is that words are conditionally independent given the class. Although this assumption is not always true, the algorithm works well because word frequencies provide useful information for text classification.

It is commonly used for spam detection and document classification.

### 4. Logistic Regression

Logistic Regression is a supervised algorithm that predicts the probability of a text belonging to a particular class.

It uses numerical text features from techniques such as CountVectorizer or TF-IDF.

**Feature weights** indicate how words influence predictions:

- Positive weights increase the probability of the positive class.
- Negative weights decrease that probability.
- Weights near zero have little influence.

The `coef_` attribute can be used to identify the words with the largest positive and negative weights and understand what the model has learned.

### 5. Evaluation Metrics

A confusion matrix measures correct and incorrect predictions.

| Term | Meaning |
|---|---|
| TP | Spam correctly predicted as spam |
| TN | Ham correctly predicted as ham |
| FP | Ham incorrectly predicted as spam |
| FN | Spam incorrectly predicted as ham |

The main evaluation metrics are:

- **Accuracy:** Overall proportion of correct predictions.

  Accuracy = (TP + TN) / Total

- **Precision:** How many predicted spam messages are actually spam.

  Precision = TP / (TP + FP)

- **Recall:** How many actual spam messages are detected.

  Recall = TP / (TP + FN)

- **F1-Score:** Harmonic mean of precision and recall.

  F1 = 2 × (Precision × Recall) / (Precision + Recall)

Accuracy can be misleading on imbalanced datasets because a model may predict only the majority class and still achieve high accuracy while missing most minority-class examples.

### 6. Methods for Handling Class Imbalance

Class imbalance occurs when one category has significantly more examples than another.

Common solutions include:

1. **Class Weights:** Give more importance to the minority class. This can improve recall but may increase false positives.
2. **Oversampling:** Increase minority-class examples. It can improve learning but may cause overfitting.
3. **Undersampling:** Reduce majority-class examples. It balances the data but may remove useful information.
4. **Changing the Decision Threshold:** Lower the threshold to detect more positive examples. This may increase recall but reduce precision.

The best method depends on the dataset and the cost of classification errors.

### 7. Case Study: SMS Spam Detection

**Research paper:** Contributions to the Study of SMS Spam Filtering: New Collection and Results.

**Authors:** Almeida, Gómez Hidalgo, and Yamakami (2011).

**Objective:** The study investigated machine learning methods for identifying spam and legitimate SMS messages.

**Dataset:** The researchers introduced a collection of 5,574 SMS messages, including 4,827 Ham messages and 747 Spam messages.

**Features:** The study used text-based features, including word tokens and sequences of words, to identify patterns in messages.

**Models compared:** Naive Bayes, Support Vector Machine (SVM), K-Nearest Neighbors, and decision tree-based methods.

**Results:** SVM achieved approximately 97.64% accuracy, while boosted Naive Bayes achieved approximately 97.50% accuracy in the reported experiments.

**Conclusion:** The study demonstrated that classical machine learning algorithms can effectively detect SMS spam. It also showed the importance of text features and reliable model evaluation.



## Part B– Practical – SMS Spam Classification

### Task 1: Explore the Dataset

The original SMS dataset contained 5,582 rows and two columns: `label` and `text`. It contained 20 missing text values and 411 duplicate non-missing messages. The labels included inconsistent formats such as `Ham`, `HAM`, and `Spam `.

### Task 2: Clean and Split the Dataset

I normalized the labels, removed missing messages, and deleted duplicate messages. The cleaned dataset contained 5,151 messages: 4,498 ham and 653 spam. I split the data into 4,120 training samples and 1,031 testing samples using an 80/20 split, `random_state=7`, and stratification.

### Task 3: Build Five Classification Pipelines

I created and trained five machine learning pipelines using CountVectorizer, TF-IDF, Multinomial Naive Bayes, and Logistic Regression. Two models used balanced class weights, and the fifth model also removed English stop words. All five models were trained and tested using the same data split.

### Task 4: Compare the Models

The models were evaluated using accuracy, spam precision, spam recall, and spam F1-score.

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Model 1: CountVectorizer + MultinomialNB | 98.35% | 97.50% | 89.31% | 93.23% |
| Model 2: TF-IDF + MultinomialNB | 95.34% | 100.00% | 63.36% | 77.57% |
| Model 3: TF-IDF + Logistic Regression | 96.99% | 99.02% | 77.10% | 86.70% |
| Model 4: Balanced Logistic Regression | 98.16% | 93.75% | 91.60% | 92.66% |
| Model 5: TF-IDF + Stop Words + Balanced Logistic Regression | 97.77% | 92.19% | 90.08% | 91.12% |

Model 1 achieved the highest accuracy at 98.35%. Model 4 achieved the highest spam recall at 91.60%, meaning it detected the largest proportion of spam messages.

### Task 5: Confusion Matrices

I generated confusion matrices for Models 3 and 4 to examine their classification results. Model 3 had 101 true positives, 1 false positive, 30 false negatives, and 899 true negatives. Model 4 had 120 true positives, 8 false positives, 11 false negatives, and 892 true negatives.

### Task 6: Calculate Metrics by Hand

For Model 4, I calculated precision, recall, and F1-score manually using the confusion matrix.

- **Precision:** 120 / (120 + 8) = 0.9375 (93.75%)
- **Recall:** 120 / (120 + 11) = 0.9160 (91.60%)
- **F1-score:** 2 × (0.9375 × 0.9160) / (0.9375 + 0.9160) = 0.9266 (92.66%)

These calculations match the evaluation results produced by the classification report.

### Task 7: Class Imbalance

I compared Model 3 with Model 4 to understand the effect of `class_weight="balanced"`. Model 4 detected 19 additional spam messages but caused 7 additional false alarms compared with Model 3. This shows that balanced class weighting improved spam detection while increasing the number of legitimate messages incorrectly classified as spam.

### Task 8: Interpret Learned Feature Weights

I extracted the top 10 spam-related and ham-related words from Model 4 using Logistic Regression coefficients. Spam-related words included `call`, `txt`, `free`, `claim`, and `mobile`, while ham-related words included `me`, `my`, `ok`, `come`, and `can`. These words show which features influenced the model's predictions.

### Task 9: Analyze Classification Errors

I examined five missed spam messages and five false alarms from Model 4. Some missed spam messages contained unusual promotional or dating-related content, while some false alarms were ordinary messages containing words such as `call` and `mobile`. This demonstrates that a model can sometimes confuse legitimate messages with spam.

### Task 10: Test Five New SMS Messages

I tested five new SMS messages using Model 4 and obtained the following results:

| Message | Prediction | Spam Probability |
|---|---|---:|
| Meeting at the library | Ham | 3.94% |
| Sending class notes | Ham | 16.51% |
| Congratulations and free gift | Spam | 81.15% |
| Limited offer and prize draw | Spam | 80.02% |
| Calling after homework | Ham | 15.83% |

The model classified three messages as ham and two as spam. The predictions matched the intended categories of all five test messages.

### Model Selection for a Phone Spam Filter

I would choose Model 4: TF-IDF + Balanced Logistic Regression for a phone spam filter. It achieved the highest spam recall of 91.60% and detected 120 spam messages, compared with 117 detected by Model 1. Although Model 4 caused 8 false alarms compared with only 3 for Model 1, I believe missing spam messages is worse for this application because unwanted or potentially harmful messages may reach the user's inbox. Therefore, I prefer Model 4 because it detects more spam and misses fewer spam messages.