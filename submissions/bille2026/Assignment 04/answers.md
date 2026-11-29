# Assignment 4 – Classical Classification

# Part A – Research

## 1. Supervised Text Classification

Supervised text classification is a machine learning task in which a model learns to assign predefined categories (labels) to text documents using labeled training examples. The model studies patterns in previously classified text and uses what it learns to predict the categories of new, unseen messages.

There are three main types of text classification:

**1. Binary Classification**

Binary classification assigns text to one of two possible categories.

Example: An email filtering system classifies emails as Spam or Not Spam.

**2. Multiclass Classification**

Multiclass classification assigns each text document to exactly one category from three or more possible categories.

Example: A news classification system categorizes articles into Sports, Politics, Technology, or Business.

**3. Multilabel Classification**

Multilabel classification allows one text document to belong to multiple categories simultaneously.

Example: A movie review may be classified as Comedy, Romance, and Action at the same time.

## 2. Train/Test Split and Stratification

A train/test split is a method of dividing a dataset into two separate parts. The training set is used to teach the machine learning model, while the test set is used to evaluate its performance on previously unseen data. For example, an 80/20 split uses 80% of the data for training and 20% for testing.

Stratification ensures that the proportions of each class remain approximately the same in both sets. This is particularly important when working with imbalanced datasets, where one class contains significantly more examples than another.

Duplicates should be removed before splitting because identical messages may appear in both the training and testing sets. This can cause data leakage and produce misleading evaluation results.

The test set should never influence model selection or parameter tuning because it must represent an independent evaluation of the final model. Using test results to make repeated decisions can lead to overfitting to the test data and unreliable performance estimates.

## 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic machine learning algorithm commonly used for text classification. It uses Bayes' theorem to calculate the probability that a document belongs to a particular class based on the words it contains.

The algorithm learns word frequencies from labeled training data. When a new message is received, it calculates the probability of the message belonging to each class, such as Spam or Ham, and predicts the class with the highest probability.

The term "naive" refers to its conditional independence assumption. It assumes that the features (words) are independent of one another given the class label. In real language, words are often related, so this assumption is not always true.

Despite this simplification, Multinomial Naive Bayes works well for text classification because it is computationally efficient, handles high-dimensional word-frequency data effectively, and performs well on tasks such as spam detection.

## 4. Logistic Regression

Logistic Regression is a supervised machine learning algorithm used for classification. In binary text classification, it learns a relationship between text features and class labels, then uses the logistic (sigmoid) function to estimate the probability that a message belongs to a particular class.

Each feature, such as a word, receives a weight. A positive weight increases the model's predicted score for the positive class, while a negative weight decreases it. The size of a weight indicates the strength and direction of its contribution to the model's decision, assuming other features remain constant.

Feature weights can be inspected to understand what the model has learned. For example, strongly positive weights may identify words associated with spam, while strongly negative weights may identify words associated with normal messages. This provides a useful way to interpret the model, although weights should be considered in the context of the complete feature set.

## 5. Precision, Recall, F1-score and Accuracy

A confusion matrix compares the actual class labels with the predictions made by a classification model. It contains four values:

- **True Positive (TP):** A spam message correctly classified as spam.
- **True Negative (TN):** A normal message correctly classified as normal.
- **False Positive (FP):** A normal message incorrectly classified as spam.
- **False Negative (FN):** A spam message incorrectly classified as normal.

The four main evaluation metrics are:

**Accuracy:** Measures the proportion of all predictions that are correct.

Accuracy = (TP + TN) / (TP + TN + FP + FN)

**Precision:** Measures how many predicted positive cases are actually positive.

Precision = TP / (TP + FP)

**Recall:** Measures how many actual positive cases the model correctly identifies.

Recall = TP / (TP + FN)

**F1-score:** Is the harmonic mean of precision and recall.

F1 = 2 × (Precision × Recall) / (Precision + Recall)

Accuracy can be misleading when a dataset is imbalanced. For example, if 99% of messages are normal and only 1% are spam, a model that predicts every message as normal can achieve 99% accuracy while failing to detect any spam. Therefore, precision, recall, and F1-score are important for evaluating classification models on imbalanced datasets.

## 6. Methods for Handling Class Imbalance

Class imbalance occurs when one class contains significantly more examples than another. It can cause a machine learning model to favor the majority class and perform poorly on the minority class.

There are several methods for handling this problem:

**1. Class Weights**

This method assigns higher importance to minority-class examples during training. For example, `class_weight="balanced"` in Logistic Regression automatically adjusts the weights based on class frequencies.

It can improve minority-class recall, but may also increase false positives.

**2. Resampling**

Resampling changes the number of examples in different classes.

- Oversampling increases the number of minority-class examples.
- Undersampling reduces the number of majority-class examples.

Oversampling can cause overfitting when examples are simply duplicated, whereas undersampling may remove useful information.

**3. Changing the Decision Threshold**

A classification model's decision threshold can be adjusted to control how easily a message is classified as spam.

A lower threshold may improve recall but increase false positives. A higher threshold may improve precision but cause more spam messages to be missed.

The appropriate method depends on the dataset and the cost of different classification errors. Threshold selection should use validation data rather than the final test set.

## 7. Case Study: SMS Spam Detection

Almeida, Hidalgo, and Silva (2013) conducted a study titled "Towards SMS Spam Filtering: Results under a New Dataset." The purpose was to investigate machine learning techniques for identifying spam messages.

**Dataset**

The researchers used the SMS Spam Collection, which contained 5,574 messages:

- Ham: 4,827 messages (86.60%).
- Spam: 747 messages (13.40%).

**Features**

They converted SMS messages into text tokens using two different tokenization methods. They also investigated important words and their information gain. They avoided techniques such as stop-word removal and stemming because these methods could negatively affect spam-filtering performance.

**Models**

The researchers compared several algorithms, including:

- Multinomial Naive Bayes
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- Multilayer Perceptron

**Results**

The researchers reported the following results for selected models:

| Model | Spam detected | Ham incorrectly blocked | Accuracy |
|---|---:|---:|---:|
| Logistic Regression | 95.48% | 2.09% | 97.59% |
| Linear SVM | 83.10% | 0.18% | 97.64% |
| Boosted Naive Bayes | 84.48% | 0.53% | 97.50% |

Logistic Regression detected more spam messages, but it incorrectly blocked more legitimate messages. Linear SVM detected less spam but had a much lower false-positive rate.

The researchers concluded that SVM provided a better overall balance between detecting spam and protecting legitimate messages.

**Conclusion**

This study demonstrates that accuracy alone is not enough to evaluate a spam classifier. Precision, recall, and false-positive rates are also important when choosing a model for real-world use.

## References

1. Almeida, T., Hidalgo, J. M., & Silva, T. (2013). Towards SMS Spam Filtering: Results under a New Dataset. *International Journal of Information Security Science, 2*(1), 1–18. https://dergipark.org.tr/en/pub/ijiss/article/167834

2. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. https://nlp.stanford.edu/IR-book/

3. Scikit-learn Developers. (2026). *Naive Bayes*. https://scikit-learn.org/stable/modules/naive_bayes.html

4. Scikit-learn Developers. (2026). *Logistic Regression*. https://scikit-learn.org/stable/modules/linear_model.html

5. Scikit-learn Developers. (2026). *Common Pitfalls and Recommended Practices*. https://scikit-learn.org/stable/common_pitfalls.html

6. Scikit-learn Developers. (2026). *Metrics and Scoring: Quantifying the Quality of Predictions*. https://scikit-learn.org/stable/modules/model_evaluation.html

7. Kuhn, M., & Johnson, K. (2013). *Applied Predictive Modeling*. Springer.


# Practical

## Task 1 – Dataset Exploration

The original dataset contained 5,582 rows and two columns: `label` and `text`. There were 20 missing text values and 411 duplicate messages before cleaning. The original labels were inconsistent, including variations such as `HAM`, `Ham`, and `ham.`. After normalizing the labels, the dataset contained 4,815 ham messages and 747 spam messages before removing missing values and duplicates.

## Task 2 – Data Cleaning

I normalized all labels to lowercase, removed leading and trailing spaces and periods, removed missing or empty messages, and removed duplicate messages. There were no conflicting labels for identical messages. The cleaned dataset contained 5,140 messages: 4,498 ham and 642 spam, with a spam proportion of 12.49%.

## Task 3 – Train/Test Split

I divided the cleaned dataset into 80% training data and 20% testing data using `test_size=0.2`, `random_state=7`, and `stratify=y`. The training set contained 4,112 messages, while the testing set contained 1,028 messages. The spam proportions were 12.50% in training and 12.45% in testing, showing that stratification preserved the class distribution.

## Task 4 – Model Comparison

The following table presents the evaluation results for the five classification models.

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Count + NB | 98.54% | 97.48% | 90.63% | 93.93% |
| TF-IDF + NB | 95.62% | 100.00% | 64.84% | 78.67% |
| TF-IDF + LR | 96.50% | 98.94% | 72.66% | 83.78% |
| Balanced LR | 98.15% | 92.25% | 92.97% | 92.61% |
| Balanced LR + Stopwords | 98.05% | 92.19% | 92.19% | 92.19% |

Count + NB achieved the highest accuracy and F1-score. Balanced LR achieved the highest spam recall. CountVectorizer performed better than TF-IDF with Multinomial Naive Bayes on this dataset because it achieved substantially higher spam recall.

## Task 5 – Confusion Matrices

The confusion matrices for Model 3 and Model 4 were:

**Model 3 – TF-IDF + Logistic Regression**

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 899 (TN) | 1 (FP) |
| Actual Spam | 35 (FN) | 93 (TP) |

**Model 4 – Balanced Logistic Regression**

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 890 (TN) | 10 (FP) |
| Actual Spam | 9 (FN) | 119 (TP) |

Model 4 detected more spam messages, while Model 3 produced fewer false alarms.

## Task 6 – Manual Metric Calculations

Using Model 4:

- TP = 119
- FP = 10
- FN = 9
- TN = 890

**Precision**

119 / (119 + 10) = 0.92248 = 92.25%

**Recall**

119 / (119 + 9) = 0.92969 = 92.97%

**F1-score**

2 × (0.92248 × 0.92969) / (0.92248 + 0.92969) = 0.92607 = 92.61%

The manually calculated results matched the Scikit-learn metrics.

## Task 7 – Comparing Model 3 and Model 4

Model 4 detected 26 more spam messages than Model 3 (119 − 93 = 26). However, it also produced 9 additional false alarms (10 − 1 = 9). Model 4 is better at catching spam, but Model 3 is more conservative when identifying legitimate messages as spam.

## Task 8 – Feature Weights

The strongest spam-related features included `call`, `txt`, `text`, `uk`, `reply`, `www`, `free`, `stop`, `150p`, and `claim`. The strongest ham-related features included `me`, `my`, `ok`, `that`, `it`, `lt`, `gt`, `am`, `come`, and `but`.

Words such as `free`, `claim`, and `reply` are commonly associated with promotional messages. The appearance of `lt` and `gt` is surprising because they may represent text artifacts or HTML entities. These weights show learned associations and do not mean that an individual word always indicates spam.

## Task 9 – Error Analysis

The missed spam messages included sports-related, movie-related, and informational messages. These messages may have been classified as ham because they did not contain common spam indicators.

The false alarms included legitimate messages containing words such as `call`, `mobile`, and technical terms. This shows that individual words are not always reliable indicators of spam and that context is important for accurate classification.

## Task 10 – New Message Predictions

The Balanced Logistic Regression model produced the following predictions:

| New Message | Predicted Label | Spam Probability |
|---|---|---:|
| Congratulations! You have won a free prize. Call now to claim. | Spam | 99.17% |
| Hey, are you coming to class tomorrow? | Ham | 9.37% |
| URGENT! You have won 1000 dollars. Reply WIN now. | Spam | 94.70% |
| I will meet you at the university after lunch. | Ham | 6.72% |
| Your account has been selected for a free gift. Click here. | Spam | 85.62% |

The model identified three promotional messages as spam and two ordinary personal messages as ham. These predictions demonstrate that the model can recognize common spam patterns, although real-world predictions may still contain errors.

## Final Model Recommendation

For a phone SMS spam filter, I would choose CountVectorizer with Multinomial Naive Bayes because it achieved 98.54% accuracy and 97.48% spam precision. High precision is important because incorrectly blocking a legitimate message, such as a banking or verification message, can cause serious problems. Although Balanced Logistic Regression detects more spam, its higher false-positive count makes it less suitable when protecting legitimate messages is the main priority.