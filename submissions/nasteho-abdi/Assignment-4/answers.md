Assignment 4 – Classical Classification

Course: NLP for Machine Learning Bootcamp
Prepared by: Nasteho Abdi Aden

Part A – Research

1. Definition of Supervised Text Classification

Supervised text classification is a Machine Learning technique that uses labeled text data to train a model to categorize new and unseen text into predefined classes. During training, the model learns patterns and relationships between text features and their corresponding labels. After training, it uses these learned patterns to predict the category of new text.

There are three common types of supervised text classification:

Binary Classification

Binary classification involves assigning text to one of two possible categories. For example, an SMS spam detection system classifies messages as either Spam or Ham (not spam).

Multiclass Classification

Multiclass classification involves assigning each text document to one of three or more mutually exclusive categories. For example, a news classification system may categorize articles into Sports, Politics, Business, or Technology.

Multilabel Classification

Multilabel classification allows one text document to belong to multiple categories simultaneously. For example, a movie review may be classified as both Action and Comedy.

Supervised text classification is widely used in spam detection, sentiment analysis, document organization, and news categorization.

2. Train/Test Split and Stratification

A train/test split is a method of dividing a dataset into two separate parts. The training set is used to train the Machine Learning model, while the test set is used to evaluate how well the model performs on unseen data.

A common approach is to use 80% of the data for training and 20% for testing.

Stratification is a technique that ensures each subset maintains approximately the same class distribution as the original dataset. For example, if 15% of the original SMS messages are spam, stratification helps maintain approximately 15% spam messages in both the training and testing sets.

Duplicates should be removed before splitting because identical messages appearing in both sets can cause data leakage. This may make the model appear more accurate than it actually is because it has already encountered the same information during training.

The test set must never influence model selection, parameter tuning, or feature choices because it should represent completely unseen data. Using test data during model development produces an unreliable evaluation of the model's ability to generalize to new examples.

3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic Machine Learning algorithm commonly used for text classification. It predicts the most likely class of a document by calculating the probability of each class based on the words appearing in the text.

The algorithm uses Bayes' theorem and considers word frequencies when making predictions. For example, in SMS spam detection, words such as "free," "prize," and "winner" may increase the probability that a message belongs to the spam category.

The term "naive" refers to its assumption that features (words) are conditionally independent of one another given the class. In reality, words are often related, but the algorithm treats them as independent when calculating probabilities.

Despite this simplified assumption, Multinomial Naive Bayes performs well in text classification because word frequency patterns often provide useful information for distinguishing between categories.

It is also computationally efficient and works well with high-dimensional text data. This makes it particularly useful for applications such as email filtering, SMS spam detection, and document classification.

4. Logistic Regression

Logistic Regression is a supervised Machine Learning algorithm used for classification tasks. In text classification, it uses numerical features generated from text vectorization methods such as CountVectorizer or TF-IDF.

The algorithm calculates a weighted sum of input features and applies a logistic function to estimate the probability of a class. For binary classification, it predicts one of two categories based on a decision threshold, commonly 0.5.

Feature weights represent the contribution of individual words to the model's prediction. A positive weight indicates that a word increases the likelihood of the positive class, while a negative weight indicates that it decreases that likelihood.

By examining the largest positive and negative feature weights, researchers can understand which words strongly influence the model's decisions. This helps explain what the model has learned and identify patterns that distinguish spam messages from legitimate messages.

For example, if the word "winner" has a large positive weight, it suggests that this word strongly supports a spam prediction.

5. Precision, Recall, F1 and Accuracy

A confusion matrix is a table used to evaluate a classification model by comparing actual labels with predicted labels.

In binary SMS spam classification, the four values are:

- True Positive (TP): Spam messages correctly predicted as spam.
- False Positive (FP): Ham messages incorrectly predicted as spam.
- False Negative (FN): Spam messages incorrectly predicted as ham.
- True Negative (TN): Ham messages correctly predicted as ham.

The main evaluation metrics are:

Accuracy

Accuracy measures the proportion of all predictions that are correct.

Accuracy = (TP + TN) / (TP + TN + FP + FN)

Precision

Precision measures the proportion of predicted spam messages that are actually spam.

Precision = TP / (TP + FP)

Recall

Recall measures the proportion of actual spam messages that the model correctly identifies.

Recall = TP / (TP + FN)

F1-Score

F1-score is the harmonic mean of precision and recall. It balances both metrics.

F1 = 2 × (Precision × Recall) / (Precision + Recall)

Accuracy can be misleading on an imbalanced dataset because a model may achieve high accuracy by predicting only the majority class while failing to identify the minority class.

For this reason, precision, recall, and F1-score are important additional measures when evaluating classification models.

6. Methods for Handling Class Imbalance

Class imbalance occurs when one category contains significantly more examples than another. In SMS spam detection, legitimate messages (Ham) are usually more common than spam messages.

Several methods can help address class imbalance:

1. Class Weights

Class weights assign different importance to different classes during model training. For example, setting "class_weight="balanced"" makes the model pay more attention to the minority class.

This can improve spam recall, but it may also increase false positive predictions, causing legitimate messages to be classified as spam.

2. Oversampling

Oversampling increases the number of minority-class examples by duplicating existing samples or generating new synthetic samples.

It can improve minority-class recognition, but excessive duplication may cause overfitting.

3. Undersampling

Undersampling reduces the number of majority-class examples to create a more balanced dataset.

Although it can improve training balance, it may remove useful information from the majority class and reduce the amount of available training data.

4. Decision Threshold Adjustment

A decision threshold determines the probability required for a model to classify a message as spam.

Lowering the spam threshold may increase recall because more messages are classified as spam. However, it can also increase false alarms.

The appropriate method depends on the dataset and the relative cost of different classification errors.

7. Case Study on SMS Spam Detection

A relevant research study is Johari et al. (2025), titled "Key insights into recommended SMS spam detection datasets," published in Scientific Reports.

The study investigated ten publicly available SMS spam detection datasets to understand how dataset characteristics affect spam classification performance.

Data: The researchers evaluated ten SMS spam datasets containing messages with different characteristics, languages, class distributions, and levels of complexity.

Features: The study examined text-based information and the effects of language-specific stopword removal during preprocessing.

Models: Two Machine Learning algorithms were compared: Decision Tree and Multinomial Naive Bayes.

Results: The study found that Multinomial Naive Bayes generally performed better than Decision Tree across most of the evaluated datasets. For example, it achieved 98.48% accuracy on Dataset 1 and 99.03% on Dataset 2 in one experimental group. Dataset 5 achieved 86.10% accuracy.

The researchers also considered dataset authenticity, class imbalance, feature diversity, metadata availability, and preprocessing requirements.

Conclusion: The study demonstrated that dataset quality and characteristics have a significant effect on SMS spam detection performance. It also showed that Multinomial Naive Bayes is an effective algorithm for many text classification tasks. The research highlights the importance of selecting suitable datasets and evaluating models using more than accuracy alone.

References

1. Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to Information Retrieval. Cambridge University Press.

2. McCallum, A., & Nigam, K. (1998). A Comparison of Event Models for Naive Bayes Text Classification. AAAI Workshop on Learning for Text Categorization.

3. Jurafsky, D., & Martin, J. H. Speech and Language Processing. Stanford University.

4. Johari, M. F., et al. (2025). Key insights into recommended SMS spam detection datasets. Scientific Reports, 15, Article 8162. https://doi.org/10.1038/s41598-025-92223-1

5. Scikit-learn Developers. Scikit-learn: Machine Learning in Python. https://scikit-learn.org/stable/

Part B – Practice report :

Task 1: Dataset Exploration

The original dataset contained 5,572 messages, with 4,825 ham messages and 747 spam messages. There were no missing text values and 403 duplicate messages. Spam represented 13.41% of the original dataset, indicating class imbalance.

Task 2: Data Cleaning and Train/Test Split

After cleaning, the dataset contained 5,158 messages, including 4,516 ham and 642 spam messages. The dataset was divided into 80% training data and 20% test data using "random_state=7" and stratification. The training set contained 4,126 messages, while the test set contained 1,032 messages. Spam shares were 12.46% in training and 12.40% in testing because stratification preserves the proportions of each class.

Task 3: Five Classification Models

Five classification pipelines were implemented using CountVectorizer, TfidfVectorizer, Multinomial Naive Bayes and Logistic Regression. The models were evaluated using the same train/test split to ensure a fair comparison.

Task 4: Model Comparison

Model| Accuracy| Spam Precision| Spam Recall| Spam F1
Count + NB| 98.35%| 97.44%| 89.06%| 93.06%
TF-IDF + NB| 95.64%| 100.00%| 64.84%| 78.67%
TF-IDF + LR| 96.90%| 98.00%| 76.56%| 85.96%
Balanced LR| 97.58%| 87.59%| 93.75%| 90.57%
Balanced LR + Stopwords| 98.26%| 94.35%| 91.41%| 92.86%

Model 4, Balanced Logistic Regression, achieved the highest spam recall of 93.75%. CountVectorizer performed better than TF-IDF with Multinomial Naive Bayes on this split, achieving higher accuracy, recall and F1. TF-IDF Naive Bayes achieved perfect spam precision but missed more spam messages.

Task 5: Confusion Matrices

Model 3 – TF-IDF + Logistic Regression

- TN: 902
- FP: 2
- FN: 30
- TP: 98

Model 4 – Balanced Logistic Regression

- TN: 887
- FP: 17
- FN: 8
- TP: 120

Task 6: Metrics by Hand (Model 4)

Using Model 4:

- TP = 120
- FP = 17
- FN = 8
- TN = 887

Precision

Precision = TP / (TP + FP)

Precision = 120 / (120 + 17) = 0.8759

Recall

Recall = TP / (TP + FN)

Recall = 120 / (120 + 8) = 0.9375

F1-score

F1 = 2 × Precision × Recall / (Precision + Recall)

F1 = 2 × 0.8759 × 0.9375 / (0.8759 + 0.9375) ≈ 0.9057

These calculations match the classification report for Model 4.

Task 7: Class Imbalance

Compared with Model 3, Model 4 detected 22 additional spam messages. However, it also produced 15 additional false alarms. Class weighting improved spam recall by giving more importance to the minority spam class.

Task 8: What the Model Learned

The most positive feature weights included "call", "txt", "free", "stop", "text", "uk", "claim", "mobile", "reply" and "150p". These words are commonly associated with promotional or spam messages.

The most negative feature weights included "me", "my", "that", "it", "ok", "lt", "gt", "but", "he" and "am". These words may be more common in ordinary conversations. Some surprising features such as "lt" and "gt" may result from text formatting or preprocessing artifacts.

Task 9: Error Analysis

The missed spam messages included unusual messages, email-like content, entertainment references and messages with less obvious promotional language. This suggests that some spam messages do not contain the typical spam keywords.

The false alarms included ordinary messages containing words such as "call", as well as messages with security-related language. This indicates that words frequently associated with spam can also appear in legitimate messages.

Task 10: New Messages

Message| Prediction| Spam Probability
Congratulations! You have won a free prize. Call now!| Spam| 97.99%
URGENT! Claim your cash reward today.| Spam| 91.35%
Hello, are we meeting for lunch today?| Ham| 16.55%
I will call you when I arrive home.| Ham| 24.66%
Win a free gift by clicking this link now!| Spam| 91.22%

The model correctly classified all five new messages in this test. The predictions were confident, with the spam messages receiving high spam probabilities and the ordinary messages receiving low spam probabilities.

Model Recommendation

I would choose Model 4, Balanced Logistic Regression, for a phone spam filter because it achieved the highest spam recall of 93.75%, detecting 120 out of 128 spam messages. It missed only 8 spam messages, compared with 30 missed spam messages by Model 3. Although it produced 17 false alarms, I consider missed spam messages more dangerous because they may expose users to scams or unwanted messages. Therefore, Model 4 provides a strong balance for spam detection, particularly when catching spam is the main priority.