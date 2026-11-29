# Assignment 04 – Classical Text Classification
  
**Project:** SMS Spam Detection

---

# Part A – Research Questions

## 1. What is supervised text classification?

Supervised text classification is a Natural Language Processing (NLP) task where a machine learning model learns from text examples that already have labels. After training, the model can predict the correct category for new, unseen text.

There are three common types:

- **Binary classification:** Text is assigned to one of two categories. Example: classifying an SMS message as spam or ham.
- **Multiclass classification:** Text is assigned to one category among three or more mutually exclusive categories. Example: classifying customer feedback as positive, negative, or neutral.
- **Multilabel classification:** One text can receive multiple labels at the same time. Example: a news article can be labelled as politics, business, and technology.

## 2. Train/Test Split and Stratification

A train/test split divides a dataset into two parts. The training set is used to teach the model, while the testing set evaluates how well the model performs on unseen data.

Stratification preserves approximately the same class distribution in both sets. This is important when the dataset is imbalanced, such as SMS data containing many more ham messages than spam messages.

Duplicates should be removed before splitting because identical or nearly identical messages can appear in both training and testing sets. This may cause data leakage and produce overly optimistic evaluation results.

The test set should not influence model selection or parameter tuning. Otherwise, the model may indirectly become optimized for the test data. A validation set or cross-validation should be used for model selection, while the test set should be reserved for final evaluation.

## 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm commonly used for text classification. It estimates the probability that a document belongs to a particular class based on the frequencies of its words or other non-negative features.

Its main assumption is that features are conditionally independent given the class. In simple terms, it treats each word as contributing independently to the prediction once the class is known.

Although this assumption is not completely realistic for natural language, the algorithm works well for text because word frequencies often provide useful information for distinguishing categories such as spam and ham.

## 4. Logistic Regression

Logistic Regression is a supervised classification algorithm that estimates the probability that an input belongs to a particular class.

For text classification, the text is first converted into numerical features using methods such as CountVectorizer or TF-IDF. Logistic Regression then learns a coefficient or weight for each feature.

Positive weights indicate features associated with the positive class, while negative weights indicate features associated with the other class. Inspecting these weights helps explain which words influence the model's predictions.

For example, words such as "free", "claim", and "call" may receive positive weights for the spam class.

## 5. Precision, Recall, F1-score, and Accuracy

These metrics are calculated using the confusion matrix.

- **Accuracy:** The proportion of all predictions that are correct.
- **Precision:** Of all messages predicted as spam, the proportion that are actually spam.
- **Recall:** Of all actual spam messages, the proportion correctly identified.
- **F1-score:** The harmonic mean of precision and recall.

Formulas:

Accuracy = (TP + TN) / (TP + TN + FP + FN)

Precision = TP / (TP + FP)

Recall = TP / (TP + FN)

F1 = 2 × (Precision × Recall) / (Precision + Recall)

Accuracy can be misleading on imbalanced datasets because a model may predict the majority class most of the time and still achieve high accuracy. Therefore, precision, recall, and F1-score should also be examined, especially for the minority spam class.

## 6. Handling Class Imbalance

Class imbalance occurs when one class has significantly more examples than another. In SMS spam detection, ham messages are more common than spam messages.

Three approaches can help:

1. **Class weights:** Give more importance to minority-class examples during training. This can improve spam recall but may increase false positives.
2. **Resampling:** Oversample the minority class or undersample the majority class. This changes the training distribution, but careless oversampling may cause overfitting.
3. **Threshold adjustment:** Change the probability threshold used to classify a message as spam. A lower threshold can increase recall but may also increase false alarms.

The appropriate method depends on the cost of different classification errors.

## 7. SMS Spam Classification Case Study

Soysaldı Şahin, Şahin, and Salah (2026) studied the effect of text feature representation on classical machine learning models for SMS spam detection.

The study used the SMSSpamCollection dataset, containing 5,574 messages: 747 spam and 4,827 ham. The researchers evaluated seven feature representation methods and six classifiers, producing 42 configurations assessed using 10-fold cross-validation.

Their findings showed that feature representation has a major impact on classification performance. Character-level 3-grams combined with Logistic Regression achieved 98.55% accuracy, 98.55% precision, 90.50% spam recall, and 94.32% spam F1-score.

The study also emphasized the importance of balancing spam detection performance with the need to avoid incorrectly blocking legitimate messages.

**Reference:** Soysaldı Şahin, M., Şahin, D. Ö., & Salah, A. F. (2026). *Revisiting SMS Spam Detection: The Impact of Feature Representation on Classical Machine Learning Models*. Electronics, 15(4), 894. https://doi.org/10.3390/electronics15040894

---

# Part B – Practical Implementation

## 1. Dataset Exploration

The original dataset contained 5,582 rows and two columns: `label` and `text`.

Initial exploration found:
- 20 missing text values.
- 430 duplicate messages.
- Inconsistent label formats, including `HAM`, `Ham`, `ham.`, and `Spam`.
- An initial spam share of approximately 13.4%.

## 2. Data Cleaning

The following preprocessing steps were performed:

1. Removed rows with missing text.
2. Normalized labels into lowercase `ham` and `spam`.
3. Decoded HTML entities.
4. Normalized extra whitespace.
5. Removed duplicate messages.

After cleaning, the dataset contained 5,140 messages:
- Ham: 4,498
- Spam: 642
- Spam share: 12.5%

The cleaned dataset was saved as `dataset/clean_sms_spam_practice.csv`.

## 3. Train/Test Split

The dataset was divided using:
- Test size: 20%
- Random state: 7
- Stratification: `label`

Results:
- Training messages: 4,112
- Testing messages: 1,028
- Spam share in both sets: approximately 12.5%

## 4. Model Training

Five classification pipelines were trained using the same train/test split:

1. CountVectorizer + Multinomial Naive Bayes
2. TF-IDF + Multinomial Naive Bayes
3. TF-IDF + Logistic Regression
4. TF-IDF + Balanced Logistic Regression
5. TF-IDF with English stop-word removal + Balanced Logistic Regression

## 5. Model Comparison

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Count + Naive Bayes | 0.985 | 0.975 | 0.906 | 0.939 |
| TF-IDF + Naive Bayes | 0.956 | 1.000 | 0.648 | 0.787 |
| TF-IDF + Logistic Regression | 0.965 | 0.989 | 0.727 | 0.838 |
| Balanced Logistic Regression | 0.981 | 0.915 | 0.930 | 0.922 |
| Stop Words + Balanced LR | 0.979 | 0.912 | 0.906 | 0.909 |

Model 4 achieved the highest spam recall at 0.930. Model 1 achieved the highest accuracy at 0.985 and the highest spam F1-score at 0.939.

### CountVectorizer vs TF-IDF with Naive Bayes

CountVectorizer performed better than TF-IDF in this experiment. CountVectorizer achieved 98.5% accuracy and 90.6% spam recall, while TF-IDF achieved 95.6% accuracy and 64.8% spam recall.

This indicates that raw word frequency was more effective than TF-IDF weighting for this particular dataset and experimental setup.

## 6. Model 3 Confusion Matrix

| | Predicted Spam | Predicted Ham |
|---|---:|---:|
| Actual Spam | 93 | 35 |
| Actual Ham | 1 | 899 |

Model 3 correctly identified 93 spam messages and missed 35 spam messages. It incorrectly classified one ham message as spam.

## 7. Model 4 Confusion Matrix

| | Predicted Spam | Predicted Ham |
|---|---:|---:|
| Actual Spam | 119 | 9 |
| Actual Ham | 11 | 889 |

Model 4 correctly identified 119 spam messages. It missed 9 spam messages and incorrectly classified 11 ham messages as spam.

## 8. Confusion Matrix Values

For Model 4:

- True Positive (TP) = 119
- False Positive (FP) = 11
- False Negative (FN) = 9
- True Negative (TN) = 889

## 9. Hand Calculation of Model 4 Metrics

**Precision**

Precision = TP / (TP + FP)

= 119 / (119 + 11)

= 119 / 130

= **0.915**

**Recall**

Recall = TP / (TP + FN)

= 119 / (119 + 9)

= 119 / 128

= **0.930**

**F1-score**

F1 = 2 × (Precision × Recall) / (Precision + Recall)

= 2 × (0.915 × 0.930) / (0.915 + 0.930)

= **0.922**

The manually calculated results agree with the classification report, allowing for rounding.

## 10. Class Imbalance Comparison

Compared with Model 3, Model 4:
- Caught 26 additional spam messages.
- Produced 10 additional false alarms.

Balanced Logistic Regression improved spam detection by giving more importance to the minority class. However, this improvement came with an increase in incorrectly flagged legitimate messages.

## 11. Learned Features

The top 10 positive spam features were:

`call`, `txt`, `text`, `uk`, `reply`, `www`, `free`, `stop`, `150p`, `claim`

The top 10 negative features associated with ham were:

`me`, `my`, `ok`, `that`, `it`, `am`, `come`, `can`, `but`, `da`

These feature weights help explain which words influenced the Logistic Regression model's predictions.

## 12. Error Analysis

Model 4 produced:
- 9 missed spam messages.
- 11 false alarms.

Examples of missed spam included promotional ringtone messages, quiz messages, and messages containing suspicious links.

Examples of false alarms included ordinary conversational messages such as "Why didn't u call on your lunch?"

One possible explanation is that the model learned strong associations between certain words and spam. For example, the word "call" may appear in both legitimate conversations and spam messages.

This shows that a text classifier can make mistakes when words have different meanings depending on context.

## 13. New Message Predictions

Five new messages were tested using Model 4.

| Message | Prediction | Spam Probability |
|---|---|---:|
| URGENT! You have won a free prize. Claim now! | Spam | 98.6% |
| Congratulations! You have been selected to receive cash. | Spam | 80.6% |
| Win a free mobile phone today. Call now! | Spam | 98.5% |
| Hi, are you coming to class tomorrow? | Ham | 11.7% |
| I will meet you at the library after lunch. | Ham | 5.9% |

The model correctly classified all five messages in this small experiment. However, five examples are not enough to prove that the model will perform equally well on all unseen messages.

---

# Final Recommendation

For a real mobile phone spam filter, I would initially choose **Model 1 – CountVectorizer + Multinomial Naive Bayes**.

It achieved 98.5% accuracy, 97.5% spam precision, and 90.6% spam recall. Although Model 4 detected more spam, Model 1 had higher precision and F1-score.

I consider incorrectly blocking a legitimate personal or important message a serious mistake. Therefore, I would prioritize avoiding false positives while still maintaining strong spam detection. In a real deployment, the decision threshold should also be tested using representative new messages before releasing the filter.

---

# References

1. Soysaldı Şahin, M., Şahin, D. Ö., & Salah, A. F. (2026). *Revisiting SMS Spam Detection: The Impact of Feature Representation on Classical Machine Learning Models*. Electronics, 15(4), 894. https://doi.org/10.3390/electronics15040894
2. Scikit-learn. *LogisticRegression documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
3. Scikit-learn. *MultinomialNB documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html
4. Scikit-learn. *Classification metrics documentation*. https://scikit-learn.org/stable/modules/model_evaluation.html
5. Scikit-learn. *StratifiedKFold documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
