# Assignment 4 – Classical Classification

## Part A – Research answers

### 1. What is supervised text classification?

Supervised text classification is a machine-learning task in which a model learns to assign text to predefined categories from examples that already have labels. It learns relationships between text features and labels, then uses those relationships to classify new text.

- **Binary classification:** chooses between two classes, such as spam and ham.
- **Multiclass classification:** chooses one class from three or more classes, such as sports, politics, or business news.
- **Multilabel classification:** assigns more than one label to a text, such as technology and education.

### 2. Why use a train/test split and stratification?

A train/test split separates the dataset into a training set and a test set. The model learns from the training set, while the test set estimates how well it performs on unseen examples.

Stratification keeps approximately the same class proportions in both subsets. This is useful for imbalanced datasets because it helps ensure that the minority class is represented in both sets.

Duplicate messages should be removed before splitting because identical examples in both sets can make evaluation too optimistic. The test set should not be used to choose models or tune settings. Doing so leaks information from evaluation data into the modelling process and can produce an unreliable estimate.

### 3. Explain Multinomial Naive Bayes.

Multinomial Naive Bayes is a probabilistic classification algorithm based on Bayes’ theorem. For text classification, it commonly uses word counts or other non-negative term-frequency features to estimate the probability that a document belongs to each class.

Its “naive” assumption is that features such as word occurrences are conditionally independent given the class. Real words are not truly independent, but this simplifying assumption makes the algorithm efficient and often effective for text. In SMS spam detection, word frequencies can provide useful evidence about whether a message is spam or legitimate.

### 4. Explain Logistic Regression for text classification.

Logistic Regression is a supervised learning algorithm that estimates the probability of a class. In text classification, a vectorizer such as TF-IDF converts each message into numerical features. Logistic Regression learns a coefficient (weight) for each feature.

For a binary classifier, a positive coefficient pushes the prediction toward the class represented by the positive side of the model, while a negative coefficient pushes it toward the other class. In this experiment, the fitted model’s coefficient direction is associated with `spam` because the classifier’s second class is `spam`. Large positive weights are therefore features associated with spam; large negative weights are associated with ham.

### 5. Explain precision, recall, F1-score, and accuracy.

For spam detection:

- **True positive (TP):** spam correctly predicted as spam.
- **False positive (FP):** ham incorrectly predicted as spam.
- **False negative (FN):** spam incorrectly predicted as ham.
- **True negative (TN):** ham correctly predicted as ham.

Formulas:

- Precision = TP / (TP + FP). Of the messages predicted as spam, how many really are spam?
- Recall = TP / (TP + FN). Of all actual spam messages, how many did the model detect?
- F1 = 2 × (Precision × Recall) / (Precision + Recall). This balances precision and recall.
- Accuracy = (TP + TN) / (TP + TN + FP + FN). This is the proportion of all predictions that are correct.

Accuracy can be misleading when classes are imbalanced. A model that predicts every message as ham could achieve high accuracy if most messages are ham, while detecting no spam. Precision, recall, and F1 therefore provide important additional information.

### 6. Describe methods for handling class imbalance.

**Class weighting** gives more importance to mistakes on the minority class during training. It can improve minority-class recall, but may increase false positives.

**Resampling** changes the class distribution in the training data. Oversampling increases minority-class examples, while undersampling reduces majority-class examples. Oversampling can increase overfitting risk, while undersampling can discard useful information. Resampling should be applied only to training data, not to the test set.

**Threshold adjustment** changes the probability required to predict the positive class. Lowering the spam threshold can detect more spam but may also flag more legitimate messages. The best approach depends on the relative costs of missed spam and false alarms.

### 7. Research example: SMS spam detection

**Case study:** Tiago A. Almeida, José María G. Hidalgo and Akebo Yamakami (2011), “Contributions to the study of SMS spam filtering: New collection and results,” published in *Proceedings of the 11th ACM Symposium on Document Engineering*, pages 259–262.

The authors used an SMS spam collection containing approximately 5,574 messages, including legitimate (`ham`) and unwanted (`spam`) messages. They converted the message text into token-based numerical features and compared several classical machine-learning classifiers. The study introduced a standard collection for SMS spam research and reported Support Vector Machines as one of the strongest approaches. Naive Bayes and other baselines provided useful comparisons.

The main finding is that feature representation and classifier choice significantly affect SMS filtering performance. The study also shows why spam detection should be evaluated with precision, recall, F1-score and confusion-matrix errors instead of accuracy alone.

**Reference:** Almeida, T. A., Hidalgo, J. M. G., and Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259–262. https://doi.org/10.1145/2034691.2034742

---

## Part B – Practical work

### Task 1 – Dataset exploration and cleaning

The Dataset file `sms_spam_raw.csv` contained **5,582 rows** and two columns: `label` and `text`.

Initial data-quality checks found:

- Missing text values: **20**
- Missing labels: **0**
- Duplicate text rows reported before cleaning: **430**
- The labels contained inconsistent capitalization, whitespace, and punctuation (for example, `HAM`, `Ham`, ` ham`, and `ham.`).

I removed rows with missing text or labels, trimmed message text, converted labels to lowercase, removed a trailing period from labels, removed empty messages, and removed duplicate messages based on the text.

The cleaned dataset contained **5,140 messages**:

| Class | Messages |
|---|---:|
| ham | 4,498 |
| spam | 642 |
| **Total** | **5,140** |

The spam share was **12.49%**.

### Task 2 – Train/test split

The data was split using `test_size=0.2`, `random_state=7`, and `stratify=y`.

- Training messages: **4,112**
- Test messages: **1,028**
- Spam share in training set: **12.50%**
- Spam share in test set: **12.45%**

The similar spam proportions show that stratification preserved the class balance approximately across the two subsets.

### Task 3 and 4 – Five pipelines and model comparison

The following five pipelines were trained and evaluated on the same split:

1. CountVectorizer + Multinomial Naive Bayes.
2. TF-IDF + Multinomial Naive Bayes.
3. TF-IDF + Logistic Regression.
4. TF-IDF + class-balanced Logistic Regression.
5. TF-IDF with English stop-word removal + class-balanced Logistic Regression.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| 1. Count + Naive Bayes | 0.9854 | 0.9748 | 0.9062 | 0.9393 |
| 2. TF-IDF + Naive Bayes | 0.9562 | 1.0000 | 0.6484 | 0.7867 |
| 3. TF-IDF + Logistic Regression | 0.9650 | 0.9894 | 0.7266 | 0.8378 |
| 4. Balanced Logistic Regression | 0.9815 | 0.9225 | 0.9297 | 0.9261 |
| 5. Balanced LR + Stop Words | 0.9805 | 0.9219 | 0.9219 | 0.9219 |

**Discussion:** Model 1 achieved the highest accuracy (0.9854) and the highest spam F1-score (0.9393) among these five models. Model 4 achieved the highest spam recall (0.9297), meaning it detected the largest proportion of spam messages. Model 2 had perfect spam precision on this test set (1.0000), but its spam recall was only 0.6484, so it missed more spam. These results show why accuracy alone is not enough to compare classifiers.

### Task 5 – Confusion matrices

The confusion matrices use class order `[ham, spam]`, so the layout is `[[TN, FP], [FN, TP]]`.

**Model 3 – TF-IDF + Logistic Regression**

```text
[[899   1]
 [ 35  93]]
```

- TN = **899**
- FP = **1**
- FN = **35**
- TP = **93**

**Model 4 – Balanced Logistic Regression**

```text
[[890  10]
 [  9 119]]
```

- TN = **890**
- FP = **10**
- FN = **9**
- TP = **119**

### Task 6 – Metrics calculated by hand for Model 4

Using TP = 119, FP = 10, FN = 9, and TN = 890:

- Precision = 119 / (119 + 10) = **0.9225**
- Recall = 119 / (119 + 9) = **0.9297**
- F1 = 2 × (0.9225 × 0.9297) / (0.9225 + 0.9297) = **0.9261**

The hand-calculated results match the Model 4 classification report, allowing for rounding.

### Task 7 – Class imbalance comparison

Compared with Model 3, Model 4:

- Correctly detected **26 more spam messages** (119 instead of 93).
- Produced **9 more false alarms** (10 instead of 1).
- Reduced missed spam from **35 to 9**.

The balanced model therefore improved spam recall substantially, but at the cost of more legitimate messages being incorrectly flagged as spam.

### Task 8 – What the model learned

The ten strongest positive features associated with spam were:

`call`, `txt`, `text`, `uk`, `reply`, `www`, `free`, `stop`, `150p`, `claim`.

The ten strongest negative features associated with ham were:

`me`, `my`, `ok`, `that`, `it`, `lt`, `gt`, `am`, `come`, `but`.

These patterns are broadly understandable: words related to calls, text messages, websites, free offers, and claims can appear in spam. Short conversational words are more commonly associated with ordinary personal messages. These are statistical associations learned from this dataset, not rules that always apply.

### Task 9 – Error analysis

Model 4's missed spam examples included a sports-related quiz/notification, a ringtone message, and messages about mobile charges or services. This shows that spam messages do not always use obvious promotional wording.

The false alarms included short conversational messages, a message about a missed call, and a technical subject. This suggests that some legitimate messages contain words or patterns that the model has associated with spam. Error analysis is useful for understanding these weaknesses.

### Task 10 – Predictions for five new example messages

Model 4 produced the following predictions:

| Example message (short description) | Prediction | Estimated spam probability |
|---|---|---:|
| “Congratulations! You have won a free prize. Claim now!” | spam | 0.9650 |
| “URGENT! You have received a cash reward. Call now!” | spam | 0.8609 |
| “Hello, how are you doing today?” | ham | 0.0878 |
| “I will meet you at school tomorrow.” | ham | 0.0632 |
| “Thank you for your help. See you soon.” | ham | 0.3367 |

The model classified the two promotional examples as spam and the three conversational examples as ham. The last message received a higher spam probability than the other ham examples, showing that a predicted class is not the same as certainty. Probabilities are model estimates, not guarantees.

### Final recommendation

For an SMS filter where catching as much spam as possible is important, **Model 4 – Balanced Logistic Regression** is a strong choice in this experiment because it achieved the highest spam recall (0.9297) and detected 119 of the 128 spam messages in the test set.

However, Model 4 produced 10 false alarms, compared with only 1 for Model 3. For a phone spam filter, I would choose **Model 4** because it caught 119 of 128 actual spam messages and achieved the highest spam recall (0.9297). A missed scam or fraudulent SMS is more serious than a false alarm that moves a legitimate message to the spam folder, because a false alarm can be reviewed while missed spam may reach the user without warning.

---

## References

1. McCallum, A. and Nigam, K. (1998). *A Comparison of Event Models for Naive Bayes Text Classification*. AAAI Workshop on Learning for Text Categorization.
2. Sokolova, M. and Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management*, 45(4), 427–437.
3. Scikit-learn documentation: [train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html).
4. Scikit-learn documentation: [Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html).
5. Almeida, T. A., Hidalgo, J. M. G., and Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259–262. https://doi.org/10.1145/2034691.2034742
