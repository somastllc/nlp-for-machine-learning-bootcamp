# Assignment 4 – Classical Classification

## Part A – Research

### 1. Supervised text classification

Supervised text classification is a machine-learning task in which a model learns from text examples that already have correct category labels (Bird, Klein, & Loper, 2009). During training, the algorithm identifies relationships between the words or other text features and the labels. It then uses the learned relationships to assign a label to new, unseen text.

- **Binary classification** assigns one of two possible labels. A real-life example is an SMS filter that classifies each message as **spam** or **ham** (a normal message).
- **Multiclass classification** assigns exactly one label from three or more mutually exclusive categories. For example, a news application may classify an article as politics, sports, business, or entertainment.
- **Multilabel classification** allows one item to receive several labels at the same time. For example, a movie description could be tagged as both action and comedy.

The important difference is that binary and multiclass classification choose one class from the available alternatives, while multilabel classification can assign multiple independent labels to the same text.

### 2. Train/test split and stratification

A train/test split separates a dataset into two parts. The training set is used to fit the text vectorizer and train the classifier. The test set is kept aside until evaluation so that it can measure how well the final model works on messages it has not learned from. In this assignment, 80% of the cleaned messages are used for training and 20% for testing.

**Stratification** means dividing the data while keeping approximately the same class proportions in both sets. Since spam is the minority class, stratification helps ensure that both the training and test sets contain a representative share of spam messages.

Duplicates should be removed before splitting because identical messages could otherwise appear in both sets. The model might then be tested on a message that is effectively already represented in its training data, making the evaluation look better than its real ability to handle new messages. The test set must not guide model selection, feature choices, preprocessing decisions, or threshold tuning. Repeatedly using test results to make choices turns the test set into part of the development process and weakens its role as an independent final check. Model choices should be made using training data and, where needed, a separate validation set. A pipeline also helps prevent vectorizer fitting from using test text (Bird et al., 2009).

### 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classifier commonly used with word-count features. It estimates how likely a message is to belong to each class by combining the prior probability of the class with the probabilities of the words found in the message. It then predicts the class with the larger posterior probability.

The word **naive** refers to the simplifying assumption that features (such as the words in a message) are conditionally independent of one another when the class is known. Natural language does not fully satisfy this assumption: word order and relationships between words matter. However, the method can still work well because many classification tasks contain useful word-frequency patterns, and the model is simple, fast, and effective with high-dimensional text data. Smoothing is commonly used so that a word not seen in a class during training does not make the whole class probability zero. Scikit-learn describes Multinomial Naive Bayes as suitable for discrete features such as word counts; it also notes that TF-IDF values can work in practice (scikit-learn developers, n.d.-b).

### 4. Logistic Regression for text classification

Logistic Regression is a supervised linear classifier. For text classification, a vectorizer first converts each message into a numerical feature vector. Logistic Regression calculates a weighted sum of those features and converts the result into a probability for the positive class. For this assignment, the positive class is **spam**.

Each feature weight indicates how that feature affects the model's decision while the other features are held constant. A positive weight pushes the prediction toward spam, while a negative weight pushes it toward ham (scikit-learn developers, n.d.-c). A larger absolute weight indicates a stronger contribution within the fitted model, although it does not prove that a word causes a message to be spam. By matching the model's coefficient values with the vectorizer's feature names, we can inspect the words with the strongest positive and negative weights. This provides a useful way to understand what patterns the model learned and to identify suspicious or unexpected features.

### 5. Precision, recall, F1 and accuracy

A confusion matrix compares the model's predictions with the correct labels. For spam detection, spam is treated as the positive class.

| Actual / Predicted | Predicted spam | Predicted ham |
|---|---:|---:|
| Actual spam | True Positive (TP) | False Negative (FN) |
| Actual ham | False Positive (FP) | True Negative (TN) |

- **Precision** = TP / (TP + FP). It answers: among messages predicted as spam, what proportion really is spam?
- **Recall** = TP / (TP + FN). It answers: among all real spam messages, what proportion did the model catch?
- **F1-score** = 2 × (Precision × Recall) / (Precision + Recall). It is the harmonic mean of precision and recall.
- **Accuracy** = (TP + TN) / (TP + TN + FP + FN). It is the proportion of all predictions that are correct.

These definitions follow the standard confusion-matrix evaluation framework (scikit-learn developers, n.d.-d). Accuracy can be misleading when classes are imbalanced because the majority class can dominate the score. For example, if most messages are ham, a model that predicts ham almost every time may achieve high accuracy while missing many spam messages. Precision, recall, F1 and the confusion matrix reveal these minority-class errors more clearly.

### 6. Methods for handling class imbalance

Class imbalance occurs when one class has many more examples than another. In an SMS dataset, ham messages are usually much more common than spam. Several approaches can reduce the effect of this imbalance:

1. **Class weights:** Give greater training importance to errors involving the minority class. In scikit-learn, `class_weight="balanced"` assigns weights inversely related to class frequencies. This does not add or remove messages. It can improve spam recall, but it may also increase false alarms and reduce precision.
2. **Oversampling:** Increase the number of minority-class training examples, either by repeating existing examples or by generating synthetic examples with an appropriate method. This gives the model more minority-class training information, but repeating examples can encourage overfitting and synthetic text examples may not always be realistic.
3. **Undersampling:** Remove some majority-class training examples. This reduces the dominance of the majority class and can make training faster, but useful information from the removed examples may be lost.
4. **Decision-threshold adjustment:** A classifier that produces probabilities normally applies a threshold to decide which class to predict. Lowering the threshold for spam usually catches more spam (higher recall), but also flags more legitimate messages (lower precision). Raising it usually reduces false alarms but can miss more spam. The threshold should be selected using validation data and the costs of each type of error, not by repeatedly checking the final test set (scikit-learn developers, n.d.-e).

Resampling must be performed only on the training data, never before the train/test split. Otherwise, information from duplicated or synthetic examples may leak into the test set.

### 7. Case study: SMS Spam Collection

Almeida, Hidalgo and Yamakami introduced and evaluated the SMS Spam Collection for research on mobile-message spam filtering. The collection contains real, non-encoded SMS messages labelled as legitimate (ham) or spam. The UCI Machine Learning Repository lists 5,574 instances. The authors explain that short messages, abbreviations and informal language make SMS spam filtering challenging, and they examined the collection for duplicate or near-duplicate messages because duplicates can make evaluation unreliable (Almeida, Hidalgo, & Silva, 2013).

The study compared several established machine-learning approaches for SMS classification. Its reported conclusion was that Support Vector Machines outperformed the other evaluated classifiers and could serve as a useful baseline for later research (Almeida et al., 2013). The accessible article summary does not provide a complete feature-by-feature experimental table, so this report does not invent exact feature settings or performance scores. The study is relevant because it demonstrates the value of a public labelled SMS dataset, careful duplicate checking and comparing multiple classifiers rather than relying on one accuracy result.

---

## Part B – Practical

### Dataset preparation and split

The uploaded dataset contained **5,582 rows** with two columns: `label` and `text`. The initial file had **20 missing text values** and **430 duplicate text entries** as counted by pandas before missing rows were removed. The initial label counts included capitalization and punctuation variations. After removing missing values, normalizing labels, cleaning whitespace and removing duplicate messages, **5,140 unique messages** remained: **4,498 ham** and **642 spam**. The cleaned dataset therefore contained **12.49% spam**.

The classifier used the required split: `test_size=0.2`, `random_state=7`, and `stratify=y`. It produced **4,112 training messages** and **1,028 test messages**. The training spam share was **12.50%**, and the test spam share was **12.45%**. These percentages are close because stratification preserves the original class proportions as closely as possible when dividing the data.

### Task 4 – Model comparison

The following values were generated by running the five required pipelines on the uploaded dataset and the assignment's specified split.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| 1. CountVectorizer + MultinomialNB | 0.9854 | 0.9748 | 0.9062 | 0.9393 |
| 2. TfidfVectorizer + MultinomialNB | 0.9562 | 1.0000 | 0.6484 | 0.7867 |
| 3. TF-IDF + LogisticRegression | 0.9650 | 0.9894 | 0.7266 | 0.8378 |
| 4. TF-IDF + LogisticRegression (balanced) | 0.9805 | 0.9154 | **0.9297** | 0.9225 |
| 5. TF-IDF + English stop words + balanced LogisticRegression | 0.9786 | 0.9141 | 0.9141 | 0.9141 |

**Model 4 has the best spam recall (0.9297).** For Naive Bayes on this split, CountVectorizer performed better than TF-IDF: its spam recall was 0.9062 compared with 0.6484, and its spam F1 was 0.9393 compared with 0.7867. TF-IDF achieved higher spam precision in this comparison, but it missed more spam messages.

### Task 5 – Confusion matrices

The matrices below use the order `["ham", "spam"]`, so the values are arranged as `[[TN, FP], [FN, TP]]`.

**Model 3 – TF-IDF + LogisticRegression**

| Actual / Predicted | Predicted ham | Predicted spam |
|---|---:|---:|
| Actual ham | 899 | 1 |
| Actual spam | 35 | 93 |

- TN = 899
- FP = 1
- FN = 35
- TP = 93

**Model 4 – TF-IDF + balanced LogisticRegression**

| Actual / Predicted | Predicted ham | Predicted spam |
|---|---:|---:|
| Actual ham | 889 | 11 |
| Actual spam | 9 | 119 |

- TN = 889
- FP = 11
- FN = 9
- TP = 119

### Task 6 – Metrics calculated by hand for Model 4

Using TP = 119, FP = 11, and FN = 9:

- **Precision** = TP / (TP + FP) = 119 / (119 + 11) = **0.9154**
- **Recall** = TP / (TP + FN) = 119 / (119 + 9) = **0.9297**
- **F1** = 2 × (Precision × Recall) / (Precision + Recall)  
  = 2 × (0.9154 × 0.9297) / (0.9154 + 0.9297) = **0.9225**

These hand-calculated values match the spam precision, recall and F1 reported by the classification report, allowing for rounding.

### Task 1 – Explore

The raw dataset contained 5,582 rows and the columns `label` and `text`. It had 20 missing text values and 430 duplicate text entries according to the initial pandas check. After normalizing label variations for the initial calculation, spam represented 13.38% of the raw rows.

### Task 2 – Clean and split

The processing script removed missing text and duplicate messages, normalized labels and saved 5,140 unique messages to `dataset/clean_sms_spam_practice.csv`. The cleaned data contained 12.49% spam, while the training and test shares were 12.50% and 12.45%. The shares are close because `stratify=y` keeps the class distribution similar in both subsets.

### Task 3 – Five pipelines

All five required pipelines were trained and evaluated on the same training and test split. Their full classification reports are printed in `output.txt`, and the comparison table summarizes their spam precision, recall, F1 and accuracy. Using one shared split makes the comparison fairer because differences are not caused by different test messages.

### Task 4 – Comparison

Model 4 achieved the highest spam recall at 0.9297, while Model 2 had the highest spam precision at 1.0000. CountVectorizer worked better than TF-IDF with MultinomialNB on this split because it achieved higher spam recall and F1. This is an observation from this dataset and split, not a rule that counts will always outperform TF-IDF.

### Task 5 – Confusion matrices

Model 3 produced 899 true negatives, 1 false positive, 35 false negatives and 93 true positives. Model 4 produced 889 true negatives, 11 false positives, 9 false negatives and 119 true positives. Model 4 caught more spam, but it also incorrectly flagged more ham messages.

### Task 6 – Metrics by hand

For Model 4, precision is 119/(119+11) = 0.9154 and recall is 119/(119+9) = 0.9297. The resulting F1-score is 0.9225. These values agree with the classification report, confirming the calculations.

### Task 7 – Class imbalance

Compared with Model 3, Model 4 caught 26 additional spam messages: its true positives increased from 93 to 119. However, false alarms increased from 1 to 11, meaning the balanced model caused 10 additional false positives. This demonstrates the trade-off between catching more minority-class examples and incorrectly flagging more normal messages.

### Task 8 – What the model learned

The strongest positive features included `call`, `txt`, `text`, `uk`, `reply`, `www`, `free`, `stop`, `150p` and `claim`. These are understandable because many spam messages contain calls to action, links, premium-message terms or prize language. Strong negative features included `me`, `my`, `ok`, `that`, `it`, `am`, `come`, `can`, `but` and `da`, which can appear in ordinary personal conversations. A feature weight shows an association learned from this dataset; it does not mean that the word alone proves a message is spam or ham.

### Task 9 – Error analysis

The five inspected missed-spam examples included unusual or less typical messages, such as a sports update, a quiz-style message, a complaint and a message about a ringtone. This suggests that spam can be missed when its wording does not resemble common promotional messages. The false alarms included normal messages containing words or phrases about an account, a call, or a weekly update; this suggests that some legitimate messages share vocabulary with spam. Reading individual errors is important because the scores alone do not explain why the model made a mistake.

### Task 10 – New messages

The model classified all five manually written examples in line with their intended meaning: the three promotional or prize-style messages were predicted as spam, and the two ordinary personal messages were predicted as ham. Their spam probabilities were 0.9776, 0.9713, 0.9198, 0.0471 and 0.1646 respectively. The final ham message had a somewhat higher spam probability than the other ham example, but it was still predicted as ham; probability is a model estimate, not a guarantee.

### Model choice for a phone's spam filter

For this experiment, I would choose **Model 4, TF-IDF with balanced Logistic Regression**, because it achieved the highest spam recall (0.9297) and caught 119 of the 128 spam messages in the test set. It missed 9 spam messages but incorrectly flagged 11 legitimate messages. A false alarm can be especially harmful if a phone hides or blocks an important personal message, while missed spam can expose the user to unwanted or misleading content. I would therefore use this model to move suspicious messages into a reviewable spam folder rather than permanently deleting them, and I would continue monitoring false alarms before using it as a real phone filter.

---

## References

1. Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. Proceedings of the 11th ACM Symposium on Document Engineering, 259–262. https://doi.org/10.1145/2034691.2034742
2. Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
3. Almeida, T., Hidalgo, J. M. G., & Silva, T. (2013). *Towards SMS Spam Filtering: Results under a New Dataset*. International Journal of Information Security Science, 2(1). https://dergipark.org.tr/en/pub/ijiss/article/167834
4. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media, Chapter 6: Learning to Classify Text. https://www.nltk.org/book/ch06.html
5. scikit-learn developers. (n.d.-b). *MultinomialNB*. scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html
6. scikit-learn developers. (n.d.-c). *LogisticRegression*. scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
7. scikit-learn developers. (n.d.-d). *Metrics and scoring: quantifying the quality of predictions*. scikit-learn documentation. https://scikit-learn.org/stable/modules/model_evaluation.html
8. scikit-learn developers. (n.d.-d). *Confusion matrix*. scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
9. scikit-learn developers. (n.d.-e). *Tuning the decision threshold for class prediction*. scikit-learn documentation. https://scikit-learn.org/stable/modules/classification_threshold.html
10. imbalanced-learn developers. (n.d.). *User Guide*. imbalanced-learn documentation. https://imbalanced-learn.org/stable/user_guide.html
