# Assignment 4 – Classical Classification

## Part A – Research

### 1. Supervised text classification

Supervised text classification learns a mapping from text examples to known labels. A training set provides both messages and their target categories; the trained model then assigns labels to new text. **Binary classification** chooses between two classes, such as a phone marking each SMS as spam or legitimate (ham). **Multiclass classification** assigns exactly one of several categories, such as routing a support request to billing, technical support, or delivery. **Multilabel classification** assigns any number of labels to one item, such as tagging a news article as both “politics” and “economy.”

### 2. Train/test split, stratification, duplicates

A train/test split reserves some examples for final evaluation. The model and preprocessing learn from the training portion; the held-out test portion estimates how the complete process may perform on unseen examples. Stratification tries to preserve the original class proportions in each split, which is particularly useful when spam is much less common than ham. A fixed random state makes the split reproducible.

Duplicates should be identified before splitting because identical or near-identical messages can land on both sides. The model may then appear to generalize by recognizing a repeated example, inflating the test score. The test set also must not guide feature choices, threshold selection, or model selection: repeated decisions based on test outcomes turn it into part of the development data. Choose settings using training-only cross-validation or a validation set, then use the test set once for final reporting.

### 3. Multinomial Naive Bayes

Multinomial Naive Bayes estimates how likely each word feature is within each class and combines those likelihoods with the prior frequency of each class. For a new message, it calculates which class has the larger posterior score. The “naive” assumption is that features are conditionally independent given the class; real words are not independent, because order, phrases, and grammar connect them. Even so, the assumption makes estimation simple and data-efficient, and word frequencies can be strongly informative for spam. Additive smoothing prevents a word unseen in a class from giving that class a zero probability.

### 4. Logistic Regression and feature weights

Logistic Regression computes a weighted sum of input features and maps that score to a class probability. For a binary text classifier, a positive coefficient for a word pushes the score toward whichever class is encoded as positive; a negative coefficient pushes it away. Sorting coefficients by sign and magnitude helps inspect learned associations—for example, words such as “claim” may be associated with spam while ordinary conversational words may be associated with ham. These weights describe associations in the training data, not causal explanations, and correlated features can affect how weight is distributed.

### 5. Confusion matrix and metrics

For spam as the positive class, a confusion matrix contains **true positives (TP)**: spam correctly flagged; **false positives (FP)**: legitimate messages incorrectly flagged; **false negatives (FN)**: spam missed; and **true negatives (TN)**: legitimate messages correctly allowed. Precision is `TP/(TP+FP)`, the fraction of flagged messages that really are spam. Recall is `TP/(TP+FN)`, the fraction of all spam that was caught. F1 is `2 × precision × recall / (precision + recall)`, their harmonic mean. Accuracy is `(TP+TN)/(TP+FP+FN+TN)`.

Accuracy can hide poor minority-class performance. If 90% of messages are ham, a classifier that always predicts ham scores 90% accuracy but catches no spam. Spam precision, recall, F1, the confusion matrix, and the cost of each error provide a fuller assessment.

### 6. Handling class imbalance

**Class weights** increase the training penalty for mistakes on the underrepresented class. This can improve spam recall without changing the dataset, but may also increase false positives. **Oversampling** repeats or synthesizes minority-class examples; it gives the learner more minority signal but can overfit repeated examples or create unrealistic synthetic text. **Undersampling** removes some majority-class data, which can balance training but discards useful examples. **Decision-threshold adjustment** changes how much predicted spam probability is needed to flag a message; lowering the threshold generally catches more spam at the cost of more legitimate messages being flagged. These methods should be selected with validation data and an explicit error-cost preference, never by optimizing on the test set.

### 7. Case study: SMS spam filtering

Almeida, Gómez Hidalgo, and Silva analyzed the SMS Spam Collection, a public corpus of 5,574 messages: 4,827 ham and 747 spam. They evaluated numerous classifiers, including several Naive Bayes variants, Logistic Regression, linear SVM, SMO, decision trees, random forest, and nearest neighbors, with token-based text representations. They used a 30% training / 70% test protocol and reported spam caught, legitimate messages blocked, accuracy, and Matthews correlation. Logistic Regression with one tokenizer caught 95.48% of spam and achieved 97.59% accuracy, but blocked 2.09% of legitimate messages; SVM caught 83.10%, achieved 97.64% accuracy, and blocked only 0.18% of legitimate messages. Since false positives can hide wanted texts, the authors favored SVM despite its lower spam catch rate; this is a useful example of why accuracy alone cannot choose a spam filter. Their paper also emphasizes short messages, abbreviations, and data duplication as evaluation concerns.

## Part B – Practical

The scripts processed the UCI SMS Spam Collection, saved it as `dataset/sms_spam.csv`, removed missing text and normalized duplicates, and used a stratified 80/20 split with `random_state=7`. The result tables and examples below are taken from the generated `output.txt`.

### Results and task answers

#### Task 1: Explore

The source file contains 5,574 messages, with no blank or missing message text. It has 4,827 ham and 747 spam messages, so spam is `747/5574 = 13.4015%` of the corpus. The script identified 415 duplicate messages after normalizing case and repeated whitespace.

#### Task 2: Clean and split

After removing duplicates, 5,159 messages remain: 4,517 ham and 642 spam, for a 12.4443% spam share. The stratified split produced 4,127 training messages (12.4546% spam) and 1,032 test messages (12.4031% spam). Their proportions are close because `stratify=labels` distributes the classes in roughly their original shares.

#### Task 3: Five classifiers

| Pipeline | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| CountVectorizer + MultinomialNB | 0.9845 | 0.9828 | 0.8906 | 0.9344 |
| TfidfVectorizer + MultinomialNB | 0.9583 | 1.0000 | 0.6641 | 0.7981 |
| TF-IDF + LogisticRegression | 0.9690 | 0.9898 | 0.7578 | 0.8584 |
| TF-IDF + LogisticRegression, balanced | 0.9767 | 0.8824 | 0.9375 | 0.9091 |
| TF-IDF + English stopwords + balanced LogisticRegression | 0.9816 | 0.9360 | 0.9141 | 0.9249 |

The balanced Logistic Regression has the best spam recall, 0.9375. Count features work better than TF-IDF for MultinomialNB on this split: spam F1 is 0.9344 versus 0.7981, although both are the same model family.

#### Task 4: Comparison

The table above shows that class weighting improves recall but reduces spam precision for Logistic Regression. Counts plus MultinomialNB give the highest accuracy (0.9845) and F1 (0.9344) among the five; balanced TF-IDF Logistic Regression catches the highest share of spam.

#### Task 5: Confusion matrices

Matrices use rows as actual `[ham, spam]` and columns as predicted `[ham, spam]`.

| Model | Matrix | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|
| TF-IDF + LogisticRegression | `[[903, 1], [31, 97]]` | 903 | 1 | 31 | 97 |
| TF-IDF + LogisticRegression, balanced | `[[888, 16], [8, 120]]` | 888 | 16 | 8 | 120 |

#### Task 6: Metrics by hand for balanced Logistic Regression

`Precision = TP/(TP+FP) = 120/(120+16) = 0.882353`.

`Recall = TP/(TP+FN) = 120/(120+8) = 0.937500`.

`F1 = 2 × precision × recall/(precision+recall) = 0.909091`. These match the classification report after rounding.

#### Task 7: Class imbalance

The unweighted model catches 97 spam messages; the balanced model catches 120, or 23 more. It also produces 15 extra false alarms, increasing from 1 to 16, while reducing missed spam from 31 to 8.

#### Task 8: What the model learned

The strongest positive weights include `call`, `txt`, `stop`, `free`, `text`, `claim`, and `mobile`, which are plausible spam cues for this corpus. Strong negative weights include `me`, `my`, `that`, `it`, `ok`, `but`, and `come`, which fit conversational ham. `stop` can look surprising, but it appears in unsubscribe instructions common in promotional spam; the weight reflects a learned association, not that the word is always spam.

#### Task 9: Error analysis

The missed spam examples include promotions, a ringtone notice, a quiz message, and unusual or discussion-style spam; several do not use the familiar “win/free/claim” templates. False alarms include legitimate messages containing patterns such as “free call,” mentions of an SMS survey, and a request to call back. This suggests the word-based model sometimes relies on shared cue words without understanding the message’s full intent.

#### Task 10: New messages

| Example message (short description) | Expected label | Prediction | Spam probability |
|---|---|---|---:|
| Prize, cash, reply to claim | Spam | Spam | 0.974032 |
| Urgent account suspension and verification link | Spam | Spam | 0.650329 |
| Meeting for lunch | Ham | Ham | 0.057942 |
| Appointment confirmation | Ham | Ham | 0.212332 |
| Asking someone to call on arrival | Ham | Ham | 0.139504 |

All five predictions match the intended labels used when writing the examples. The urgent account message is the least certain because its spam probability is 0.650329; this is a model score, not a guarantee that a real message is spam.

### Phone spam-filter recommendation

For a phone filter on this split, I would start with CountVectorizer + MultinomialNB: it reached 98.45% accuracy, 98.28% spam precision, 89.06% recall, and 93.44% F1, while producing only two false alarms (derived from the 128 spam test messages and the reported precision/recall). Balanced Logistic Regression caught 23 more spam messages, but it caused 15 additional false alarms. For a phone inbox I consider a false alarm worse because a wanted message may be hidden or missed; if the filter sends suspected spam to a recoverable junk folder, the balanced model could be a reasonable alternative.

## References

1. Almeida, T. A., Gómez Hidalgo, J. M., & Silva, T. P. (2013). Towards SMS spam filtering: Results under a new dataset. *International Journal of Information Security Science, 2*(1). [Article PDF](https://dergipark.org.tr/tr/download/article-file/147938)
2. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. In *Proceedings of the 11th ACM Symposium on Document Engineering*, 259–262. [https://doi.org/10.1145/2034691.2034742](https://doi.org/10.1145/2034691.2034742)
3. scikit-learn developers. *train_test_split*. [API reference](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
4. scikit-learn developers. *Naive Bayes*. [User guide](https://scikit-learn.org/stable/modules/naive_bayes.html)
5. scikit-learn developers. *MultinomialNB*. [API reference](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html)
6. scikit-learn developers. *LogisticRegression*. [API reference](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
7. Google for Developers. *Classification: Accuracy, precision, recall, and related metrics*. [Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall)
8. Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5CC84](https://doi.org/10.24432/C5CC84)
