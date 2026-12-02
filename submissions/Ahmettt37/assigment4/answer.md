# Part A – Research

## 1. Supervised Text Classification

Supervised text classification is a machine learning task in which a computer learns to assign predefined categories to text using examples that have already been labeled by humans or another reliable process. Each training example contains two main parts: an input text and its correct category. During training, the algorithm identifies patterns in the text that are associated with each category. After learning these patterns, the model can predict labels for new, previously unseen documents.

Text classification is widely used in email filtering, sentiment analysis, news categorization, customer support systems, and content moderation (Jurafsky & Martin, 2026).

There are three common classification settings:

| Type | Explanation | Real-life example |
|---|---|---|
| Binary classification | Assigns each text to one of two possible classes. | An SMS filter classifies a message as either spam or ham (legitimate). |
| Multiclass classification | Assigns each text to exactly one class from three or more possible classes. | A news application classifies an article as sports, politics, business, or technology. |
| Multilabel classification | Allows one text to receive several labels at the same time. | A customer support message may receive both "billing problem" and "technical support" labels. |

The important difference is that binary and multiclass classification normally select one class for each input, whereas multilabel classification can assign multiple categories to the same text. For example, a message about a delayed payment and a broken mobile application may need two support labels rather than only one.

## 2. Train/Test Split and Stratification

A train/test split divides a dataset into two separate groups. The training set is used to teach the model patterns from labeled examples. The test set is kept separate and used to estimate how well the trained model performs on data it has not previously encountered.

For example, if a dataset contains 1,000 messages and the test size is 20%, approximately 800 messages are used for training and 200 for testing. A fixed random state makes the split reproducible, meaning the same split can be generated again when the same data and settings are used.

Stratification is a splitting method that attempts to preserve the original class proportions in both subsets. This is particularly useful when one class is much smaller than another. For example, if 12% of all messages are spam, stratification attempts to keep approximately 12% spam in both the training and testing sets. Scikit-learn provides this functionality through the `stratify` parameter of `train_test_split` (Scikit-learn, n.d.-a).

Duplicates should be identified and removed before splitting because identical messages can otherwise appear in both training and testing sets. If the model has already learned an exact message from the training set, predicting the duplicate in the test set is not a fair measure of its ability to generalize to new messages. This can produce an overly optimistic evaluation. Research on SMS spam datasets also highlights the importance of checking duplicate and near-duplicate messages when evaluating spam classifiers (Almeida et al., 2013).

The test set must not influence model selection, feature selection, threshold decisions, or parameter tuning. Repeatedly checking test results and changing the model based on them allows information from the test set to influence development. This is called data leakage and can make the reported performance look better than the model's true performance on future data. Model choices should instead be made using training data and, where appropriate, a separate validation set. The test set should be used for the final evaluation (Scikit-learn, n.d.-b).

## 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm commonly used for text classification. It applies Bayes' theorem to estimate which class is most likely to have generated a document. In text classification, a document is usually represented by word counts, meaning the model considers how frequently each vocabulary word appears in the message.

For example, an SMS containing words such as "free", "winner", and "claim" may receive a higher spam probability if these words occur frequently in spam messages in the training data.

The classifier estimates the probability of a class given the words in a document. It combines the prior probability of the class with the probabilities of the observed words under that class. The class with the highest estimated posterior probability is selected.

The term "naive" refers to the conditional independence assumption. The model assumes that individual word occurrences are independent of one another once the class is known. In real language, this assumption is usually not completely true. For example, words such as "credit" and "card" often occur together, and their meanings can depend on their relationship.

Despite this simplification, Naive Bayes can work well for text classification. It is computationally efficient, can handle large vocabularies, and can learn useful statistical patterns from relatively small training datasets. Word frequency often provides enough information to distinguish categories even when the independence assumption is imperfect. McCallum and Nigam (1998) compared different Naive Bayes event models and found that the multinomial model often performed particularly well with larger vocabularies.

One limitation is that the model does not fully understand sentence meaning, word order, sarcasm, or context. It makes predictions using learned word statistics rather than human-like language understanding.

## 4. Logistic Regression for Text Classification

Logistic Regression is a supervised learning algorithm that estimates the probability that an input belongs to a particular class. Although its name contains the word "regression", it is widely used for classification problems.

Before classification, text must be converted into numerical features. For example, CountVectorizer can represent a message using word counts, while TfidfVectorizer represents words using TF-IDF values. Each word or other text feature becomes a numerical input to the classifier.

Logistic Regression multiplies each feature by a learned weight and adds the results together with an intercept. For binary classification, this score is passed through the sigmoid function to produce a probability between 0 and 1. The model then uses a decision threshold to choose a class. With the usual threshold of 0.5, a probability at or above 0.5 is assigned to the positive class.

Feature weights help explain what the model has learned:

- A positive weight pushes the prediction toward the positive class.
- A negative weight pushes the prediction toward the negative class.
- A larger absolute weight indicates a stronger contribution to the model's decision, assuming comparable feature scaling and other conditions.

For example, in an SMS spam classifier where spam is the positive class, a large positive weight for the word "claim" suggests that this feature provides evidence for spam. A negative weight for "meeting" may suggest evidence for legitimate messages.

Inspecting the largest positive and negative weights is one way to understand which words influence the classifier. However, a weight does not prove that a word always indicates a particular class. Its meaning depends on the dataset, feature representation, other features, and model configuration. Jurafsky and Martin (2026) explain that feature weights provide a useful way to interpret the role of individual features in Logistic Regression.

## 5. Precision, Recall, F1 and Accuracy

A confusion matrix compares a classifier's predictions with the actual labels. In binary classification, its four possible outcomes are:

| Actual / Predicted | Predicted Spam | Predicted Ham |
|---|---|---|
| Actual Spam | True Positive (TP) | False Negative (FN) |
| Actual Ham | False Positive (FP) | True Negative (TN) |

The four outcomes have the following meanings:

- **True Positive (TP):** A spam message correctly identified as spam.
- **False Positive (FP):** A legitimate message incorrectly classified as spam.
- **False Negative (FN):** A spam message incorrectly classified as legitimate.
- **True Negative (TN):** A legitimate message correctly identified as legitimate.

Four important evaluation metrics can be calculated from these values.

### Accuracy

Accuracy measures the proportion of all predictions that are correct.

Accuracy = (TP + TN) / (TP + TN + FP + FN)

A high accuracy means that the classifier correctly predicts a large proportion of all examples.

### Precision

Precision measures how many messages predicted as spam are actually spam.

Precision = TP / (TP + FP)

High precision means that the classifier produces relatively few false alarms.

### Recall

Recall measures how many actual spam messages the classifier successfully identifies.

Recall = TP / (TP + FN)

High recall means that the classifier misses relatively few spam messages.

### F1-score

F1 is the harmonic mean of precision and recall. It provides a single measure that balances these two metrics.

F1 = 2 × (Precision × Recall) / (Precision + Recall)

Accuracy can be misleading when a dataset is imbalanced because it may hide poor performance on the minority class. For example, imagine a dataset containing 950 legitimate messages and only 50 spam messages. A classifier that predicts every message as legitimate achieves 95% accuracy, even though it detects none of the spam. Therefore, precision, recall, F1, and the confusion matrix should also be examined when evaluating imbalanced classification tasks (He & Garcia, 2009; Scikit-learn, n.d.-c).

## 6. Methods for Handling Class Imbalance

Class imbalance occurs when one class has significantly more examples than another. In SMS spam classification, legitimate messages are often much more common than spam messages. A model trained on imbalanced data may become biased toward the majority class and fail to identify enough minority-class examples.

Several methods can help address this problem.

### 6.1 Class Weights

Class weighting changes how strongly the learning algorithm penalizes mistakes involving different classes. A larger weight can be assigned to the minority class so that errors on that class have a greater influence during training.

For example, Logistic Regression in Scikit-learn supports `class_weight="balanced"`. This automatically assigns weights inversely related to the class frequencies in the training data.

**Trade-off:** Class weighting can improve minority-class recall, but it may also increase false positives and reduce precision. A spam filter may catch more spam but incorrectly send more legitimate messages to the spam folder.

### 6.2 Oversampling

Oversampling increases the representation of the minority class in the training data. One simple approach is random oversampling, which duplicates existing minority-class examples. Other techniques, such as Synthetic Minority Over-sampling Technique (SMOTE), create synthetic examples based on minority-class observations.

**Trade-off:** Oversampling can help the model learn more about the minority class. However, duplicating examples may encourage overfitting, while synthetic examples may not always represent realistic data. Oversampling must be applied only to the training data, not to the test data.

### 6.3 Undersampling

Undersampling reduces the number of majority-class examples. For example, some legitimate messages may be removed from the training set to make the class distribution more balanced.

**Trade-off:** Undersampling can reduce the majority-class influence and make training faster. However, it may remove useful information from the majority class, resulting in weaker predictions for legitimate messages.

### 6.4 Changing the Decision Threshold

A classifier that produces probabilities does not always need to use 0.5 as its decision threshold. The threshold can be changed according to the application's requirements.

For example, lowering the spam threshold may cause the model to classify more messages as spam. This can increase recall because fewer spam messages are missed. However, it may also increase false positives and reduce precision. Raising the threshold generally makes the classifier more cautious about labeling a message as spam.

**Trade-off:** The threshold determines the balance between catching more spam and avoiding false alarms. It should be selected using validation data and the real costs of different errors, not by repeatedly adjusting it against the test set.

These methods are not interchangeable in every situation. The most appropriate approach depends on the dataset, the learning algorithm, and the consequences of classification errors. He and Garcia (2009) discuss the broader challenges of imbalanced learning, including sampling methods, cost-sensitive learning, and evaluation measures.

## 7. Case Study: SMS Spam Filtering

A relevant research study is "Towards SMS Spam Filtering: Results under a New Dataset" by Almeida, Hidalgo, and Silva (2013). The research investigates the difficulty of detecting unwanted SMS messages and introduces a public, real-world SMS collection for evaluating spam-filtering methods.

### Dataset

The researchers present an SMS spam collection containing real, non-encoded text messages. The collection was developed to support research because publicly available SMS spam datasets were limited. SMS messages are often short and contain abbreviations, informal language, and unusual expressions, which make automatic classification difficult.

The research also examines whether the collection contains duplicated messages from previously available datasets. This is important because duplicates can make a classifier's evaluation appear more successful than it really is.

### Features and Models

The study investigates content-based SMS spam filtering. In this approach, the text content of each message provides information for deciding whether it is spam or legitimate. The paper compares several established machine learning techniques rather than relying on only one classifier.

The article's abstract does not provide a complete feature-by-feature specification or all numerical results. Therefore, it is important not to invent exact feature settings or performance scores that cannot be verified from the available paper information.

### Results

The authors report that Support Vector Machines (SVM) outperformed the other evaluated classifiers in their experiments. They consequently identify SVM as a useful baseline for further SMS spam-filtering research.

### Importance of the Study

This study demonstrates that building a useful spam filter requires more than choosing a machine learning algorithm. Dataset quality, duplicate detection, message characteristics, and fair evaluation all matter. It also shows why different classifiers should be compared using the same data and evaluation procedure.

The study is relevant to my practical assignment because I also trained and compared several classifiers on an SMS spam dataset. My experiments used CountVectorizer, TF-IDF, Multinomial Naive Bayes, and Logistic Regression. The research paper used a broader comparison that included SVM, illustrating that model performance depends on the dataset and experimental design.

## References

1. Almeida, T., Hidalgo, J. M. G., & Silva, T. (2013). *Towards SMS Spam Filtering: Results under a New Dataset*. International Journal of Information Security Science, 2(1). https://dergipark.org.tr/en/pub/ijiss/article/167834

2. He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239

3. Jurafsky, D., & Martin, J. H. (2026). *Speech and Language Processing* (3rd ed. draft), Chapter 4: Logistic Regression and Text Classification. Stanford University. https://web.stanford.edu/~jurafsky/slp3/4.pdf

4. McCallum, A., & Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*. https://www.cse.iitb.ac.in/~soumen/readings/papers/McCallumN1998event.pdf

5. Scikit-learn Developers. (n.d.-a). *train_test_split*. Scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html

6. Scikit-learn Developers. (n.d.-b). *Common pitfalls and recommended practices: Data leakage*. Scikit-learn documentation. https://scikit-learn.org/stable/common_pitfalls.html

7. Scikit-learn Developers. (n.d.-c). *Confusion matrix*. Scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html




# Part B – Practical

## Task 1: Explore

The cleaned dataset contains 5,140 messages: 4,498 ham messages and 642 spam messages. Spam represents approximately 12.49% of the cleaned dataset. The original number of rows, missing text values, and duplicate messages should be taken from the output of `data_processing_practice.py` before cleaning.

## Task 2: Clean and Split

After cleaning, the dataset contained 5,140 messages. I divided the data into 4,112 training messages and 1,028 testing messages using `test_size=0.2`, `random_state=7`, and `stratify=y`. The spam shares were 12.50% in the training set and 12.45% in the test set. These percentages are close because stratification preserves approximately the same class distribution in both sets.

## Task 3: Five Pipelines

I trained five pipelines using the same training and testing sets. The models used CountVectorizer with Multinomial Naive Bayes, TF-IDF with Multinomial Naive Bayes, and three Logistic Regression configurations. The classification reports show that Model 4 achieved the highest spam recall, at 92.97%.

## Task 4: Model Comparison

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Model 1: Count + Naive Bayes | 98.54% | 97.48% | 90.62% | 93.93% |
| Model 2: TF-IDF + Naive Bayes | 95.62% | 100.00% | 64.84% | 78.67% |
| Model 3: TF-IDF + Logistic Regression | 96.50% | 98.94% | 72.66% | 83.78% |
| Model 4: Balanced Logistic Regression | 98.05% | 91.54% | 92.97% | 92.25% |
| Model 5: Stop Words + Balanced Logistic Regression | 97.86% | 91.41% | 91.41% | 91.41% |

Model 4 achieved the best spam recall at 92.97%. CountVectorizer performed better than TF-IDF with Naive Bayes on this split because its spam recall was 90.62%, compared with 64.84% for TF-IDF.

## Task 5: Confusion Matrices

**Model 3:**

```text
[[899   1]
 [ 35  93]]
```

- TN = 899
- FP = 1
- FN = 35
- TP = 93

**Model 4:**

```text
[[889  11]
 [  9 119]]
```

- TN = 889
- FP = 11
- FN = 9
- TP = 119

Model 4 correctly identified more spam messages than Model 3. However, it also classified more legitimate ham messages as spam.

## Task 6: Metrics by Hand

Using Model 4:

**Precision:**

```text
TP / (TP + FP)
119 / (119 + 11)
= 119 / 130
= 0.9154
```

**Recall:**

```text
TP / (TP + FN)
119 / (119 + 9)
= 119 / 128
= 0.9297
```

**F1-score:**

```text
2 × (Precision × Recall) / (Precision + Recall)

2 × (0.9154 × 0.9297) / (0.9154 + 0.9297)
= 0.9225
```

The manually calculated values match the Model 4 classification report: precision 0.9154, recall 0.9297, and F1-score 0.9225.

## Task 7: Class Imbalance

Model 3 correctly detected 93 spam messages, while Model 4 detected 119. Therefore, the balanced model caught 26 additional spam messages. However, false alarms increased from 1 to 11, meaning it caused 10 additional false alarms.

## Task 8: What the Model Learned

The strongest positive words included `call`, `txt`, `text`, `uk`, `reply`, `www`, `free`, `stop`, `150p`, and `claim`. These words make sense because they commonly appear in promotional messages, paid text services, and spam offers. The strongest negative words included `me`, `my`, `ok`, `that`, `it`, `am`, `come`, `can`, `but`, and `da`, which are more commonly associated with ordinary conversations. These results show how the model uses word weights to distinguish spam from ham.

## Task 9: Error Analysis

The missed spam messages included sports information, ringtone promotions, quiz messages, and a complaint about an unexpected phone bill. Some of these messages look like ordinary conversations or contain unusual wording, which may make them difficult to recognize as spam. The false alarms included ordinary personal messages, an account balance notification, a technical topic, and a question about lunch. Some legitimate messages contain words or patterns that the model has learned to associate with spam, causing incorrect predictions.

## Task 10: New Messages

I tested five new messages: three intended spam messages and two intended ham messages.

| Message | Expected Type | Prediction | Spam Probability |
|---|---|---|---:|
| Congratulations! You have won a free prize. Call now to claim. | Spam | Spam | 99.18% |
| URGENT! You have been selected for a cash reward. Reply WIN. | Spam | Spam | 95.71% |
| Hey, are we meeting at the library this afternoon? | Ham | Ham | 7.27% |
| I am on my way home. See you soon. | Ham | Ham | 1.94% |
| You have been selected for a special offer. Click here to claim. | Spam | Spam | 84.53% |

All five predictions matched the intended types of the messages. The third spam message had the lowest spam probability among the three spam examples, at 84.53%, but the model still classified it as spam. These results are encouraging, although five examples are not enough to prove that the model will always classify new messages correctly.

## Final Recommendation

I would choose Model 4, the TF-IDF and balanced Logistic Regression pipeline, for a phone spam filter. It achieved 92.97% spam recall and detected 119 spam messages, compared with only 93 detected by Model 3. However, Model 4 also produced 11 false alarms instead of 1, so some legitimate messages could be incorrectly placed in the spam folder. I believe a false alarm can be more harmful when it hides an important personal or financial message, so a phone should place suspicious messages in a reviewable spam folder rather than permanently deleting them. Model 4 is a good choice when detecting more spam is important, provided that users can recover messages classified incorrectly.
