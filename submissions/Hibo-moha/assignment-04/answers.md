# Assignment 4 – Classical Classification

**Student:** Hibo Mohamed  
**GitHub Username:** Hibo-moha  
**Course:** NLP for Machine Learning Bootcamp

# Part A – Research

## 1. Supervised Text Classification

Supervised text classification is a machine learning task in which a model learns to assign predefined categories to text documents using examples that have already been labeled. During training, the model identifies patterns in the text and their relationship with the correct labels. After learning these patterns, it can predict the category of previously unseen messages or documents.

There are three common types of text classification:

| Type | Explanation | Real-life example |
|---|---|---|
| Binary classification | Assigns an input to one of two possible classes. | Classifying an SMS message as spam or ham. |
| Multiclass classification | Assigns an input to exactly one class from three or more possible classes. | Categorizing a news article as sports, politics, business or technology. |
| Multilabel classification | Assigns more than one label to a single input when multiple categories apply. | Tagging a news article with technology, business and education simultaneously. |

The main difference is the number of labels that an individual document can receive. Binary and multiclass classification select one category, while multilabel classification allows several categories to be assigned to the same document.

## 2. Train/Test Split and Stratification

A train/test split is the process of dividing a dataset into separate portions for model training and evaluation. The training set is used to teach the model, while the test set contains unseen examples used to measure how well the model generalizes to new data.

Stratification ensures that the training and testing sets maintain approximately the same class proportions as the original dataset. This is especially important when one class is less common than another, such as spam messages in an SMS dataset. In scikit-learn, the `stratify` parameter can be set to the target labels to achieve this distribution.

Duplicates should be removed before splitting because identical messages could appear in both training and testing sets. This creates data leakage: the model may recognize messages it has effectively already encountered, producing unrealistically high evaluation scores.

The test set must not influence model selection, feature engineering decisions or parameter tuning. If the test set is repeatedly used to make decisions, information about its examples indirectly influences the model development process, making the final evaluation less reliable. A separate validation set or cross-validation should be used for model selection, while the test set should remain untouched until final evaluation.

## 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem. It is commonly used for text classification because it works effectively with word-frequency features.

The algorithm calculates the probability that a document belongs to each available class using the prior probability of the class and the likelihood of observing its words within that class.

Its classification rule can be represented as:

P(Class | Document) ∝ P(Class) × P(Document | Class)

For a multinomial model, the document likelihood is calculated using word frequencies:

P(d | c) ∝ ∏ P(w | c)^count(w,d)

The word "naive" refers to the assumption that individual word occurrences are conditionally independent of one another when the class is known. In reality, words often depend on surrounding words and sentence context, so this assumption is not completely accurate.

Despite this simplification, Naive Bayes performs well because many classification tasks can be solved using the statistical patterns of individual words. For example, words such as "free", "claim", "prize" and "winner" may provide strong evidence that an SMS message is spam.

Multinomial Naive Bayes also uses smoothing, commonly Laplace smoothing, to prevent unseen words from receiving zero probability. This helps the classifier handle words that were not observed in a particular class during training.

## 4. Logistic Regression for Text Classification

Logistic Regression is a supervised learning algorithm that estimates the probability that an input belongs to a particular class. Although its name includes regression, it is widely used for classification problems.

For text classification, a vectorizer first converts messages into numerical features, such as word counts or TF-IDF values. Logistic Regression then learns a coefficient, or weight, for each feature and combines these values to calculate a classification score.

For binary classification, the model uses the sigmoid function:

P(y = 1 | x) = 1 / (1 + e^(-z))

where:

z = b + w1x1 + w2x2 + ... + wnxn

Here, the weights represent how strongly individual features influence the model's prediction.

A positive coefficient increases the predicted probability of the positive class, while a negative coefficient decreases it. A coefficient close to zero indicates a relatively weak contribution, assuming other features remain unchanged.

Feature weights can be inspected to understand what the model has learned. For example, if words such as "free", "claim" and "mobile" have large positive weights for spam, they are strong indicators of spam in the training data. Similarly, words such as "ok", "me" and "my" may receive negative weights and be associated more strongly with legitimate messages.

However, weights indicate learned statistical associations rather than proving that a particular word always identifies a class.

## 5. Classification Evaluation Metrics

A confusion matrix is a table that compares actual class labels with predicted class labels. In binary classification, it contains four possible outcomes:

| Outcome | Meaning |
|---|---|
| True Positive (TP) | An actual spam message correctly predicted as spam. |
| True Negative (TN) | An actual ham message correctly predicted as ham. |
| False Positive (FP) | An actual ham message incorrectly predicted as spam. |
| False Negative (FN) | An actual spam message incorrectly predicted as ham. |

Four important evaluation metrics can be calculated from these values.

**Precision**

Precision measures how many messages predicted as spam were actually spam.

Precision = TP / (TP + FP)

**Recall**

Recall measures how many actual spam messages the model successfully detected.

Recall = TP / (TP + FN)

**F1-score**

F1-score is the harmonic mean of precision and recall. It provides a balance between the two metrics.

F1 = 2 × (Precision × Recall) / (Precision + Recall)

**Accuracy**

Accuracy measures the proportion of all predictions that were correct.

Accuracy = (TP + TN) / (TP + TN + FP + FN)

Accuracy can be misleading when a dataset is imbalanced because a model may predict the majority class most of the time and still achieve a high accuracy score. For example, if 90% of messages are ham, a model that predicts every message as ham achieves 90% accuracy but fails to detect any spam.

Therefore, precision, recall and F1-score should also be considered when evaluating an imbalanced classification problem.

## 6. Methods for Handling Class Imbalance

Class imbalance occurs when one category contains significantly more examples than another. This can cause a classifier to favor the majority class and perform poorly when identifying minority-class examples.

Several methods can help address this problem.

### A. Class Weights

Class weighting assigns different importance to different categories during model training. A minority class receives a larger weight so that mistakes involving its examples have a greater influence on the learning process.

In scikit-learn, `class_weight="balanced"` automatically calculates weights inversely proportional to class frequencies.

**Trade-off:** It can improve minority-class recall without changing the original training dataset. However, it may increase false positives and reduce precision.

### B. Random Oversampling

Random oversampling increases the number of minority-class training examples by selecting existing examples with replacement.

For example, additional spam messages can be sampled until the training classes have more similar sizes.

**Trade-off:** It allows the model to learn more from minority-class examples, but repeating identical observations can increase the risk of overfitting.

### C. Random Undersampling

Random undersampling reduces the number of majority-class examples to make the class distribution more balanced.

For example, some ham messages can be removed from the training dataset.

**Trade-off:** It reduces training size and computational requirements, but useful information from the majority class may be lost.

### D. Synthetic Minority Oversampling (SMOTE)

SMOTE creates synthetic minority-class observations by interpolating between existing minority-class examples rather than simply copying them.

**Trade-off:** It can introduce additional training variation, but synthetic observations may not always represent realistic examples. Applying it directly to sparse text representations requires particular care.

### E. Decision Threshold Adjustment

A classification threshold determines when a predicted probability is sufficient to assign a message to the positive class. A binary classifier commonly uses 0.5 as its default probability threshold.

Lowering the threshold can increase spam recall because more messages are classified as spam. However, it may also increase false positives and reduce precision. Raising the threshold generally has the opposite effect.

Threshold selection should be performed using validation data rather than the final test set.

In practice, the most appropriate technique depends on the application, the distribution of the data and the cost of different classification errors.

## 7. Case Study: SMS Spam Filtering

A relevant research study is Almeida, Hidalgo and Silva's (2013) paper, *Towards SMS Spam Filtering: Results under a New Dataset*. The study investigates SMS spam classification and evaluates several established machine learning approaches.

### Dataset

The researchers used the SMS Spam Collection, which contained 5,574 real SMS messages:

| Category | Number of messages | Percentage |
|---|---:|---:|
| Ham | 4,827 | 86.60% |
| Spam | 747 | 13.40% |
| Total | 5,574 | 100% |

The dataset combined legitimate messages from research collections and spam messages collected from the Grumbletext website and an existing SMS spam corpus.

### Features and preprocessing

The researchers used the message content as the main source of classification features. They experimented with two tokenization approaches:

- Tokenizer 1 separated tokens while allowing recognition of parts of domain names and email addresses.
- Tokenizer 2 treated sequences separated by spaces and selected punctuation marks as tokens.

They also examined word-frequency patterns and information gain to identify informative terms. The study did not apply stop-word removal or stemming because earlier research suggested that these transformations could negatively affect spam-filtering performance.

### Models compared

The researchers evaluated several machine learning approaches, including:

- Naive Bayes variations.
- Logistic Regression.
- Linear Support Vector Machines.
- Multilayer Perceptron.
- Random Forest.
- K-Nearest Neighbors.
- Decision trees and other classifiers.

### Results

The experiment used 30% of the messages for training and the remaining 70% for testing. The researchers evaluated the models using spam caught, blocked ham, accuracy and Matthews Correlation Coefficient (MCC).

Two notable results were:

| Model | Spam caught | Ham blocked | Accuracy | MCC |
|---|---:|---:|---:|---:|
| Logistic Regression + Tokenizer 2 | 95.48% | 2.09% | 97.59% | 0.899 |
| SVM + Tokenizer 1 | 83.10% | 0.18% | 97.64% | 0.893 |

Although Logistic Regression detected more spam and achieved a slightly higher MCC, it incorrectly blocked more legitimate messages. The authors considered false positives particularly costly in spam filtering and identified SVM as the strongest overall baseline.

### Conclusion

This study demonstrates that text representation and the cost of classification errors are important when designing spam filters. It also shows why accuracy alone is insufficient for comparing classification systems. The findings are relevant to my practical assignment because my experiments also show a trade-off between detecting more spam and incorrectly identifying legitimate messages.

# Part B – Practical

## 1. Dataset Exploration

The original dataset contained 5,582 rows, with 20 missing text values and 430 duplicate-text entries identified during exploration. After normalizing the labels, the dataset contained 4,835 ham messages and 747 spam messages, meaning that approximately 13.38% of the original messages were spam.

## 2. Data Cleaning and Train/Test Split

I removed missing text values and duplicate messages, producing a cleaned dataset containing 5,151 messages. The dataset was divided using `test_size=0.2`, `random_state=7` and `stratify=y`, producing 4,120 training samples and 1,031 testing samples.

| Dataset | Total samples | Spam share |
|---|---:|---:|
| Training | 4,120 | 12.67% |
| Testing | 1,031 | 12.71% |

The spam percentages are close because stratification preserves approximately the original class distribution in both subsets. This provides a more representative evaluation of the model.

## 3. Five Classification Pipelines

I implemented five classification pipelines using CountVectorizer, TfidfVectorizer, Multinomial Naive Bayes and Logistic Regression. All five models used the same training and testing split to ensure a fair comparison.

The pipelines were:

1. CountVectorizer + MultinomialNB.
2. TfidfVectorizer + MultinomialNB.
3. TfidfVectorizer + LogisticRegression.
4. TfidfVectorizer + balanced LogisticRegression.
5. TfidfVectorizer with English stop-word removal + balanced LogisticRegression.

## 4. Model Comparison

The following table summarizes the evaluation results generated by my classification script.

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Count + Naive Bayes | 98.35% | 97.50% | 89.31% | 93.23% |
| TF-IDF + Naive Bayes | 95.34% | 100.00% | 63.36% | 77.57% |
| TF-IDF + Logistic Regression | 96.99% | 99.02% | 77.10% | 86.70% |
| Balanced Logistic Regression | 98.16% | 93.75% | 91.60% | 92.66% |
| Balanced Logistic Regression + Stop Words | 97.77% | 92.19% | 90.08% | 91.12% |

Model 4 achieved the highest spam recall of 91.60%, meaning it detected the largest proportion of actual spam messages. CountVectorizer performed better than TF-IDF with Naive Bayes on this split because its spam F1-score was 93.23%, compared with 77.57% for TF-IDF.

## 5. Confusion Matrices

The following confusion matrices were generated for models 3 and 4. The class order is ham followed by spam.

**Model 3 – TF-IDF + Logistic Regression**

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 899 | 1 |
| Spam | 30 | 101 |

- True Negative (TN): 899
- False Positive (FP): 1
- False Negative (FN): 30
- True Positive (TP): 101

**Model 4 – TF-IDF + Balanced Logistic Regression**

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 892 | 8 |
| Spam | 11 | 120 |

- True Negative (TN): 892
- False Positive (FP): 8
- False Negative (FN): 11
- True Positive (TP): 120

Model 4 detected more spam messages than Model 3, but it also produced more false alarms.

## 6. Manual Metric Calculations

Using Model 4's confusion matrix:

TP = 120, FP = 8, FN = 11, TN = 892.

**Precision**

Precision = TP / (TP + FP)

= 120 / (120 + 8)

= 120 / 128

= **0.9375 (93.75%)**

**Recall**

Recall = TP / (TP + FN)

= 120 / (120 + 11)

= 120 / 131

= **0.9160 (91.60%)**

**F1-score**

F1 = 2 × (Precision × Recall) / (Precision + Recall)

= 2 × (0.9375 × 0.9160) / (0.9375 + 0.9160)

= **0.9266 (92.66%)**

These manually calculated results match the corresponding precision, recall and F1 values in the classification report.

## 7. Class Imbalance Comparison

I compared the normal Logistic Regression model (Model 3) with the balanced Logistic Regression model (Model 4). Model 3 detected 101 spam messages, while Model 4 detected 120, meaning that class weighting helped identify 19 additional spam messages.

However, false positives increased from 1 to 8, producing 7 additional false alarms. The results demonstrate that balancing class weights improved spam detection at the cost of some precision.

## 8. What the Model Learned

I inspected the coefficients of Model 4 to identify the words with the strongest positive and negative weights.

**Top 10 positive weights (Spam indicators):**

| Word | Weight |
|---|---:|
| call | 5.0069 |
| txt | 4.8318 |
| text | 3.6146 |
| free | 3.4710 |
| claim | 3.2631 |
| stop | 3.2196 |
| reply | 3.1988 |
| mobile | 3.1588 |
| www | 3.1506 |
| 150p | 2.9601 |

**Top 10 negative weights (Ham indicators):**

| Word | Weight |
|---|---:|
| me | -2.9767 |
| my | -2.6248 |
| ok | -2.0668 |
| that | -1.9079 |
| lt | -1.8808 |
| gt | -1.8742 |
| come | -1.7683 |
| it | -1.6595 |
| can | -1.6399 |
| how | -1.6125 |

Most of the results make sense because words such as "free", "claim" and "call" are commonly associated with promotional messages. However, `lt` and `gt` are surprising because they may represent HTML-related text artifacts rather than meaningful conversational words.

## 9. Error Analysis

I examined five missed spam messages and five false alarms produced by Model 4.

**Missed spam messages:**

- ringtoneking 84484
- Sorry I missed your call let's talk when you have the time.
- dating:i have had two of these...
- 2/2 146tf150p
- Goal! Arsenal 4 (Henry, 7 v Liverpool 2...)

One pattern is that some spam messages contain unusual numbers, short codes, sports-related content or ordinary conversational language. These messages may lack the typical promotional vocabulary that the model learned during training.

**False alarms:**

- Host-based IDPS for linux systems.
- Have you heard from this week?
- Why didn't u call on your lunch?
- I liked the new mobile.
- Waiting for your call.

A common pattern is the presence of words such as "call" and "mobile", which the model associates with spam. However, these words can also appear naturally in legitimate conversations, resulting in incorrect predictions.

## 10. Predictions on New Messages

I tested Model 4 using five newly written SMS messages.

| New message | Predicted class | Spam probability |
|---|---|---:|
| Congratulations! You have won a free prize. Call now! | Spam | 97.85% |
| URGENT! Claim your free cash reward by clicking this link. | Spam | 96.49% |
| Hey, are we meeting tomorrow at the library? | Ham | 5.02% |
| Please send me the assignment notes when you are free. | Ham | 33.06% |
| You have been selected for a free vacation. Reply WIN now! | Spam | 97.57% |

The model correctly identified all five messages according to their intended categories. However, the fourth message had a spam probability of 33.06%, showing some uncertainty because it contains the word "free", which the model associates with spam.

## Model Selection for a Phone Spam Filter

I would choose Model 4, TF-IDF with balanced Logistic Regression, for a phone spam filter because it achieved the highest spam recall of 91.60% among the five models. It successfully detected 120 of the 131 spam messages, compared with only 101 detected by normal Logistic Regression. Although it produced eight false alarms, it missed only 11 spam messages. For this application, I consider missed spam more harmful because fraudulent or phishing messages may reach users and expose them to financial or privacy risks. However, legitimate messages should not be permanently deleted, so a practical phone filter should place suspected spam in a separate folder where users can review it.

# References

1. Almeida, T. A., Hidalgo, J. M. G., & Silva, T. P. (2013). Towards SMS Spam Filtering: Results under a New Dataset. *International Journal of Information Security Science, 2*(1), 1–18. https://dergipark.org.tr/en/pub/ijiss/article/167834

2. Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering: New Collection and Results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259–262. https://doi.org/10.1145/2034691.2034742

3. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media. https://www.nltk.org/book/

4. McCallum, A., & Nigam, K. (1998). A Comparison of Event Models for Naive Bayes Text Classification. *AAAI Workshop on Learning for Text Categorization*.

5. Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). Tackling the Poor Assumptions of Naive Bayes Text Classifiers. *Proceedings of the Twentieth International Conference on Machine Learning*, 616–623.

6. UCI Machine Learning Repository. (2012). *SMS Spam Collection*. https://archive.ics.uci.edu/dataset/228/sms+spam+collection

7. Scikit-learn Developers. (2026). *LogisticRegression Documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

8. Scikit-learn Developers. (2026). *Train-Test Split Documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html

9. Scikit-learn Developers. (2026). *Tuning the Decision Threshold for Class Prediction*. https://scikit-learn.org/stable/modules/classification_threshold.html

10. Google for Developers. *Classification: Accuracy, Recall, Precision, and Related Metrics*. https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall

11. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research, 16*, 321–357.