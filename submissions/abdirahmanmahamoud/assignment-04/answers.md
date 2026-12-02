# Assignment 4 – Classical Classification

**Student:** Abdirahman Mahamoud  
**Course:** NLP for Machine Learning Bootcamp  
**Assignment:** 04 – Classical Classification

---

# Part A – Research

## 1. Supervised Text Classification

Supervised text classification is a machine learning task in which a computer learns to assign predefined categories to text documents using examples that have already been labeled by humans. During training, the model learns patterns between the words in a message and its correct category. After training, it can predict the category of new, unseen text.

There are three common types of text classification:

| Type                      | Explanation                                                            | Real-life example                                                       |
| ------------------------- | ---------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Binary classification     | Assigns text to one of two possible classes.                           | Detecting whether an SMS is spam or legitimate (ham).                   |
| Multiclass classification | Assigns text to exactly one class from three or more possible classes. | Classifying news articles as sports, politics, business, or technology. |
| Multilabel classification | Assigns one or more labels to the same text.                           | A news article can be labeled both technology and business.             |

For example, in SMS spam detection, a model receives a message and predicts whether it belongs to the spam or ham category. This is binary classification because there are only two possible outcomes.

## 2. Train/Test Split and Stratification

A train/test split is a method of dividing a dataset into two separate groups. The training set is used to teach the machine learning model, while the test set is used to evaluate how well the trained model performs on messages it has not seen before.

A common approach is to use 80% of the data for training and 20% for testing.

**Stratification** ensures that the proportions of each class remain approximately the same in both sets. For example, if spam represents 12.5% of the complete dataset, stratification attempts to maintain approximately the same percentage in the training and test sets.

Duplicate messages should be removed before splitting because identical messages could appear in both sets. This creates data leakage and may make the model appear more accurate than it really is because it has already encountered the same information during training.

The test set must never influence model selection, feature selection, or parameter tuning. Otherwise, the model indirectly learns information from the data that is supposed to provide an independent evaluation. Model choices should be made using training data and, when necessary, a separate validation set.

In this assignment, the following settings are used:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)
```

## 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic machine learning algorithm commonly used for text classification. It calculates the probability that a document belongs to a particular class based on the words it contains.

The algorithm uses Bayes' theorem:

\[
P(C|D)=\frac{P(D|C)P(C)}{P(D)}
\]

Where:

- \(P(C|D)\) is the probability of a class given a document.
- \(P(D|C)\) is the probability of observing the document given the class.
- \(P(C)\) is the prior probability of the class.
- \(P(D)\) is the probability of observing the document.

The word _naive_ refers to the assumption that features (words) are conditionally independent of one another given the class. In reality, words are related and their meanings often depend on surrounding words.

For example, the words "free" and "prize" may frequently appear together in spam messages. Naive Bayes treats their occurrences as conditionally independent when calculating the class probability.

Despite this simplified assumption, Multinomial Naive Bayes often performs well in text classification because individual word frequencies provide useful information about document categories. It is computationally efficient and works particularly well with sparse word-count representations.

Eyheramendy, Lewis, and Madigan (2003) studied probabilistic models for text categorization and found that simplifying assumptions in Naive Bayes do not necessarily cause a major reduction in classification performance.

## 4. Logistic Regression

Logistic Regression is a supervised machine learning algorithm that predicts the probability of a class using a mathematical function called the logistic or sigmoid function.

Although its name contains the word regression, it is widely used for classification problems.

For binary classification, the sigmoid function is:

\[
P(y=1|x)=\frac{1}{1+e^{-z}}
\]

Where:

\[
z=w_0+w_1x_1+w_2x_2+\cdots+w_nx_n
\]

Here:

- \(w_0\) is the intercept.
- \(w_i\) represents the weight of a feature.
- \(x_i\) represents a feature value.
- The output is a probability between 0 and 1.

In text classification, words are converted into numerical features using methods such as TF-IDF.

The model learns a weight for each word:

- A positive weight increases the model's tendency to predict spam.
- A negative weight increases its tendency to predict ham.
- A weight close to zero has relatively little influence.

For example, words such as "prize", "winner", and "claim" might receive positive weights if they frequently occur in spam messages.

Feature weights can be inspected to understand which words influence the model's predictions. However, a large positive weight does not automatically mean that a word causes spam; it only indicates an association learned from the training data.

Scikit-learn provides the `coef_` attribute for examining Logistic Regression feature coefficients.

## 5. Precision, Recall, F1 and Accuracy

A confusion matrix is a table used to compare actual labels with predicted labels. In binary SMS classification, spam is treated as the positive class and ham as the negative class.

The four outcomes are:

| Outcome             | Meaning                            |
| ------------------- | ---------------------------------- |
| True Positive (TP)  | Spam correctly predicted as spam.  |
| False Positive (FP) | Ham incorrectly predicted as spam. |
| False Negative (FN) | Spam incorrectly predicted as ham. |
| True Negative (TN)  | Ham correctly predicted as ham.    |

The main evaluation metrics are:

**Accuracy**

Accuracy measures the proportion of all predictions that are correct.

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

**Precision**

Precision measures how many messages predicted as spam are actually spam.

\[
Precision=\frac{TP}{TP+FP}
\]

**Recall**

Recall measures how many actual spam messages the model successfully identifies.

\[
Recall=\frac{TP}{TP+FN}
\]

**F1-score**

F1 combines precision and recall using their harmonic mean.

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

Accuracy can be misleading when a dataset is imbalanced because a model can achieve high accuracy by predicting the majority class most of the time.

For example, if 90% of messages are ham, a model that predicts every message as ham can achieve 90% accuracy while detecting none of the spam messages.

Therefore, precision, recall, and F1 are important when evaluating models on imbalanced datasets.

## 6. Methods for Handling Class Imbalance

Class imbalance occurs when one category contains significantly more examples than another. In SMS spam detection, legitimate messages are usually much more common than spam messages.

Several methods can help address this problem.

### 6.1 Class Weights

Class weighting assigns different importance to different classes during model training.

For example, `class_weight="balanced"` in Scikit-learn automatically gives greater importance to the minority class.

**Advantage:** It encourages the model to pay more attention to spam messages without changing the original dataset.

**Trade-off:** It may increase spam recall but also produce more false positives, incorrectly identifying legitimate messages as spam.

### 6.2 Oversampling

Oversampling increases the number of minority-class examples in the training data.

For example, spam messages can be duplicated or additional synthetic examples can be generated using techniques such as SMOTE.

**Advantage:** The model receives more examples of the minority class and may learn its patterns better.

**Trade-off:** Random duplication can cause overfitting, while synthetic examples may introduce unrealistic patterns. Resampling must only be applied to training data.

### 6.3 Undersampling

Undersampling reduces the number of examples from the majority class.

For example, some ham messages can be removed to make the training classes more balanced.

**Advantage:** It reduces the dominance of the majority class and can make training faster.

**Trade-off:** Removing too many legitimate messages can cause the model to lose useful information.

### 6.4 Changing the Decision Threshold

A classification model can use a probability threshold to decide whether a message is spam.

The default binary classification threshold is often 0.5. Lowering the threshold makes it easier for a message to be classified as spam.

**Advantage:** A lower threshold can increase spam recall and reduce missed spam messages.

**Trade-off:** It can also increase false positives and reduce precision.

The threshold should be selected using validation data according to the costs of different classification errors.

Carvalho, Pinho, and Brás (2025) review different resampling approaches and explain that no single resampling method performs best in every imbalanced classification problem.

## 7. Case Study: SMS Spam Detection

A relevant research study is:

**Almeida, Hidalgo, and Yamakami (2011), "Contributions to the Study of SMS Spam Filtering: New Collection and Results."**

The researchers introduced the SMS Spam Collection, a public dataset containing 5,574 real English SMS messages collected for spam-filtering research.

### Dataset

The dataset contains two categories:

- Ham: legitimate SMS messages.
- Spam: unwanted or fraudulent SMS messages.

The messages were collected from several sources, including the Grumbletext website and the NUS SMS Corpus.

### Features

The research focuses on the actual text content of SMS messages. Words and their occurrences provide information that can help distinguish spam messages from legitimate communication.

Text-based features are particularly important because SMS messages are short and often contain abbreviations and informal language.

### Models Compared

The researchers compared several established machine learning classification methods, including Support Vector Machines and other traditional classifiers.

### Results

The study reported that Support Vector Machines outperformed the other evaluated classifiers. The authors suggested using SVM as a baseline for future SMS spam-filtering research.

The study demonstrates that traditional machine learning algorithms can effectively classify SMS messages using their text content.

One limitation is that the paper's abstract does not provide the complete numerical results for every classifier, so exact performance figures should not be inferred from the abstract.

**Why this study is relevant:** It uses the same SMS Spam Collection dataset family as this assignment and demonstrates how classical machine learning can be applied to real-world spam detection.

---

# Part B – Practical

## 1. Explore the Dataset

The dataset was explored using Pandas to identify the number of rows, missing messages, duplicate messages, and the distribution of labels.

The initial dataset contained 5,562 messages before duplicate removal. After cleaning and removing duplicates, the dataset contained 5,140 messages.

The final label distribution was:

| Label | Messages |
| ----- | -------: |
| Ham   |    4,498 |
| Spam  |      642 |
| Total |    5,140 |

The spam percentage was calculated as:

\[
Spam\ Share=\frac{642}{5140}\times100=12.5\%
\]

This shows that the dataset is imbalanced because legitimate messages represent a much larger proportion than spam messages.

## 2. Clean and Split the Dataset

The processing script removed rows with missing text and duplicate messages. It also normalized whitespace and decoded HTML entities before saving the cleaned dataset.

The final cleaned dataset contains 5,140 messages and no missing text values.

The classifier script uses an 80/20 train/test split with `random_state=7` and stratification on the label. Stratification keeps the spam and ham proportions approximately equal in both sets, making the evaluation more representative.

**Actual training and test results:**

- Training rows: [INSERT FROM OUTPUT]
- Test rows: [INSERT FROM OUTPUT]
- Training spam share: [INSERT FROM OUTPUT]
- Test spam share: [INSERT FROM OUTPUT]

## 3. Train Five Classification Pipelines

Five machine learning pipelines were implemented using Scikit-learn.

| Model   | Feature extraction             | Classifier                                     |
| ------- | ------------------------------ | ---------------------------------------------- |
| Model 1 | CountVectorizer                | MultinomialNB                                  |
| Model 2 | TfidfVectorizer                | MultinomialNB                                  |
| Model 3 | TfidfVectorizer                | LogisticRegression                             |
| Model 4 | TfidfVectorizer                | LogisticRegression with balanced class weights |
| Model 5 | TF-IDF with English stop words | LogisticRegression with balanced class weights |

All five models were trained and evaluated using the same training and test split.

Using pipelines ensures that feature extraction is fitted on training data rather than learning vocabulary or IDF information from the test set.

The classification reports were generated to examine precision, recall, F1-score, and accuracy.

## 4. Comparison of the Five Models

The following table should contain the actual results printed by `classification_practice.py`.

| Model                                       | Accuracy | Spam Precision | Spam Recall | Spam F1 |
| ------------------------------------------- | -------: | -------------: | ----------: | ------: |
| Model 1 – Count + NB                        |      [ ] |            [ ] |         [ ] |     [ ] |
| Model 2 – TF-IDF + NB                       |      [ ] |            [ ] |         [ ] |     [ ] |
| Model 3 – TF-IDF + LR                       |      [ ] |            [ ] |         [ ] |     [ ] |
| Model 4 – TF-IDF + Balanced LR              |      [ ] |            [ ] |         [ ] |     [ ] |
| Model 5 – TF-IDF + Stop Words + Balanced LR |      [ ] |            [ ] |         [ ] |     [ ] |

**Best spam recall:** [INSERT MODEL NAME AND VALUE]

**CountVectorizer vs. TF-IDF with Naive Bayes:**

[Explain which of Model 1 and Model 2 performed better using your actual results.]

## 5. Confusion Matrices

Confusion matrices were generated for Model 3 and Model 4 to examine the classification errors.

The confusion matrix uses the following structure when the labels are ordered as `["ham", "spam"]`:

|             | Predicted Ham | Predicted Spam |
| ----------- | ------------: | -------------: |
| Actual Ham  |            TN |             FP |
| Actual Spam |            FN |             TP |

### Model 3 – Logistic Regression

- True Positive (TP): [ ]
- False Positive (FP): [ ]
- False Negative (FN): [ ]
- True Negative (TN): [ ]

### Model 4 – Balanced Logistic Regression

- True Positive (TP): [ ]
- False Positive (FP): [ ]
- False Negative (FN): [ ]
- True Negative (TN): [ ]

The confusion matrices help identify how many spam messages were detected, how many were missed, and how many legitimate messages were incorrectly classified as spam.

## 6. Calculate Metrics by Hand

The precision, recall, and F1-score of Model 4 were calculated manually using its confusion matrix.

Let:

- TP = [ ]
- FP = [ ]
- FN = [ ]
- TN = [ ]

### Precision

\[
Precision=\frac{TP}{TP+FP}
\]

\[
=\frac{[TP]}{[TP]+[FP]}=[RESULT]
\]

### Recall

\[
Recall=\frac{TP}{TP+FN}
\]

\[
=\frac{[TP]}{[TP]+[FN]}=[RESULT]
\]

### F1-score

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

\[
=2\times\frac{[Precision]\times[Recall]}{[Precision]+[Recall]}
\]

\[
=[RESULT]
\]

The manually calculated values should match the spam-class precision, recall, and F1-score in Model 4's classification report, allowing for rounding differences.

## 7. Class Imbalance: Model 3 vs. Model 4

Model 3 uses standard Logistic Regression, while Model 4 uses Logistic Regression with `class_weight="balanced"`.

Class weighting gives greater importance to the minority spam class during training.

**Comparison:**

- Additional spam messages detected: [MODEL 4 TP − MODEL 3 TP]
- Additional false positives: [MODEL 4 FP − MODEL 3 FP]

Based on these results, [EXPLAIN WHETHER BALANCED CLASS WEIGHTS IMPROVED SPAM DETECTION AND WHETHER THE ADDITIONAL FALSE POSITIVES WERE ACCEPTABLE].

## 8. What the Model Learned

The feature coefficients of Model 4 were examined to identify which words had the strongest influence on its predictions.

### 10 Words with the Largest Positive Weights

[INSERT YOUR 10 WORDS FROM THE SCRIPT]

These words have positive coefficients and increase the model's tendency to classify messages as spam.

### 10 Words with the Most Negative Weights

[INSERT YOUR 10 WORDS FROM THE SCRIPT]

These words have negative coefficients and increase the model's tendency to classify messages as ham.

The results show which vocabulary patterns the model learned from the training data. Some words may be surprising because their meaning depends on the context in which they appear.

## 9. Error Analysis

Error analysis was performed using Model 4 to examine messages that were incorrectly classified.

### Five Missed Spam Messages (False Negatives)

[INSERT THE FIVE MESSAGES FROM YOUR SCRIPT]

These messages were actually spam but were predicted as ham.

**Observed pattern:** [EXPLAIN ONE COMMON PATTERN, SUCH AS UNUSUAL WORDING, SHORT MESSAGES, OR SPAM MESSAGES WITHOUT COMMON PROMOTIONAL TERMS.]

### Five False Alarms (False Positives)

[INSERT THE FIVE MESSAGES FROM YOUR SCRIPT]

These messages were actually ham but were predicted as spam.

**Observed pattern:** [EXPLAIN ONE COMMON PATTERN, SUCH AS LEGITIMATE MESSAGES CONTAINING PROMOTIONAL WORDS, NUMBERS, OR URGENT LANGUAGE.]

Error analysis helps identify weaknesses that cannot be fully understood from accuracy and F1-score alone.

## 10. Test New Messages

Five new SMS messages were created to test Model 4 on examples that were not part of the original dataset.

| Message         | Expected label | Predicted label | Spam probability |
| --------------- | -------------- | --------------- | ---------------- |
| [New message 1] | Spam           | [ ]             | [ ]              |
| [New message 2] | Spam           | [ ]             | [ ]              |
| [New message 3] | Ham            | [ ]             | [ ]              |
| [New message 4] | Ham            | [ ]             | [ ]              |
| [New message 5] | [ ]            | [ ]             | [ ]              |

The predictions demonstrate how the model handles new text messages. Messages with probabilities close to the classification threshold may be uncertain, even when the model produces a definite class prediction.

**Observation:** [EXPLAIN WHETHER ANY PREDICTION WAS INCORRECT OR UNCERTAIN.]

## Final Model Selection: Choosing a Spam Filter for a Phone

For a real mobile phone spam filter, I would choose Model [INSERT MODEL NUMBER] based on the results of this experiment.

My decision is based mainly on spam recall, precision, F1-score, and the confusion matrix. A model with high spam recall can identify more unwanted messages, while good precision helps prevent legitimate messages from being incorrectly classified as spam.

I consider missed spam and false alarms to have different consequences. A missed spam message may expose a user to unwanted advertising or fraudulent content, while a false alarm may hide an important legitimate message. Therefore, I would prefer a model that detects most spam messages while keeping false positives sufficiently low. The final choice should balance these two risks rather than relying on accuracy alone.

---

# References

1. Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). _Contributions to the study of SMS spam filtering: New collection and results_. Proceedings of the 2011 ACM Symposium on Document Engineering, 259–262. https://doi.org/10.1145/2034691.2034742

2. Almeida, T., & Hidalgo, J. (2011). _SMS Spam Collection_. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

3. Eyheramendy, S., Lewis, D. D., & Madigan, D. (2003). On the Naive Bayes model for text categorization. _Proceedings of the Ninth International Workshop on Artificial Intelligence and Statistics_, 93–100. https://proceedings.mlr.press/r4/eyheramendy03a.html

4. Scikit-learn Developers. (2026). _LogisticRegression documentation_. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

5. Scikit-learn Developers. (2026). _train_test_split documentation_. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html

6. Scikit-learn Developers. (2026). _TfidfVectorizer documentation_. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

7. Carvalho, M., Pinho, A. J., & Brás, S. (2025). Resampling approaches to handle class imbalance: A review from a data perspective. _Journal of Big Data, 12_, Article 71. https://doi.org/10.1186/s40537-025-01119-4

8. Kapoor, S., & Narayanan, A. (2022). _Leakage and the reproducibility crisis in machine-learning-based science_. https://reforms.cs.princeton.edu/appendices.pdf
