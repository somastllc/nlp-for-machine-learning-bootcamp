# Assignment 4 – Classical Classification

## Part A – Research

---

## 1. Supervised Text Classification

### Definition

Supervised text classification is a Machine Learning technique that teaches a computer to assign predefined categories or labels to text documents using examples that have already been labelled.

During training, the algorithm learns patterns that connect the words or numerical features in each text document with its correct label. After training, the model can use these learned patterns to predict the category of new, previously unseen text.

For example, an SMS spam detection system is trained using messages labelled as either *spam* or *ham* (legitimate messages). When the system receives a new SMS, it predicts which category the message belongs to.

### Types of Supervised Classification

There are three important types:

**A. Binary Classification**

Binary classification assigns each input to one of two possible classes. Each input receives one of the two labels.

*Real-life example: SMS spam detection.*

- Spam – an unwanted or suspicious message.
- Ham – a legitimate message.

**B. Multiclass Classification**

Multiclass classification assigns each input to exactly one class from three or more possible classes.

*Real-life example: News article classification.*

A news article may be classified as:

- Politics
- Sports
- Technology
- Entertainment

In this example, the model selects one primary category for each article.

**C. Multilabel Classification**

Multilabel classification allows one input to receive more than one label at the same time because several categories may apply to the same document.

*Real-life example: Movie genre classification.*

A movie may receive several labels, such as:

- Action
- Comedy
- Adventure
- Science Fiction

Unlike multiclass classification, the labels in multilabel classification are not mutually exclusive.

### Comparison

| Type | Number of labels per input | Example |
|---|---|---|
| Binary | Exactly one of two classes | Spam or Ham |
| Multiclass | Exactly one of three or more classes | News categories |
| Multilabel | Zero, one, or multiple labels | Movie genres |

**Conclusion:** Binary classification chooses between two classes, multiclass classification chooses one class from three or more alternatives, and multilabel classification allows multiple labels to be assigned to the same input.

---

## 2. Train/Test Split and Stratification

### Train/Test Split

A train/test split is the process of dividing a dataset into separate subsets for training and evaluating a Machine Learning model.

- **Training set:** The data used by the model to learn patterns and relationships between input features and their labels.
- **Testing set:** Data kept separate from model training and used to evaluate how well the trained model performs on unseen examples.

For example, if a dataset contains 1,000 SMS messages and an 80/20 split is used:

- 800 messages are used for training.
- 200 messages are reserved for testing.

The model learns from the 800 training messages. The remaining 200 messages are used to evaluate its performance.

### Stratification

Stratification is a splitting technique that preserves approximately the same class proportions in the training and testing sets as in the original dataset.

For example, suppose a dataset contains:

- 85% Ham messages.
- 15% Spam messages.

A stratified split aims to keep approximately these same proportions in both the training and testing sets.

This is particularly useful for imbalanced datasets because it helps ensure that each subset contains a representative proportion of each class.

### Why should duplicates be removed before splitting?

Exact duplicate messages can cause an evaluation problem if the same message appears in both the training and testing sets.

The model may learn from a message during training and then be tested on an identical copy. This can make the evaluation look better than the model's ability to classify genuinely new messages.

Removing exact duplicates before splitting can reduce this risk. However, duplicate removal must be appropriate for the dataset: repeated messages may sometimes be genuine observations, and removing them changes the dataset distribution.

For datasets containing groups of closely related messages or messages from the same source, a group-based split may be more appropriate than a simple random split.

### Why must the test set not influence model choices?

The test set is intended to provide an independent estimate of how well a model generalizes to unseen data.

If we repeatedly examine test results and use them to choose features, tune parameters, change preprocessing, or select the best model, information from the test set indirectly influences model development. This can lead to overfitting to the test set and an overly optimistic performance estimate.

Model selection and parameter tuning should instead use training data, preferably with cross-validation. The test set should be used for final evaluation after the development decisions have been completed.

### Important: Preventing preprocessing data leakage

Text preprocessing and feature extraction must also respect the train/test separation.

For example, a `CountVectorizer` or `TfidfVectorizer` should be fitted using the training text only. The fitted vectorizer is then used to transform both the training and testing text.

The test data must not be used to learn the vocabulary or IDF values.

A Scikit-learn `Pipeline` can help keep vectorization and model training together and reduce the risk of data leakage during cross-validation.

**Conclusion:** A reliable evaluation requires a suitable train/test split, stratification when appropriate, careful duplicate handling, and keeping the test set independent. Preprocessing steps that learn from data must be fitted on training data only.

---

## 3. Multinomial Naive Bayes

### Definition

Multinomial Naive Bayes (MNB) is a probabilistic Machine Learning algorithm commonly used for text classification. It predicts the most likely category of a document by calculating how probable its word counts are under each possible class.

It is particularly suitable for text classification because it works with discrete word-frequency features, such as those produced by `CountVectorizer`.

### How does it classify text?

Multinomial Naive Bayes uses Bayes' theorem:

\[
P(C|D)=\frac{P(D|C)\times P(C)}{P(D)}
\]

Where:

- \(P(C|D)\): Posterior probability that document \(D\) belongs to class \(C\).
- \(P(D|C)\): Likelihood of observing the document given class \(C\).
- \(P(C)\): Prior probability of class \(C\).
- \(P(D)\): Evidence, or overall probability of observing the document.

For classification, the model compares the class scores and selects the class with the highest posterior probability.

For example, consider two classes:

- Spam
- Ham

Suppose the model receives this message:

*"Congratulations! You won a free prize."*

The algorithm examines the words and estimates how likely they are to occur in Spam messages and in Ham messages.

If the Spam class receives the higher probability, the model predicts Spam.

### What is the naive assumption?

The naive assumption is that the features (words) are conditionally independent of one another when the class is known.

In simple terms, the model treats each word as contributing independently to the class probability once the class is given.

Natural language does not fully satisfy this assumption. For example, the meaning of the phrase "free prize" depends partly on the relationship between the two words. Naive Bayes simplifies these relationships instead of modelling them fully.

### What is Laplace Smoothing?

A word may not appear in the training messages of a particular class. Without smoothing, its estimated probability for that class could become zero. This could make the probability of an entire message zero when the model combines word probabilities.

Laplace smoothing, also called additive smoothing, adds a small value to word counts so that unseen words do not receive a zero probability.

In Multinomial Naive Bayes, the smoothing parameter is commonly controlled by `alpha`. Scikit-learn's `MultinomialNB` uses `alpha=1.0` by default.

### Why does it still work well for text classification?

Despite its simplified independence assumption, Naive Bayes can perform effectively because:

1. It is computationally efficient.
2. It works well with high-dimensional and sparse word-count data.
3. It can perform well with relatively small training datasets.
4. It provides probabilistic predictions.
5. It is a useful baseline for text classification tasks.

**Conclusion:** Multinomial Naive Bayes uses word-frequency information and Bayes' theorem to predict text categories. Although its independence assumption is simplified, it can be an efficient and effective algorithm for text classification.

---

## 4. Logistic Regression

### Definition

Logistic Regression is a supervised Machine Learning algorithm used for classification. Despite having the word *regression* in its name, it predicts class probabilities and can assign inputs to categories.

In text classification, Logistic Regression uses numerical features extracted from text, such as word counts or TF-IDF values, to make predictions.

### How does it classify text?

First, the text is converted into numerical features using techniques such as `CountVectorizer` or `TfidfVectorizer`.

Next, Logistic Regression calculates a weighted sum of those features:

\[
z=b+w_1x_1+w_2x_2+\cdots+w_nx_n
\]

Where:

- \(z\): Weighted sum of the input features.
- \(b\): Intercept or bias.
- \(w_i\): Weight assigned to feature \(i\).
- \(x_i\): Numerical value of feature \(i\).

For binary classification, the model applies the sigmoid function to convert the weighted sum into a probability:

\[
P(y=1|x)=\frac{1}{1+e^{-z}}
\]

The resulting probability is between 0 and 1.

For example, if Spam is defined as the positive class:

- Probability = 0.90: the model may predict Spam.
- Probability = 0.20: the model may predict Ham.

A threshold of 0.5 is commonly used by default for binary predictions, but the threshold can be adjusted according to the application's requirements.

For multiclass classification, Logistic Regression can use a multinomial approach with the Softmax function to estimate probabilities across multiple classes.

### What do feature weights mean?

Feature weights represent how the numerical features influence the model's prediction.

For a binary Spam/Ham classifier where Spam is the positive class:

- **Positive weight:** Increases the model's tendency to predict Spam.
- **Negative weight:** Increases the model's tendency to predict Ham.
- **Weight near zero:** Has relatively little influence on the prediction.

For example:

| Word | Illustrative weight | Interpretation |
|---|---:|---|
| winner | +2.5 | Supports Spam prediction |
| claim | +1.8 | Supports Spam prediction |
| meeting | -1.6 | Supports Ham prediction |
| tomorrow | -1.2 | Supports Ham prediction |

*These weights are illustrative examples, not experimental results.*

The meaning of a coefficient depends on the class encoding, feature representation, and other features in the message. A positive coefficient does not prove that a word is always spam.

### How can we inspect what the model learned?

In Scikit-learn, Logistic Regression provides a `coef_` attribute containing the learned feature coefficients.

In text classification, these coefficients can be matched with the vocabulary generated by the vectorizer.

By sorting the coefficients for a binary classifier, we can identify:

- Words with the largest positive coefficients.
- Words with the largest negative coefficients.

This provides a simple way to investigate which words influence the model's predictions.

**Conclusion:** Logistic Regression makes classification predictions using weighted numerical features and estimated probabilities. Examining its coefficients can help explain which text features contribute to its decisions.

---

## 5. Precision, Recall, F1-Score and Accuracy

### Definition of the Confusion Matrix

A confusion matrix is a table that compares the actual labels of a dataset with the labels predicted by a classification model.

It helps identify the types of correct and incorrect predictions made by the model.

For binary classification, it contains four important values:

| Term | Meaning |
|---|---|
| TP (True Positive) | Spam correctly classified as Spam |
| TN (True Negative) | Ham correctly classified as Ham |
| FP (False Positive) | Ham incorrectly classified as Spam |
| FN (False Negative) | Spam incorrectly classified as Ham |

### Confusion Matrix Example

Consider a model that classifies 100 SMS messages:

| Actual / Predicted | Predicted Spam | Predicted Ham |
|---|---:|---:|
| Actual Spam | 18 (TP) | 2 (FN) |
| Actual Ham | 8 (FP) | 72 (TN) |

*These are illustrative values, not results from the assignment dataset.*

### A. Accuracy

Accuracy measures the proportion of all predictions that are correct.

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

Using the example:

\[
Accuracy=\frac{18+72}{18+2+8+72}
=\frac{90}{100}=0.90
\]

Accuracy = **90%**.

### B. Precision

Precision measures how many messages predicted as Spam are actually Spam.

\[
Precision=\frac{TP}{TP+FP}
\]

Using the example:

\[
Precision=\frac{18}{18+8}
=\frac{18}{26}\approx0.6923
\]

Precision = **69.23%**.

A high Spam precision means that fewer legitimate messages are incorrectly flagged as Spam.

### C. Recall

Recall measures how many actual Spam messages the model successfully identifies.

\[
Recall=\frac{TP}{TP+FN}
\]

Using the example:

\[
Recall=\frac{18}{18+2}
=\frac{18}{20}=0.90
\]

Recall = **90%**.

A high Spam recall means that the model catches most of the actual Spam messages.

### D. F1-Score

F1-score is the harmonic mean of precision and recall. It combines these two measurements into one score.

\[
F1=2\times\frac{Precision\times Recall}
{Precision+Recall}
\]

Using the example:

\[
F1=2\times\frac{0.6923\times0.90}
{0.6923+0.90}
\]

\[
F1\approx0.7826
\]

F1-score = **78.26%**.

### Why can accuracy be misleading on an imbalanced dataset?

An imbalanced dataset contains significantly different numbers of examples across its classes.

For example, imagine a dataset containing:

- 950 Ham messages.
- 50 Spam messages.

A model that predicts every message as Ham achieves:

\[
Accuracy=\frac{950}{1000}=95\%
\]

However, it identifies zero Spam messages, meaning its Spam recall is 0%.

This demonstrates why accuracy alone is insufficient when evaluating imbalanced classification problems.

Precision, recall, F1-score, and the confusion matrix provide additional information about how well a model identifies each class.

For imbalanced datasets, it is also useful to report per-class metrics and macro or weighted averages, depending on the evaluation objective.

**Conclusion:** Accuracy measures overall correctness, while precision, recall, and F1-score provide a more detailed understanding of classification performance. In Spam detection, Spam recall is important because it measures how many unwanted messages the model successfully identifies. Precision is also important because it measures how often a Spam prediction is correct.

---

## 6. Methods for Handling Class Imbalance

### Definition

Class imbalance occurs when a dataset contains significantly different numbers of examples across its categories.

For example, an SMS dataset might contain thousands of legitimate messages but only a few hundred Spam messages.

A model trained on this dataset may become biased towards predicting the majority class because it has seen more examples from that category. However, imbalance does not automatically mean that a model will fail; performance must be evaluated using suitable metrics.

Several techniques can help address this problem.

### A. Class Weights

Class weighting gives additional importance to examples belonging to the minority class during model training.

For example, in Scikit-learn Logistic Regression, we can use:

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(class_weight="balanced")
```

The `balanced` option automatically calculates class weights inversely proportional to the class frequencies.

This makes mistakes involving the minority class more influential during training.

**Trade-off:**

- Advantage: Helps the model pay more attention to minority-class examples without creating duplicate training messages.
- Disadvantage: It may increase false positives, meaning more legitimate messages could incorrectly be classified as Spam.

### B. Oversampling

Oversampling increases the number of minority-class examples in the training dataset.

For example, if the training dataset contains:

- 900 Ham messages.
- 100 Spam messages.

Random oversampling can increase the number of Spam examples by duplicating existing Spam messages.

Synthetic techniques such as SMOTE can also generate synthetic examples, but they require special care with sparse text representations. Applying SMOTE directly to high-dimensional text vectors may produce synthetic examples that do not correspond to realistic messages.

**Trade-off:**

- Advantage: Gives the model more exposure to minority-class examples.
- Disadvantage: Random duplication can cause overfitting because the model repeatedly sees the same messages. Synthetic methods may also create unrealistic feature combinations.

### C. Undersampling

Undersampling reduces the number of majority-class examples to make the training data more balanced.

For example:

- Original training data: 900 Ham and 100 Spam.
- After undersampling: 100 Ham and 100 Spam.

Some legitimate messages are removed from the training dataset.

**Trade-off:**

- Advantage: Reduces the dominance of the majority class and can make training faster.
- Disadvantage: Removing too many majority-class examples can cause the model to lose useful information.

### D. Changing the Decision Threshold

A classification threshold determines the probability required before a model assigns an input to a particular class.

For example, a binary Logistic Regression model commonly uses a threshold of 0.5.

We can lower this threshold to 0.3 so that messages with a predicted Spam probability of 30% or higher are classified as Spam.

This makes the classifier more sensitive to possible Spam messages.

**Trade-off:**

- Advantage: Lowering the threshold can increase Spam recall and reduce missed Spam messages.
- Disadvantage: It can also increase false positives and reduce Spam precision.

The threshold should be selected using validation data or cross-validation, not by repeatedly adjusting it against the final test set.

### Comparison of Imbalance-Handling Methods

| Method | Main approach | Main risk |
|---|---|---|
| Class weighting | Gives the minority class more importance | May increase false positives |
| Oversampling | Increases minority-class examples | Overfitting or unrealistic synthetic examples |
| Undersampling | Removes majority-class examples | Information loss |
| Threshold adjustment | Changes prediction sensitivity | Precision-recall trade-off |

### Important: Avoiding leakage when resampling

Resampling must be applied only to the training data, not before splitting the complete dataset.

If oversampling or undersampling is performed before the train/test split, information from duplicated or selected examples may leak into the test set and produce an unreliable evaluation.

When using cross-validation, resampling should happen separately inside each training fold. An appropriate pipeline, such as an imbalanced-learn pipeline, can help enforce this.

**Conclusion:** No single imbalance-handling technique is best for every dataset. The appropriate method depends on the dataset, the classification objective, and the cost of different prediction errors. These techniques should be evaluated using suitable validation data and metrics such as precision, recall, and F1-score.

---

## 7. Case Study: SMS Spam Detection Using Classical Machine Learning

### Research Paper

**Title:** *Revisiting SMS Spam Detection: The Impact of Feature Representation on Classical Machine Learning Models.*

**Authors:** Meryem Soysaldı Şahin, Durmuş Özkan Şahin, and Areej Fateh Salah.

**Journal:** Electronics, 2026, Volume 15, Issue 4, Article 894.

**Publication date:** 21 February 2026.

**Source:** MDPI – Electronics.

**Research paper:** https://doi.org/10.3390/electronics15040894

This research investigates how different text representation techniques influence the performance of classical Machine Learning algorithms when detecting SMS Spam.

### A. Dataset

The researchers used the SMSSpamCollection dataset, which contains:

- 5,574 SMS messages.
- 747 Spam messages.
- 4,827 Ham messages.

The dataset is imbalanced because legitimate messages significantly outnumber Spam messages.

### B. Feature Representations

The researchers evaluated seven text feature representation techniques:

1. Count Vectorization (Bag of Words).
2. Binary Bag of Words.
3. TF-IDF.
4. Word N-grams.
5. Character N-grams.
6. Enhanced TF-IDF.
7. Hybrid text representation.

These techniques convert text messages into numerical representations that Machine Learning algorithms can process.

**Brief explanation of the representations:**

- **Count Vectorization:** Counts how many times each word appears in a message.
- **Binary Bag of Words:** Records whether a word appears or does not appear.
- **TF-IDF:** Gives higher weight to terms that are informative within a document and less common across the collection.
- **Word N-grams:** Captures sequences of consecutive words.
- **Character N-grams:** Captures sequences of characters, including parts of words.
- **Enhanced TF-IDF:** Combines TF-IDF with additional message-level features.
- **Hybrid Representation:** Combines word-level and character-level features.

### C. Models Compared

The study evaluated six classical classification algorithms:

- Multinomial Naive Bayes.
- Logistic Regression.
- Linear Support Vector Machine (Linear SVM).
- Radial Basis Function Support Vector Machine (RBF SVM).
- Random Forest.
- K-Nearest Neighbors (KNN).

The researchers compared different combinations of feature representations and classifiers, resulting in 42 configurations.

### D. Evaluation Method

The researchers used 10-fold cross-validation to evaluate the different configurations.

In 10-fold cross-validation, the dataset is divided into ten folds. The model is trained and evaluated repeatedly, using a different fold for evaluation in each round.

The study reported several evaluation metrics, including:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Specificity.
- Area Under the ROC Curve (AUC).

### E. Results

One of the strongest configurations was Character-level 3-grams combined with Logistic Regression.

| Evaluation metric | Result |
|---|---:|
| Accuracy | 98.55% |
| Spam Precision | 98.55% |
| Spam Recall | 90.50% |
| Spam F1-score | 94.32% |
| AUC | 0.9893 |

The research also found that Linear SVM achieved competitive results.

An important observation was that the choice of text representation significantly influenced classification performance. A more complex classifier was not necessarily better when paired with less suitable features.

### F. Discussion

This study demonstrates that classical Machine Learning algorithms can achieve strong results in SMS Spam detection.

It also highlights the importance of selecting appropriate text features rather than focusing only on the classification algorithm.

The study is particularly relevant to this assignment because it compares Naive Bayes and Logistic Regression alongside other classical classifiers and different text representation methods.

The reported results belong to the researchers' experiments using the SMSSpamCollection dataset and their evaluation procedure. They should not be presented as results from our own assignment model.

**Conclusion:** The research demonstrates that feature representation and model selection are both important when building an effective SMS Spam detection system. Character-level 3-grams combined with Logistic Regression achieved strong results in the reported experiments. However, these results should not automatically be assumed to apply to every SMS dataset because performance depends on the data, preprocessing, model configuration, and evaluation method.

---

# References

The following sources support the research answers in Part A. They include academic textbooks, research papers, and official technical documentation.

**[1] Manning, C. D., Raghavan, P., & Schütze, H. (2008).**

*Introduction to Information Retrieval.* Cambridge University Press.

- Relevant topics: Text Classification and Naive Bayes.
- https://nlp.stanford.edu/IR-book/

**[2] Bird, S., Klein, E., & Loper, E. (2009).**

*Natural Language Processing with Python.* O'Reilly Media.

- Chapter 6: Learning to Classify Text.
- https://www.nltk.org/book/ch06.html

**[3] Scikit-learn Developers.**

*train_test_split documentation.*

- Relevant topic: Splitting data into training and testing subsets.
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html

**[4] Scikit-learn Developers.**

*Common pitfalls and recommended practices.*

- Relevant topic: Data leakage and preventing test-set contamination.
- https://scikit-learn.org/stable/common_pitfalls.html

**[5] Scikit-learn Developers.**

*Text feature extraction documentation.*

- Relevant topics: CountVectorizer, TfidfVectorizer, and text feature representations.
- https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction

**[6] Scikit-learn Developers.**

*MultinomialNB documentation.*

- Relevant topics: Multinomial Naive Bayes and additive smoothing.
- https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html

**[7] Scikit-learn Developers.**

*LogisticRegression documentation.*

- Relevant topics: Logistic Regression, class weights, coefficients, and classification.
- https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

**[8] Scikit-learn Developers.**

*Classification metrics documentation.*

- Confusion matrix: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
- Accuracy: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html
- Precision: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html
- Recall: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html
- F1-score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html

**[9] Scikit-learn Developers.**

*Cross-validation: evaluating estimator performance.*

- Relevant topic: Cross-validation and model evaluation.
- https://scikit-learn.org/stable/modules/cross_validation.html

**[10] Soysaldı Şahin, M., Şahin, D. Ö., & Salah, A. F. (2026).**

*Revisiting SMS Spam Detection: The Impact of Feature Representation on Classical Machine Learning Models.*

- Electronics, 15(4), 894.
- https://doi.org/10.3390/electronics15040894

---


