# Assignment 4 – Classical Classification

## Part A – Research

### 1. Supervised text classification

Supervised text classification is a machine-learning task in which a model learns to assign predefined labels to text by studying examples that already have correct labels. The training data contain input text and its target category. The model converts the text into numerical features, learns patterns that distinguish the categories, and then predicts labels for previously unseen messages.

There are three common forms:

- **Binary classification** assigns one of two labels. For example, an SMS filter decides whether a message is *spam* or *ham* (legitimate).
- **Multiclass classification** assigns exactly one label from three or more mutually exclusive categories. For example, a news service may classify an article as *politics*, *sports*, *business*, or *technology*.
- **Multilabel classification** can assign several labels to one item at the same time. For example, a news article about a government football investment could receive both *politics* and *sports* labels.

The important distinction is whether one item must have one label or may have multiple labels.

### 2. Train/test split, stratification, duplicates, and leakage

A train/test split separates the available labelled examples into two groups. The model learns its vocabulary and parameters from the training set. The test set is held aside until evaluation, so it can estimate how well the trained model performs on new messages. In this assignment, 80% of the cleaned messages are used for training and 20% for testing.

Stratification means that the split approximately preserves the original proportion of each label. If spam represents a small share of the complete dataset, stratification helps keep a similar spam share in both subsets. It does not make the sets identical, but it makes the comparison more representative and reproducible when combined with a fixed random state.

Duplicates should be removed before splitting because identical messages can otherwise appear in both the training and test sets. The model may effectively encounter the test message during training, making its test performance look better than its ability to generalize. The test set must not guide model selection, feature choices, or threshold tuning because repeated decisions based on test performance leak information from the evaluation data into the model-development process. Use training data and cross-validation for model selection, then use the test set for a final evaluation.

### 3. Multinomial Naive Bayes

Multinomial Naive Bayes (MNB) is a probabilistic classifier based on Bayes' theorem. For text classification, a vectorizer represents each message using features such as word counts. MNB estimates how likely each word is to occur in each class, such as spam or ham, and combines those likelihoods with the prior probability of each class. It predicts the class with the highest resulting posterior probability.

The word *naive* refers to the conditional-independence assumption: given the class, the model treats the features as if they were independent of one another. Natural language does not satisfy this assumption perfectly. For example, the words in a phrase depend on their context and order. Nevertheless, MNB can work well because many words provide useful class-related evidence, and combining many simple signals can produce effective decisions. It is also computationally efficient and works naturally with high-dimensional sparse word-count data. Smoothing prevents a word not seen in a class during training from producing a zero probability for that class.

### 4. Logistic Regression for text

Logistic Regression is a linear classification method. After a vectorizer turns a message into a numerical feature vector, the model calculates a weighted sum of the features and converts that score into a probability using the logistic (sigmoid) function in binary classification. With a conventional 0.5 threshold, it predicts the positive class when the estimated probability is at least 0.5.

Each feature has a learned coefficient, or weight. A positive coefficient increases the model's score for the positive class (spam in this assignment); a negative coefficient pushes the score toward ham. A coefficient's magnitude indicates how strongly that feature affects the decision, although its interpretation depends on feature scaling and the other features in the model. Inspecting the largest positive and negative coefficients can reveal words associated with spam or legitimate messages. These weights show learned associations, not proof that a word causes a message to be spam.

### 5. Precision, recall, F1, accuracy, and the confusion matrix

For spam detection, treat spam as the positive class:

| Actual / predicted | Predicted spam | Predicted ham |
|---|---:|---:|
| Actual spam | True Positive (TP) | False Negative (FN) |
| Actual ham | False Positive (FP) | True Negative (TN) |

- **Precision** = TP / (TP + FP). Of all messages predicted as spam, it is the share that really are spam.
- **Recall** = TP / (TP + FN). Of all actual spam messages, it is the share the model successfully catches.
- **F1** = 2 × (precision × recall) / (precision + recall). It is the harmonic mean of precision and recall.
- **Accuracy** = (TP + TN) / (TP + TN + FP + FN). It is the share of all messages classified correctly.

Accuracy can be misleading when classes are imbalanced. If 95% of messages are ham, a classifier that always predicts ham obtains 95% accuracy but catches no spam at all. Precision, recall, F1, the confusion matrix, and the class distribution therefore provide important additional information.

### 6. Methods for handling class imbalance

**Class weights** make mistakes on the minority class count more heavily during training. In scikit-learn, `class_weight="balanced"` assigns weights inversely related to class frequencies. This can improve minority-class recall without physically changing the dataset, but it may also increase false positives and reduce precision.

**Oversampling** increases the representation of the minority class in the training data. Random oversampling repeats minority examples; synthetic methods such as SMOTE create artificial feature-space examples. It can help the model learn minority patterns, but repetition can increase overfitting and synthetic examples may not represent realistic language. For text, synthetic interpolation of sparse word vectors also requires care.

**Undersampling** removes some majority-class examples. It reduces class dominance and training size, but may discard useful examples and information about legitimate messages.

**Decision-threshold adjustment** changes the probability required to predict spam. Lowering the threshold usually catches more spam (higher recall), but also flags more legitimate messages (more false positives and lower precision). Raising it usually reduces false alarms but allows more spam through. The threshold should be selected using validation data and the real costs of each error, not by repeatedly checking the test set.

These methods are not guaranteed to improve every metric. Their value should be assessed with a validation strategy and measures that reflect the application.

### 7. Case study: SMS Spam Collection

Almeida, Gómez Hidalgo, and Yamakami (2011) introduced and studied a public SMS Spam Collection for mobile-phone spam research. The collection contains 5,574 real, English-language SMS messages labelled as legitimate (ham) or spam. The dataset combines messages gathered from several sources, including spam reports and legitimate-message corpora. The authors compared established machine-learning approaches for filtering short messages and reported that Support Vector Machines performed better than the other evaluated classifiers, making SVM a useful baseline for subsequent work.

This study is relevant because it demonstrates the value of a publicly available labelled SMS dataset and highlights a difficulty of the task: SMS messages are short and may contain abbreviations, informal language, and varied expressions. The paper is not a direct numerical comparison of the five exact pipelines in this assignment, so its results should not be treated as predictions of our own experiment. Our experiment uses its own cleaned data, split, features, and model settings.



## References

1. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. Proceedings of the 11th ACM Symposium on Document Engineering, 259–262. https://doi.org/10.1145/2034691.2034742
2. University of California, Irvine. (2012). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/228/sms
3. scikit-learn developers. (n.d.). *Naive Bayes*. https://scikit-learn.org/stable/modules/naive_bayes.html
4. scikit-learn developers. (n.d.). *LogisticRegression*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
5. scikit-learn developers. (n.d.). *train_test_split*. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
6. scikit-learn developers. (n.d.). *Common pitfalls and recommended practices: Data leakage*. https://scikit-learn.org/stable/common_pitfalls.html
7. scikit-learn developers. (n.d.). *Tuning the decision threshold for class prediction*. https://scikit-learn.org/stable/modules/classification_threshold.html
8. He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239
