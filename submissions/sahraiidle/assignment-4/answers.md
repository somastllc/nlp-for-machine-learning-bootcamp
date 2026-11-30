# Assignment 4: Classical Classification

## Part A: Research

### 1. Supervised Text Classification

Supervised text classification is a machine learning task in which a model learns to assign predefined labels to text examples from a dataset where the correct labels are already known. During training, the model learns relationships between text features and the target classes, and then uses those learned patterns to classify new text.

**Binary classification** has two possible classes. A real-life example is an SMS spam filter that predicts whether a message is `spam` or `ham`.

**Multiclass classification** has more than two possible classes, where each example normally receives one class. For example, a news classification system could classify an article as `sports`, `politics`, `business`, or `technology`.

**Multilabel classification** allows one text to receive multiple labels at the same time. For example, a support ticket could be labeled both `billing` and `technical issue` if the same message discusses a payment problem and a software problem.

The important difference is therefore not simply the number of labels in the dataset, but whether one example can belong to one class or several classes.

### 2. Train/Test Split and Stratification

A train/test split separates a dataset into training data used to learn the model and test data used to estimate how the trained system performs on unseen examples. The test set should represent data that the model did not use when learning or making development decisions. In scikit-learn, `train_test_split` supports a `stratify` argument that creates a stratified split based on the class labels.

Duplicates should be removed before splitting because the same or nearly identical message appearing in both sets can make the test performance look better than it really is. The model may effectively see the same example during training and testing instead of being evaluated on genuinely unseen data.

The test set should not influence model choices because repeatedly using it to select preprocessing, algorithms, or parameters turns it into part of the development process. The final test result would then no longer be an unbiased estimate of generalization performance.

### 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classifier that is particularly suitable for text represented with discrete features such as word counts. It estimates how likely words or features are under each class and combines these probabilities with the prior probability of the class. Scikit-learn also notes that fractional features such as TF-IDF can work with Multinomial Naive Bayes in practice.

The word **naive** refers to the conditional independence assumption. Given a class, the model treats the features as if their contributions are independent of one another. Natural language does not actually satisfy this assumption because words can depend strongly on surrounding words.

Despite this simplification, Naive Bayes can work well for text because word frequencies contain useful information about classes, and the model is computationally simple and effective in high-dimensional feature spaces. Smoothing also helps prevent unseen features from receiving zero probability.

### 4. Logistic Regression

Logistic Regression is a supervised classification algorithm that calculates a score from the input features and converts that score into a class probability. For binary classification, the model uses a decision boundary to determine which class should be predicted. Logistic Regression can work directly with sparse text feature matrices, which makes it useful for Bag of Words and TF-IDF representations.

Each feature receives a coefficient or weight. A positive weight pushes the prediction toward the positive class, while a negative weight pushes it toward the other class. The larger the absolute value of a weight, the stronger its contribution to the model's decision, although the exact interpretation depends on the feature representation and model settings.

This makes Logistic Regression relatively interpretable. After training, we can obtain the vocabulary from the vectorizer and match each feature to its coefficient. The largest positive weights can show terms strongly associated with spam, while strongly negative weights can show terms associated with ham.

### 5. Precision, Recall, F1 and Accuracy

For a spam classifier, we can treat `spam` as the positive class.

| Metric | Formula | Meaning |
|---|---|---|
| Precision | TP / (TP + FP) | Of messages predicted as spam, how many were actually spam? |
| Recall | TP / (TP + FN) | Of all real spam messages, how many were detected? |
| F1 | 2 × Precision × Recall / (Precision + Recall) | Harmonic mean of precision and recall |
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Proportion of all predictions that were correct |

These definitions follow the standard classification metrics used by scikit-learn.

Accuracy can be misleading when classes are imbalanced. For example, if 95% of messages are ham, a model that predicts ham for every message can achieve 95% accuracy while detecting no spam at all. Precision and recall reveal this problem more clearly because they focus on the positive class and its errors.

### 6. Handling Class Imbalance

There are several ways to handle class imbalance.

**Class weighting** gives more importance to examples from the minority class during training. In Logistic Regression, `class_weight="balanced"` automatically assigns weights inversely related to class frequencies. The advantage is that it does not require creating new training examples, but it can increase false positives because the model is encouraged to be more sensitive to the minority class.

**Resampling** changes the training data by oversampling the minority class, undersampling the majority class, or using techniques such as synthetic sampling. Oversampling preserves more majority-class information but can increase the risk of overfitting duplicated or synthetic minority examples. Undersampling is simpler but can discard useful majority-class information.

**Changing the decision threshold** changes the probability level required before predicting the positive class. Lowering the threshold can increase recall because more messages are classified as spam, but it can also increase false positives and reduce precision. Precision-recall analysis illustrates this trade-off.

The best method depends on the cost of the errors. For a spam filter, catching more spam may be valuable, but incorrectly blocking an important legitimate message can also be costly.

### 7. Case Study: SMS Spam Detection

A recent study by Şahin, Şahin, and Salah investigated how feature representation affects classical machine learning models for SMS spam detection. The study evaluated Naive Bayes, Random Forest, and Logistic Regression under different feature configurations using 5-fold cross-validation. The researchers focused on the SMS Spam Collection dataset and examined the problem under imbalanced short-text conditions.

The study found that the representation of the text had a significant effect on model performance. Naive Bayes achieved the strongest reported performance in their experiments, reaching 98.445% accuracy with an information-gain-based feature representation, while Logistic Regression performed lower in their comparison. The authors also emphasized that reducing false positives is an important practical requirement for SMS filtering because legitimate messages should not be incorrectly blocked.

This case study is relevant to this assignment because it demonstrates that there is no single classifier that is always best. Feature representation, class distribution, evaluation procedure, and the cost of different errors all affect which model is appropriate for an SMS spam filter.

---

# Part B: Practical

## 1. Explore

The raw dataset contains 5,582 rows, 20 missing text values, and 430 duplicate text values. Its normalized spam share is 13.38%. The original label counts include inconsistent forms such as `HAM `, `Ham`, `ham.`, `Spam`, and ` ham`, which the processing script normalizes.

## 2. Clean and Split

The processing script removes 20 missing-text rows, reducing 5,582 rows to 5,562, and then removes 411 duplicate-text rows, leaving 5,151 rows. The cleaned labels are 4,498 ham and 653 spam, with a 12.68% spam share. The classifier uses an 80/20 split with `random_state=7`: 4,120 training messages have a 12.67% spam share and 1,031 test messages have a 12.71% spam share. The shares are close because stratification preserves the label proportions.

## 3. Five Pipelines

Five pipelines are trained using the same training and test split:

1. CountVectorizer + MultinomialNB
2. TF-IDF + MultinomialNB
3. TF-IDF + Logistic Regression
4. TF-IDF + balanced Logistic Regression
5. TF-IDF with English stopwords + balanced Logistic Regression

Using the same split makes the comparison more meaningful because differences in performance are less likely to come from different test examples.

## 4. Comparison Table

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| CountVectorizer + MultinomialNB | 0.984 | 0.974 | 0.893 | 0.932 |
| TF-IDF + MultinomialNB | 0.953 | 1.000 | 0.634 | 0.776 |
| TF-IDF + Logistic Regression | 0.970 | 0.990 | 0.771 | 0.867 |
| TF-IDF + Balanced Logistic Regression | 0.982 | 0.938 | 0.916 | 0.927 |
| TF-IDF + English Stopwords + Balanced Logistic Regression | 0.978 | 0.920 | 0.901 | 0.911 |

The best spam recall is Model 4, balanced TF-IDF Logistic Regression, at 0.916. CountVectorizer worked better than TF-IDF with Naive Bayes on this split: recall was 0.893 versus 0.634, and F1 was 0.932 versus 0.776.

## 5. Confusion Matrices

For the confusion matrices in this assignment, the script uses the order `[spam, ham]`.

Therefore:

```text
              Predicted
              spam    ham
Actual spam    TP     FN
Actual ham     FP     TN
```

The actual values are Model 3: TP=101, FP=1, FN=30, TN=899. Model 4: TP=120, FP=8, FN=11, TN=892.

## 6. Metrics by Hand

For Model 4, the calculations are:

```text
Precision = TP / (TP + FP)

Recall = TP / (TP + FN)

F1 = 2 × Precision × Recall / (Precision + Recall)
```

Using the output values, precision is `120/(120+8)=0.9375`, recall is `120/(120+11)=0.9160`, and F1 is `0.9266`. These match the classification report.

## 7. Class Imbalance

Model 3 caught 101 spam messages and Model 4 caught 120, so balancing caught 19 additional spam messages. False alarms increased from 1 to 8, which means 7 additional ham messages were incorrectly flagged. This is the recall–false-alarm trade-off caused by giving the minority class more weight.

## 8. What the Model Learned

Model 4's Logistic Regression coefficients can be inspected by matching each coefficient with its TF-IDF feature name. Positive weights push predictions toward spam, while negative weights push them toward ham.

The strongest positive features were `call`, `txt`, `text`, `free`, `claim`, `stop`, `reply`, `mobile`, `www`, and `150p`. The strongest negative features were `me`, `my`, `ok`, `that`, `lt`, `gt`, `come`, `it`, `can`, and `how`. Most make sense because promotional/contact terms are common in spam and conversational terms in ham; `lt` and `gt` are surprising dataset artefacts.

## 9. Error Analysis

The script prints five missed spam messages and five false alarms from Model 4.

A **missed spam** is a false negative, meaning that the real message was spam but the model predicted ham. A **false alarm** is a false positive, meaning that a real ham message was classified as spam.

The model missed 11 spam messages and produced 8 false alarms. Missed spam included ringtone, dating, sports, and unusual short-code messages, which can look unlike the dominant promotional spam patterns. False alarms included messages about calls, mobile phones, and short questions, showing that shared words such as `call` and `mobile` can confuse the classifier.

## 10. New Messages

Five new messages are tested with Model 4. The script prints the predicted label and spam probability for each message.

The predictions were: two clear spam messages at probabilities 0.969 and 0.966, followed by ham messages at 0.085, 0.352, and 0.041. None of these five predictions was obviously wrong. The appointment/notes-style message at 0.352 is the most uncertain because it is closest to the 0.5 decision boundary.

## Model Choice for a Phone Spam Filter

For a phone spam filter, I would choose the model based mainly on spam recall, spam precision, F1-score, and the confusion matrix rather than accuracy alone. Missing spam allows unwanted or potentially harmful messages through, but a false alarm can also be serious because a legitimate message could be hidden or blocked. Therefore, I would prefer a model that catches a high proportion of spam while keeping false alarms at an acceptable level, and I would use the actual results from Models 3 and 4 to make the final choice rather than selecting a model only because it is theoretically more suitable.
 
# References

1. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.

2. Jurafsky, D., & Martin, J. H. *Speech and Language Processing*. 3rd ed. draft.

3. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.

4. scikit-learn developers. *train_test_split documentation*.

5. scikit-learn developers. *MultinomialNB documentation*.

6. scikit-learn developers. *LogisticRegression documentation*.

7. scikit-learn developers. *Precision, Recall, F-score and classification metrics*.

8. scikit-learn developers. *Precision-Recall documentation*.

9. Şahin, M. S., Şahin, D. Ö., & Salah, A. F. (2026). *Revisiting SMS Spam Detection: The Impact of Feature Representation on Classical Machine Learning Models*. Electronics, 15(4), 894.
