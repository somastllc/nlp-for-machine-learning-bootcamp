# Assignment 4: Classical Classification

**Goal:** Understand how a supervised text classifier is built and evaluated, including train/test splits, Naive Bayes, Logistic Regression, class imbalance, evaluation metrics, and error analysis.

# Part A: Research

## 1. Supervised Text Classification

Supervised text classification is a machine learning task in which a model learns to assign predefined labels to text using examples that already have known categories. During training, the model learns relationships between text features and their corresponding labels and uses these patterns to classify new, unseen text.

There are three main types:

- **Binary classification:** Assigns text to one of two classes. Example: SMS messages classified as spam or ham.
- **Multiclass classification:** Assigns text to one of more than two classes. Example: news articles classified as sports, politics, business, or technology.
- **Multilabel classification:** Allows one text to receive multiple labels. Example: a document categorized as both Machine Learning and NLP.

The main difference is whether each example can belong to only one class or multiple classes.

## 2. Train/Test Split and Stratification

A train/test split separates a dataset into two parts:

- **Training set:** Used to train the machine learning model.
- **Testing set:** Used to evaluate the model on unseen examples.

Stratification maintains approximately the same class proportions in both sets. This is especially important when working with imbalanced datasets.

Duplicates must be removed before splitting because identical messages appearing in both sets can cause data leakage and produce misleading evaluation results.

The test set should never influence model selection, preprocessing decisions, or hyperparameter tuning. Otherwise, it is no longer an independent evaluation set.

## 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm commonly used for text classification. It estimates the probability that a document belongs to a particular class based on the frequency of its words.

The word *naive* refers to its assumption that features are conditionally independent given the class label. Although words in natural language are not truly independent, the algorithm can still perform well because word frequencies provide useful information about document categories.

It is particularly effective with count-based text representations such as Bag of Words.

## 4. Logistic Regression

Logistic Regression is a supervised classification algorithm that estimates the probability of an input belonging to a particular class.

For text classification, messages are first converted into numerical features using techniques such as CountVectorizer or TF-IDF.

Each feature receives a coefficient (weight):

- **Positive weight:** Pushes predictions toward the positive class, such as spam.
- **Negative weight:** Pushes predictions toward the negative class, such as ham.
- **Weight near zero:** Has relatively little influence on the prediction.

Inspecting feature weights helps explain what the model has learned. For example, words such as `free`, `claim`, and `prize` may have positive weights, while ordinary conversational words may have negative weights.

## 5. Precision, Recall, F1 and Accuracy

For spam classification, spam is treated as the positive class.

| Metric | Formula | Meaning |
|---|---|---|
| Precision | TP / (TP + FP) | How many predicted spam messages were actually spam? |
| Recall | TP / (TP + FN) | How many actual spam messages were detected? |
| F1 | 2 × (Precision × Recall) / (Precision + Recall) | Harmonic mean of precision and recall. |
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Proportion of all correct predictions. |

The confusion matrix contains four outcomes:

- **TP:** Spam correctly classified as spam.
- **FP:** Ham incorrectly classified as spam.
- **FN:** Spam incorrectly classified as ham.
- **TN:** Ham correctly classified as ham.

Accuracy can be misleading on imbalanced datasets. For example, if 95% of messages are ham, a model predicting every message as ham achieves 95% accuracy while detecting no spam.

Therefore, precision, recall, and F1 are also important evaluation metrics.

## 6. Handling Class Imbalance

Class imbalance occurs when one class has significantly more examples than another. Several techniques can address this problem.

| Method | Description | Trade-off |
|---|---|---|
| Class Weights | Gives greater importance to the minority class during training. | Can improve recall but increase false positives. |
| Oversampling | Increases minority-class examples. | Can cause overfitting through repeated examples. |
| Undersampling | Reduces majority-class examples. | May remove useful training information. |
| Threshold Adjustment | Changes the probability required to predict a class. | Lower thresholds can improve recall but reduce precision. |

The best approach depends on the problem and the cost of classification errors. For spam detection, catching more spam is useful, but incorrectly blocking legitimate messages can also be harmful.

## 7. Case Study: SMS Spam Detection

Almeida, Gómez Hidalgo, and Yamakami (2011) investigated automatic SMS spam filtering using machine learning techniques.

Their research introduced the SMS Spam Collection dataset, containing 5,574 English SMS messages labeled as spam or ham.

The study investigated machine learning approaches for distinguishing unwanted messages from legitimate communication.

Text messages can be represented using word-frequency features, allowing classifiers such as Naive Bayes and other machine learning algorithms to identify patterns associated with spam.

The research demonstrates that automatic text classification can be used effectively for SMS filtering. It also highlights the importance of selecting suitable features and evaluating classification errors.

This case study is relevant because it shows how classical machine learning techniques can solve a real-world text classification problem.

# Part B: Practical

## 1. Explore

The processing script loads `sms_spam_raw.csv` and examines the dataset by checking:

- Number of rows and columns.
- Missing text values.
- Duplicate messages.
- Label distribution.
- Spam percentage.
- Example messages.

These checks help identify data quality problems before training the classification models.

## 2. Clean and Split

The preprocessing script removes missing messages, normalizes the text and labels, and removes duplicate messages before saving the cleaned dataset.

The classification script then loads the cleaned CSV and uses an 80/20 train/test split with `random_state=7` and stratification.

Stratification keeps the spam and ham proportions approximately consistent in both datasets, making the evaluation more representative.

## 3. Five Pipelines

Five classification pipelines were trained using the same train/test split:

1. CountVectorizer + MultinomialNB.
2. TF-IDF + MultinomialNB.
3. TF-IDF + Logistic Regression.
4. TF-IDF + Balanced Logistic Regression.
5. TF-IDF with English stopwords + Balanced Logistic Regression.

Using the same split makes the comparison fair because all models are evaluated on the same test examples.

## 4. Comparison Table

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Model 1 - CountVectorizer + NB | 0.977 | 0.970 | 0.845 | 0.903 |
| Model 2 - TF-IDF + NB | 0.930 | 1.000 | 0.440 | 0.612 |
| Model 3 - TF-IDF + Logistic Regression | 0.946 | 0.991 | 0.570 | 0.724 |
| Model 4 - TF-IDF + Balanced Logistic Regression | 0.977 | 0.924 | 0.886 | 0.905 |
| Model 5 - TF-IDF + Stopwords + Balanced Logistic Regression | 0.975 | 0.923 | 0.870 | 0.896 |

Model 4 achieved the highest spam recall (0.886) and F1-score (0.905).

For Naive Bayes, CountVectorizer performed better than TF-IDF. Model 1 achieved an F1-score of 0.903, compared with 0.612 for Model 2.

## 5. Confusion Matrices

The confusion matrices use the standard scikit-learn class order `[ham, spam]`.

**Model 3 - Logistic Regression**

```text
[[1348    1]
 [  83  110]]
```

- TN = 1348
- FP = 1
- FN = 83
- TP = 110

**Model 4 - Balanced Logistic Regression**

```text
[[1335   14]
 [  22  171]]
```

- TN = 1335
- FP = 14
- FN = 22
- TP = 171

Model 4 detected more spam messages but produced more false alarms than Model 3.

## 6. Metrics by Hand

Using Model 4:

- TP = 171
- FP = 14
- FN = 22

**Precision**

171 / (171 + 14) = 0.924

**Recall**

171 / (171 + 22) = 0.886

**F1**

2 × (0.924 × 0.886) / (0.924 + 0.886) = 0.905

These calculations match the classification report after rounding.

## 7. Class Imbalance

Model 3 detected 110 spam messages, while Model 4 detected 171.

Therefore:

- Additional spam detected: 171 - 110 = **61**.
- Additional false alarms: 14 - 1 = **13**.

Balanced Logistic Regression improved spam recall substantially, but the improvement came with more false positives.

## 8. What the Model Learned

Model 4 uses Logistic Regression coefficients to identify which words influence its predictions.

**Top positive features:**

| Feature | Weight |
|---|---:|
| call | 5.649560 |
| txt | 4.468106 |
| free | 4.378961 |
| to | 3.972732 |
| text | 3.963546 |
| stop | 3.503293 |
| your | 3.264882 |
| claim | 3.145137 |
| mobile | 3.052044 |
| or | 3.012214 |

**Top negative features:**

| Feature | Weight |
|---|---:|
| my | -2.438815 |
| me | -2.294871 |
| it | -2.140741 |
| that | -1.726157 |
| ok | -1.708764 |
| but | -1.523638 |
| come | -1.481953 |
| how | -1.385083 |
| can | -1.377699 |
| ll | -1.312271 |

Positive weights push predictions toward spam, while negative weights push predictions toward ham. Most features make sense because promotional words are common in spam and conversational words are more common in ham.

## 9. Error Analysis

Model 4's confusion matrix shows 22 missed spam messages and 14 false alarms.

Missed spam messages included:

- Promotional Christmas offers.
- Financial promotions.
- Unusual promotional messages.
- Messages containing phone numbers.

False alarms included:

- "Send me the new number"
- "On the road so cant txt"
- "Text her. If she doesnt reply let me know so i can have her log in"
- "Now am free call me pa."
- "Then get some cash together and I'll text jason"

The model sometimes misses unusual spam messages because they do not contain common spam vocabulary. It also incorrectly classifies normal messages containing words such as `free`, `call`, and `txt` as spam.

## 10. New Messages

Five new messages were tested using Model 4.

| New Message | Prediction | Spam Probability |
|---|---|---:|
| URGENT! You have won a free reward, claim now | spam | 0.96 |
| Are we still meeting for lunch tomorrow? | ham | 0.12 |
| Call this number to get your prize today | spam | 0.79 |
| Can you send me the notes from class? | ham | 0.16 |
| Congratulations! You have won a cash prize. Call now to claim. | spam | 0.98 |

The model correctly classified the promotional messages as spam and the ordinary personal messages as ham in this small test.

## Model Choice for a Phone Spam Filter

I would choose Model 4 - TF-IDF with Balanced Logistic Regression because it achieved the highest spam recall and F1-score among the five models.

It detected 61 more spam messages than Model 3, with 13 additional false alarms. For a phone spam filter, missing unwanted or potentially harmful messages can be costly. However, false alarms must also be minimized because legitimate messages should not be incorrectly blocked.

# References

1. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259–262. https://doi.org/10.1145/2034691.2034742

2. McCallum, A., & Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*. https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf

3. Jurafsky, D., & Martin, J. H. *Speech and Language Processing*. 3rd edition draft. https://web.stanford.edu/~jurafsky/slp3/

4. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

5. He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239