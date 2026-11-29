A1. Supervised Text Classification: A machine learning task where a model learns from labeled text data to classify new text    into predefined categories.
  Three common types of supervised text classification:
   1. Binary Classification
        Classifying text into only two categories.
        Example: Emails classified as Spam or Not Spam.

    2. Multiclass Classification
        Classifying text into one category from three or more possible categories.
        Example: News classified as Sports, Politics, or Business.

    3. Multilabel Classification
        Classifying one text into multiple categories at the same time.
        Example: A movie description labeled as Action, Romance, and Adventure.

A2. Train/Test Split and Stratification
    Train/Test Split: It is the process of dividing a dataset into two parts. The training set is used to teach the model, while the test set evaluates its performance on unseen data.

    Stratification: It ensures that the training and test sets maintain approximately the same proportion of each class as the original dataset.

    Why remove duplicates before splitting? Duplicate messages may appear in both sets, allowing the model to encounter the same text during training and testing. This can lead to misleadingly high evaluation results.

    Why should the test set never influence model choices? Using test data to select or tune models causes data leakage and produces biased performance estimates. The test set should only be used for final evaluation after model selection is complete.

A3. Multinomial Naive Bayes

    Multinomial Naive Bayes is a probabilistic machine learning algorithm that classifies text by using the frequency of words in each category. It calculates the probability of a document belonging to a particular class based on the words it contains.

    The naive assumption is that words are conditionally independent of each other given the class, meaning the model treats each word as an independent feature.

    Despite this simplified assumption, it works well for text classification because word frequencies often provide useful information about categories. It is also computationally efficient and performs well with high-dimensional text data.

A4. 
      Logistic Regression

    Logistic Regression is a supervised learning algorithm that classifies text by calculating the probability that it belongs to a particular category. It uses numerical text features, such as TF-IDF values, to make predictions.

    Feature weights represent the influence of individual words on the prediction. Positive weights push the prediction toward the positive class (Spam), while negative weights push it toward the negative class (Ham).

    By inspecting the largest positive and negative weights, we can identify which words strongly influence the model and understand patterns it has learned from the training data.

A5. Precision: Measures how many predicted positive cases are actually positive.

    Recall: Measures how many actual positive cases the model correctly identifies. 

    F1-score: The harmonic mean of precision and recall, balancing both metrics.

    Accuracy: Measures the proportion of all predictions that are correct. 

    Accuracy can be misleading on an imbalanced dataset because a model may achieve a high accuracy by predicting only the majority class while failing to identify the minority class. Therefore, precision, recall, and F1-score provide a more informative evaluation.

A6. Methods for Handling Class Imbalance

    There are several methods for handling class imbalance:

    1. Class Weights: Assigns higher weights to the minority class during training so that mistakes on that class have a greater impact. It can improve minority-class recall, but may also increase false positives.

    2. Resampling: Changes the class distribution by oversampling the minority class or undersampling the majority class. Oversampling may cause overfitting due to repeated examples, while undersampling may remove useful information.

    3. Changing the Decision Threshold: Adjusts the probability threshold used to assign class labels. Lowering the threshold can improve recall for the minority class, but may reduce precision by increasing false positives.

    Each method involves a trade-off between detecting more minority-class examples and avoiding incorrect positive predictions.
    Source 
     1. https://scikit-learn.org/stable/modules/classification_threshold.html?utm_source=chatgpt.com

A7. Case Study: SMS Spam Detection

    A study by Almeida, Gómez Hidalgo, and Yamakami (2011), titled Contributions to the Study of SMS Spam Filtering: New Collection and Results, investigated machine learning methods for detecting SMS spam.

    Dataset: The researchers used 5,574 SMS messages, consisting of 4,827 legitimate messages (Ham) and 747 spam messages.

    Features: They converted messages into text tokens using two different tokenization methods. They did not apply stop-word removal or stemming.

    Models Compared: The study evaluated several classifiers, including Naive Bayes, Linear Support Vector Machine (SVM), C4.5, K-Nearest Neighbors (KNN), and other machine learning algorithms.

    Results: Linear SVM achieved the best overall result, with 97.64% accuracy and 83.10% spam detection. It also blocked only 0.18% of legitimate messages. The study concluded that Linear SVM was a strong baseline for SMS spam detection.

    Conclusion: This study demonstrates that traditional machine learning algorithms can effectively classify SMS messages, with Linear SVM performing particularly well in this experiment.
    Source : Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering: New Collection and Results. Proceedings of the 2011 ACM Symposium on Document Engineering, 259–262.



# Part B – Practical

## Task 1: Explore the Dataset

The original SMS dataset contained 5,582 rows. During the initial exploration, I identified 20 missing text values and 430 duplicate text entries. The dataset contained two main categories: Ham and Spam.

The initial label counts were:
- Ham: 4,835
- Spam: 747

After preprocessing, the cleaned dataset contained 5,140 messages:
- Ham: 4,498
- Spam: 642
- Spam share: 12.5%

This shows that the dataset is imbalanced because normal messages are much more common than spam messages.

## Task 2: Clean and Split

I removed messages with missing text, normalized the labels, decoded HTML entities, normalized whitespace, and removed duplicate messages. The final cleaned dataset contained 5,140 messages with no missing or duplicate text values.

I used an 80/20 train/test split with `random_state=7` and stratification.

The results were:
- Training set: 4,112 messages
- Test set: 1,028 messages
- Training spam share: 12.5%
- Test spam share: 12.5%

The spam shares are the same because stratification maintained approximately the original class proportions in both sets.

## Task 3: Five Classification Pipelines

I trained and evaluated five classification pipelines using the same training and test sets:

1. CountVectorizer + MultinomialNB
2. TfidfVectorizer + MultinomialNB
3. TfidfVectorizer + LogisticRegression
4. TfidfVectorizer + LogisticRegression with `class_weight="balanced"`
5. TfidfVectorizer with English stop words + balanced LogisticRegression

Each pipeline converted text into numerical features and used a classifier to predict whether a message was Spam or Ham.

## Task 4: Model Comparison

The following table presents the results obtained from the five models. Precision, recall and F1 refer to the Spam class.

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Count + NB | 0.985 | 0.975 | 0.906 | 0.939 |
| TF-IDF + NB | 0.956 | 1.000 | 0.648 | 0.787 |
| TF-IDF + LR | 0.965 | 0.989 | 0.727 | 0.838 |
| Balanced LR | 0.981 | 0.915 | 0.930 | 0.922 |
| Stop Words + Balanced LR | 0.979 | 0.914 | 0.914 | 0.914 |

**Findings:**

Model 4, Balanced Logistic Regression, achieved the highest spam recall of 93%. CountVectorizer performed better than TF-IDF with Naive Bayes on this dataset, achieving 90.6% recall compared to 64.8% for TF-IDF.

## Task 5: Confusion Matrices

The confusion matrices were generated for Models 3 and 4.

**Model 3 – Logistic Regression**

| | Predicted Spam | Predicted Ham |
|---|---:|---:|
| Actual Spam | 93 | 35 |
| Actual Ham | 1 | 899 |

- True Positive (TP) = 93
- False Positive (FP) = 1
- False Negative (FN) = 35
- True Negative (TN) = 899

**Model 4 – Balanced Logistic Regression**

| | Predicted Spam | Predicted Ham |
|---|---:|---:|
| Actual Spam | 119 | 9 |
| Actual Ham | 11 | 889 |

- True Positive (TP) = 119
- False Positive (FP) = 11
- False Negative (FN) = 9
- True Negative (TN) = 889

Model 4 detected more spam messages but also produced more false alarms than Model 3.

## Task 6: Metrics by Hand

Using Model 4's confusion matrix:

- TP = 119
- FP = 11
- FN = 9

**Precision:**

Precision = TP / (TP + FP)

= 119 / (119 + 11) = 0.915

**Recall:**

Recall = TP / (TP + FN)

= 119 / (119 + 9) = 0.930

**F1-score:**

F1 = 2 × (Precision × Recall) / (Precision + Recall)

= 0.922

The manually calculated results matched the classification report, confirming that the calculations were correct.

## Task 7: Class Imbalance

I compared the standard Logistic Regression model with the balanced Logistic Regression model.

Model 4 detected 26 more spam messages than Model 3, but it also produced 10 additional false alarms.

This demonstrates that using `class_weight="balanced"` improved spam detection but increased the number of legitimate messages incorrectly classified as spam.

## Task 8: What the Model Learned

I inspected the feature weights of Model 4 to identify the words that most influenced its predictions.

**Top 10 Spam Words:**

`call`, `txt`, `text`, `uk`, `reply`, `www`, `free`, `stop`, `150p`, `claim`

**Top 10 Ham Words:**

`me`, `my`, `ok`, `that`, `it`, `am`, `come`, `can`, `but`, `da`

Most of these words make sense because terms such as "free", "claim", and "150p" are commonly associated with promotional spam messages. Words such as "me", "my", and "ok" are more common in normal conversations.

## Task 9: Error Analysis

I inspected five missed spam messages and five false alarms from Model 4.

Some missed spam messages contained sports information, links, promotional content, and unusual text patterns. These messages sometimes resembled ordinary conversations, making classification difficult.

Some false alarms were legitimate messages containing unusual words, technical terms, or conversational expressions. This suggests that the model sometimes struggles when normal and spam messages share similar vocabulary.

## Task 10: New Messages

I created five new messages and tested them using Model 4.

| Message | Prediction | Spam Probability |
|---|---|---:|
| Congratulations! You have won a free prize. Claim now! | Spam | 0.965 |
| URGENT! Call now to receive your cash reward. | Spam | 0.975 |
| Are we meeting tomorrow morning? | Ham | 0.066 |
| Hello, how are you doing today? | Ham | 0.085 |
| Please send me the assignment when you finish. | Ham | 0.101 |

The model correctly classified all five messages according to their intended categories. The spam messages received high spam probabilities, while the normal messages received low probabilities.

## Final Model Recommendation

For a phone spam filter, I would choose CountVectorizer with Multinomial Naive Bayes (Model 1). It achieved the highest accuracy of 98.5%, spam precision of 97.5%, and spam F1-score of 93.9%. Although Balanced Logistic Regression achieved the highest spam recall of 93%, it produced more false alarms. I consider false alarms particularly serious for a phone spam filter because legitimate messages, such as important notifications or verification codes, could be incorrectly marked as spam. Therefore, Model 1 provides a better balance between detecting spam and protecting legitimate messages in this experiment.