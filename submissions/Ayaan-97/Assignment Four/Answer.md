# Classical Classification


## Supervised Text Classification 

**Supervised text classification** is a Machine Learning technique that teaches a computer to classify text into predefined categories using labelled training data. Each training example contains a text document and its correct category (label). The model learns patterns from the labelled examples and uses that knowledge to predict the category of new, unseen text. For example, an email classification system can learn from previously labelled emails to identify whether a new email is spam or not spam.

There are three main types of supervised text classification. **Binary classification** assigns text to one of two categories, such as spam or not spam. **Multiclass classification** assigns text to one category from three or more possible categories, such as classifying customer reviews as positive, negative, or neutral. **Multilabel classification** allows one text document to belong to multiple categories at the same time, such as a news article being labelled as both politics and international news.

## 2. Explain the train/test split and stratification.

The **train/test split** is the process of dividing a dataset into two separate parts. The training set is used to teach the Machine Learning model, while the test set is used to evaluate how well the trained model performs on new, unseen data. For example, a dataset containing 1,000 text messages could be divided into 800 training messages (80%) and 200 testing messages (20%). **Stratification** ensures that both sets maintain approximately the same proportion of each class as the original dataset. For example, if 30% of the messages are spam, stratification helps maintain approximately 30% spam messages in both sets.

Duplicates must be removed before splitting because identical or very similar documents could appear in both the training and testing sets. This causes **data leakage**, allowing the model to memorize examples instead of learning general patterns. As a result, the test accuracy may appear higher than the model's actual performance. The test set must never influence model choices, feature selection, hyperparameter tuning, or other development decisions because it is supposed to represent completely unseen data. If we repeatedly use test results to improve the model, it becomes indirectly trained on the test set, making the final evaluation unreliable.

## 3. Explain how Multinomial Naive Bayes classifies text. 

**Multinomial Naive Bayes (MNB)** is a supervised Machine Learning algorithm commonly used for text classification, especially spam detection and sentiment analysis. It calculates the probability that a document belongs to a particular class by examining the words it contains and how frequently those words appear in each class. For example, if an email contains words such as "winner," "prize," and "free," the model may calculate a higher probability that the email belongs to the spam category. It uses Bayes' theorem to compare the probabilities of different classes and selects the class with the highest probability.

The word **naive** refers to the assumption that all words are conditionally independent of one another when the class is known. This means the algorithm treats each word as contributing independently to the classification decision, even though words in real sentences are often related. Despite this simplified assumption, Naive Bayes works well for text because many text classification tasks can be solved using word frequencies and patterns. It is also fast, requires relatively little training data, and performs efficiently with high-dimensional text features such as Bag of Words and TF-IDF.

## 4. Explain how Logistic Regression classifies text.

**Logistic Regression** is a supervised Machine Learning algorithm that can classify text by calculating the probability that a document belongs to a particular category. It first converts text into numerical features using techniques such as Bag of Words or TF-IDF. The algorithm then combines these features with learned coefficients (weights) to calculate a score and convert it into a probability. For binary classification, a probability of 0.5 or higher is commonly classified as positive, while a probability below 0.5 is classified as negative. For multiclass classification, Logistic Regression can use strategies such as multinomial classification to select the most likely category.

Feature weights explain how individual words influence the model's predictions. A positive weight means that a word increases the likelihood of a particular class, while a negative weight means that it decreases the likelihood. For example, in spam detection, words such as "prize" and "winner" may have strong positive weights for the spam category, while words such as "meeting" and "project" may have negative weights. By examining the words with the highest positive and negative weights, researchers can understand which features the model has learned and whether its decisions are reasonable.

## 5. Define precision, recall, F1 and accuracy using the confusion matrix. 

A **confusion matrix** is a table used to evaluate a classification model by comparing its predicted labels with the actual labels. It contains four important values: True Positive (TP), when the model correctly predicts a positive class; True Negative (TN), when it correctly predicts a negative class; False Positive (FP), when it incorrectly predicts a positive class; and False Negative (FN), when it incorrectly predicts a negative class. **Precision** measures how many predicted positive examples are actually positive (TP / (TP + FP)). **Recall** measures how many actual positive examples the model correctly identifies (TP / (TP + FN)). **F1-score** is the harmonic mean of precision and recall (2 × Precision × Recall / (Precision + Recall)).

**Accuracy** measures the percentage of all predictions that are correct, calculated as (TP + TN) / (TP + TN + FP + FN). However, accuracy can be misleading when working with an imbalanced dataset because one class contains significantly more examples than another. For example, imagine a dataset containing 1,000 emails, where 950 are normal and only 50 are spam. A model that predicts every email as normal achieves 95% accuracy, but it fails to identify any spam messages. Therefore, precision, recall, and F1-score are important evaluation metrics because they provide a clearer understanding of performance, especially when detecting minority classes.

## 6. Research methods for handling class imbalance.

**Class imbalance** occurs when one category in a dataset has significantly more examples than another. Several techniques can help solve this problem. The first method is **class weighting**, which assigns higher importance or penalties to errors involving the minority class during model training. This encourages the model to pay more attention to underrepresented examples without changing the original dataset. Another method is **oversampling**, which increases the number of minority-class examples by duplicating existing samples or generating synthetic examples. **Undersampling** reduces the number of majority-class examples to create a more balanced dataset.

Each technique has advantages and disadvantages. Class weighting is useful because it preserves all original training examples, but it may increase false positives if the minority class receives too much importance. Oversampling provides more examples for the model to learn from, but duplicating data can cause overfitting, while synthetic examples may introduce noise. Undersampling reduces training time and dataset size, but it can remove useful information from the majority class. Another method is **changing the decision threshold**, which adjusts the probability required to classify an example as positive. Lowering the threshold generally increases recall but may reduce precision, while raising it generally increases precision but may reduce recall. The best method depends on the problem and the cost of different classification errors.

## 7. Case study on spam detection or another text classification task.

**Case Study: SMS Spam Detection Using Machine Learning – Almeida, Hidalgo and Silva (2013).**

The research paper *Towards SMS Spam Filtering: Results under a New Dataset* by Tiago Almeida, José María Gómez Hidalgo, and Tiago Silva (2013) investigates how Machine Learning algorithms can identify spam and legitimate SMS messages. The researchers introduced a public SMS Spam Collection dataset containing 5,574 messages. The dataset included legitimate (ham) messages and unwanted (spam) messages collected from different sources. The researchers examined the text content of the messages and used textual information to help the models distinguish between spam and non-spam messages. An important part of their work was checking for duplicate and near-duplicate messages to make the evaluation more reliable.


The researchers compared several Machine Learning classification techniques, including Support Vector Machines (SVM) and other established classifiers. The models used text-based features to identify patterns associated with spam messages. The results showed that **Support Vector Machines achieved better performance than the other evaluated classifiers**, making SVM a useful baseline for future SMS spam detection research. This case study demonstrates that Machine Learning can automatically identify unwanted messages and reduce the need for manual filtering. It also highlights the importance of using a reliable dataset without duplicates when evaluating text classification models.


## **References**

1. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* ACM Symposium on Document Engineering. [Read research paper](https://www.scilit.com/publications/6005af590a770c551d4c958a01279f83?utm_source=chatgpt.com).
2. Almeida, T. A., Gómez Hidalgo, J. M., & Silva, T. P. (2013). *Towards SMS Spam Filtering: Results under a New Dataset.* International Journal of Information Security Science. [Read research paper](https://dergipark.org.tr/en/pub/ijiss/article/167834?utm_source=chatgpt.com).
3. *Key Insights into Recommended SMS Spam Detection Datasets.* Scientific Reports (2025). [Read research article](https://www.nature.com/articles/s41598-025-92223-1?utm_source=chatgpt.com).

**Conclusion:** Supervised text classification is an important Machine Learning technique that helps computers automatically organize and understand textual information. Algorithms such as Multinomial Naive Bayes and Logistic Regression can classify messages effectively, while proper data preparation, evaluation metrics, and class imbalance techniques help improve model reliability.