# Part B – Practical

## Task 1 – Data Exploration

The original SMS dataset contains 5,572 messages. There are 0 missing messages and 403 duplicate messages. The dataset contains 4,825 ham messages and 747 spam messages. Spam represents 13.41% of the original dataset.

## Task 2 – Cleaning and Train/Test Split

I removed missing messages and duplicate messages using pandas. The cleaned dataset contains 5,158 unique messages, including 4,516 ham messages and 642 spam messages. I used an 80/20 stratified train/test split with `random_state=7`.

- Training rows: 4,126
- Testing rows: 1,032
- Training spam share: 12.46%
- Testing spam share: 12.40%

The spam shares are close because stratification preserves approximately the same class distribution in both sets.

## Task 3 – Five Classification Pipelines

I trained and evaluated five machine learning pipelines:

1. CountVectorizer + Multinomial Naive Bayes
2. TF-IDF + Multinomial Naive Bayes
3. TF-IDF + Logistic Regression
4. TF-IDF + Balanced Logistic Regression
5. TF-IDF with English stop words + Balanced Logistic Regression

All five models used the same training and testing split.

## Task 4 – Model Comparison

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| CountVectorizer + NB | 0.9835 | 0.9744 | 0.8906 | 0.9306 |
| TF-IDF + NB | 0.9564 | 1.0000 | 0.6484 | 0.7867 |
| TF-IDF + LR | 0.9690 | 0.9898 | 0.7578 | 0.8584 |
| Balanced TF-IDF + LR | 0.9748 | 0.8696 | 0.9375 | 0.9023 |
| TF-IDF + Stop Words + Balanced LR | 0.9816 | 0.9360 | 0.9141 | 0.9249 |

Model 4, Balanced Logistic Regression, achieved the best spam recall of 0.9375. CountVectorizer performed better than TF-IDF with Multinomial Naive Bayes on this split because it achieved a higher spam F1-score (0.9306 compared with 0.7867).

## Task 5 – Confusion Matrices

### Model 3 – TF-IDF + Logistic Regression

- True Negative (TN): 903
- False Positive (FP): 1
- False Negative (FN): 31
- True Positive (TP): 97

### Model 4 – Balanced TF-IDF + Logistic Regression

- True Negative (TN): 886
- False Positive (FP): 18
- False Negative (FN): 8
- True Positive (TP): 120

Model 4 detected more spam messages but also incorrectly classified more normal messages as spam.

## Task 6 – Metrics by Hand

Using Model 4:

**Precision**

Precision = TP / (TP + FP)

= 120 / (120 + 18)

= 120 / 138

= 0.8696

**Recall**

Recall = TP / (TP + FN)

= 120 / (120 + 8)

= 120 / 128

= 0.9375

**F1-score**

F1 = 2 × (Precision × Recall) / (Precision + Recall)

= 2 × (0.8696 × 0.9375) / (0.8696 + 0.9375)

= 0.9023

The hand-calculated metrics match the classification report after rounding.

## Task 7 – Class Imbalance

Balanced Logistic Regression detected 23 more spam messages than ordinary Logistic Regression. However, it also caused 17 additional false alarms. Class weighting improved the model's ability to recognize the minority spam class by giving it greater importance during training.

## Task 8 – What the Model Learned

The ten words with the largest positive weights were:

1. call
2. txt
3. stop
4. free
5. text
6. uk
7. claim
8. mobile
9. reply
10. 150p

The ten words with the most negative weights were:

1. me
2. my
3. that
4. ok
5. it
6. gt
7. lt
8. but
9. come
10. da

Positive weights indicate words associated with spam, while negative weights indicate words associated with ham. These results make sense because words such as "free", "claim", and "prize-related" language are common in promotional spam messages. However, individual words do not always determine the meaning of a complete message.

## Task 9 – Error Analysis

### Missed Spam Messages

The model missed some spam messages, including financial promotions, ringtone notifications, and quiz-related promotional messages. One pattern is that some spam messages do not contain the typical words associated with spam, making them difficult to identify.

### False Alarms

The model incorrectly classified some normal messages as spam. Examples included messages asking someone to call back or saying that the sender was free. One pattern is that ordinary messages can contain words such as "call" and "free", which are also commonly associated with spam.

## Task 10 – New Messages

I tested five new messages using Model 4.

| Message | Prediction | Spam Probability |
|---|---|---:|
| Congratulations! You have won a free cash prize. Call now to claim. | Spam | 0.9951 |
| URGENT! You have been selected for a free gift. Reply WIN now. | Spam | 0.9813 |
| Hey, are we still meeting tomorrow at the library? | Ham | 0.0383 |
| I will call you when I arrive home. | Ham | 0.2513 |
| Your account has won a special reward. Claim your free offer today. | Spam | 0.9507 |

The model correctly classified all five messages according to their intended categories. The fourth message had a relatively higher spam probability than the other ham message because it contained the word "call", which can also appear in spam messages. This demonstrates that predictions are based on learned patterns rather than perfect understanding of meaning.

## Model Selection

I would choose Balanced Logistic Regression (Model 4) for a phone spam filter when detecting as much spam as possible is the main priority. It achieved 93.75% spam recall and detected 120 out of 128 spam messages, missing only 8. However, it also produced 18 false alarms. For a phone, false alarms can be particularly harmful because important legitimate messages may be incorrectly classified as spam. Therefore, the choice depends on balancing spam detection with protecting normal messages. Model 5 is also a strong alternative because it achieved 98.16% accuracy, 91.41% spam recall, and 93.60% spam precision.
