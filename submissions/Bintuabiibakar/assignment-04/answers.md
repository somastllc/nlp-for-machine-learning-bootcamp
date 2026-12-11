# Assignment 4

## Research (draft — case study results not independently verified)

### 1.
Supervised text classification learns from labeled text. Binary: spam versus ham; multiclass: one news topic; multilabel: a complaint tagged billing and delivery.

### 2.
A train/test split separates learning and evaluation. Stratification preserves approximate class proportions. Remove duplicate texts before splitting to prevent memorization across sets; use validation for choices, not test results.

### 3.
Multinomial Naive Bayes estimates class priors and class-specific token likelihoods, scoring classes by log prior plus weighted log likelihoods. Conditional independence of tokens is the naive assumption; useful lexical signals can still discriminate classes despite dependencies.

### 4.
Logistic regression estimates spam probability with sigmoid(b+w·x). Positive coefficients raise log odds and negative coefficients lower them, holding other features fixed. Coefficients are associations, not causes.

### 5.
Precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN), accuracy=(TP+TN)/total. A majority-only classifier may achieve high accuracy while missing every spam message.

### 6.
Class weights increase minority error cost; oversampling repeats minority examples and may overfit; undersampling discards majority information. Lowering the spam threshold generally increases recall at the cost of false alarms. Tune using validation.

### 7.
Case study to verify: Almeida, Hidalgo and Yamakami (2011), Contributions to the Study of SMS Spam Filtering. The SMS Spam Collection contains labeled legitimate and spam messages; the paper compares classifiers. Exact feature settings and scores must be checked in the original paper.

## Practical

1–2. Raw labels contain capitalization, spaces and punctuation errors; normalized labels and duplicate removal yield 5151 messages. Stratification preserves roughly 12.7% spam in both splits.
3–4. Model 4 has highest recall; count NB beats TF-IDF NB on F1.
5–6. Model 3 TN=899 FP=1 FN=30 TP=101; model 4 TN=892 FP=8 FN=11 TP=120. Precision=120/128=.9375; recall=120/131=.9160; F1=240/259=.9266.
7. Balanced weights catch 19 more spam at cost of seven extra false alarms.
8. call and txt are positive; me and my negative. Call is also common in legitimate messages, so its weight is not proof of spam.
9–10. Inspect printed examples; ordinary conversational wording can hide spam, while promotional words may occur in legitimate messages.

For a phone filter I would consider model 1 for fewer false alarms, since legitimate messages should not be silently blocked. Validate thresholds before deployment.

## Actual script output

```text
1 Explore
5582
20
430
label
ham      4822
spam      745
HAM         5
Ham         4
ham.        3
Spam        1
 ham        1
Spam        1
Name: count, dtype: int64
0.13346470798996776
2 Clean 5151
2 Split 4120 1031 0.12669902912621359 0.1270611057225994
3 Model 1               precision    recall  f1-score   support

         ham       0.98      1.00      0.99       900
        spam       0.97      0.89      0.93       131

    accuracy                           0.98      1031
   macro avg       0.98      0.94      0.96      1031
weighted avg       0.98      0.98      0.98      1031

3 Model 2               precision    recall  f1-score   support

         ham       0.95      1.00      0.97       900
        spam       1.00      0.63      0.78       131

    accuracy                           0.95      1031
   macro avg       0.97      0.82      0.87      1031
weighted avg       0.96      0.95      0.95      1031

3 Model 3               precision    recall  f1-score   support

         ham       0.97      1.00      0.98       900
        spam       0.99      0.77      0.87       131

    accuracy                           0.97      1031
   macro avg       0.98      0.88      0.93      1031
weighted avg       0.97      0.97      0.97      1031

3 Model 4               precision    recall  f1-score   support

         ham       0.99      0.99      0.99       900
        spam       0.94      0.92      0.93       131

    accuracy                           0.98      1031
   macro avg       0.96      0.95      0.96      1031
weighted avg       0.98      0.98      0.98      1031

3 Model 5               precision    recall  f1-score   support

         ham       0.99      0.99      0.99       900
        spam       0.92      0.90      0.91       131

    accuracy                           0.98      1031
   macro avg       0.95      0.94      0.95      1031
weighted avg       0.98      0.98      0.98      1031

4 Comparison  model  accuracy  precision   recall       F1
     1  0.983511   0.975000 0.893130 0.932271
     2  0.953443   1.000000 0.633588 0.775701
     3  0.969932   0.990196 0.770992 0.866953
     4  0.981571   0.937500 0.916031 0.926641
     5  0.977692   0.921875 0.900763 0.911197
5 matrices [[899   1]
 [ 30 101]] [[892   8]
 [ 11 120]]
6 manual 120 8 11 892 0.9375 0.916030534351145 0.9266409266409267
7 extra caught / alarms 19 7
8 weights [('me', np.float64(-2.9767265684924027)), ('my', np.float64(-2.624751443020558)), ('ok', np.float64(-2.0667560682173614)), ('that', np.float64(-1.9078911224710076)), ('lt', np.float64(-1.8807547258217745)), ('gt', np.float64(-1.8741500464145222)), ('come', np.float64(-1.768252224127216)), ('it', np.float64(-1.6594965710566394)), ('can', np.float64(-1.6398813381775252)), ('how', np.float64(-1.61250738935097))] [('150p', np.float64(2.9601241032549774)), ('www', np.float64(3.1506155296849356)), ('mobile', np.float64(3.158810222986226)), ('reply', np.float64(3.1988005107086233)), ('stop', np.float64(3.2196471549504153)), ('claim', np.float64(3.263085974382074)), ('free', np.float64(3.4709632093304865)), ('text', np.float64(3.6145657251941175)), ('txt', np.float64(4.831838955256764)), ('call', np.float64(5.006932581489595))]
9 missed                                 ringtoneking 84484
Sorry I missed your call let's talk when you ha...
dating:i have had two of these. Only started af...
                                     2/2 146tf150p
Goal! Arsenal 4 (Henry, 7 v Liverpool 2 Henry s...
false alarms Host-based IDPS for linux systems.
    Have you heard from this week?
  Why didn't u call on your lunch?
            I liked the new mobile
            Waiting for your call.
10 new [('Claim your cash reward now', 'spam', np.float64(0.9337403047695373)), ('Urgent free voucher reply WIN', 'spam', np.float64(0.9760162480937888)), ('Meet me at the library', 'ham', np.float64(0.045128605487214514)), ('Please bring my notebook', 'ham', np.float64(0.1380815082515744)), ('Free lunch at our office tomorrow', 'ham', np.float64(0.32813629238526487))]

```

## References (verification required)

Almeida et al. (2011). https://doi.org/10.1145/2034691.2034742

Scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html
