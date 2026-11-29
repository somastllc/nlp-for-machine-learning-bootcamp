# Assignment 4 – Classical Classification

**Author:** Ali Omar Abdi     
**Subject:** Natural Language Processing (NLP)  

## Part A: Research Questions

### 1. Supervised Text Classification

Supervised text classification is a machine learning task where a model learns from texts that already have labels. During training, it studies the link between the words in each text and its correct label. After training, it uses what it learned to label new texts it has never seen.

**Example:** A model is trained on thousands of SMS messages labeled *Spam* or *Ham*. Later, it labels a new message by itself.

| Type | What it does | Real-life example |
|---|---|---|
| **Binary** | Chooses one of **two** classes | An SMS is *Spam* or *Ham* |
| **Multiclass** | Chooses **exactly one** class from three or more | A news article is *Politics*, *Education*, *Sports*, or *Technology* |
| **Multilabel** | Gives **one or more** labels to the same text | A movie description is tagged *Action* and *Comedy* at the same time |

**In short:** binary has two classes, multiclass has many classes but one label per text, and multilabel allows many labels per text.

**References**

- Kowsari, K., Jafari Meimandi, K., Heidarysafa, M., Mendu, S., Barnes, L., & Brown, D. (2019). Text classification algorithms: A survey. *Information, 10*(4), 150. https://doi.org/10.3390/info10040150

---

### 2. Train/Test Split and Stratification

A **train/test split** divides the data into two parts.

| Part | Purpose |
|---|---|
| Training set | The model learns patterns from it |
| Test set | We measure the model on data it has never seen |

**Stratification** keeps the class shares the same in both parts. If the full dataset is 80% ham and 20% spam, both the training and test sets will also be about 80% and 20%. This is important when one class is small, because a random split could leave too little spam in the test set.

**Why remove duplicates before splitting?** If the same message is in both sets, the model has already seen the "new" message during training. The test score then looks better than it really is. This problem is called **data leakage**.

**Why must the test set never influence model choices?** If we use test results to pick a model or tune settings, the test set is no longer "unseen". Our final score becomes too optimistic. Instead, we should choose models using a validation set or cross-validation, and use the test set only once, at the end.

**References**

- Scikit-learn Developers. (n.d.). *train_test_split*. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
- Kuhn, M., & Johnson, K. (2013). *Applied predictive modeling*. Springer.
- AWS. (n.d.). *Splits and data leakage*. https://docs.aws.amazon.com/prescriptive-guidance/latest/ml-operations-planning/splits-leakage.html

---

### 3. Multinomial Naive Bayes

Multinomial Naive Bayes is a probability-based classifier. It uses **Bayes' theorem** and the word counts in a message to find the most likely class.

First, the text is turned into numbers (for example, with CountVectorizer). The model then learns two things from the training data:

| What it learns | Example |
|---|---|
| **Class probability:** how common each class is | If 20% of messages are spam, P(Spam) = 0.20 |
| **Word probability:** how likely each word is in each class | "prize" is more likely in spam than in ham |

For a new message, the model combines the class probability with the word probabilities for each class. It then predicts the class with the highest score.

**The "naive" assumption.** The model assumes that, once the class is known, every word is independent of the other words. In "Win a free prize", it treats "win", "free", and "prize" as separate clues. This is not true in real language, because these words often appear together.

**Why it still works well for text:**
- Each word adds a small clue, so even with the wrong assumption, the final choice is often still correct.
- It is fast and works well with many words and little data.
- Smoothing (Laplace) stops a word that was never seen in a class from making the probability zero.

**References**

- McCallum, A., & Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*, 41–48.
- Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). Tackling the poor assumptions of Naive Bayes text classifiers. *Proceedings of the 20th International Conference on Machine Learning (ICML)*, 616–623.
- Scikit-learn Developers. (n.d.). *MultinomialNB*. https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html

---

### 4. Logistic Regression

Logistic Regression is a classifier that estimates the **probability** that a message belongs to a class. First, the text is turned into numbers (for example, with TF-IDF). The model then learns **one weight for each word**. It adds the weights of the words in the message and converts the total into a probability between 0 and 1 with the sigmoid function. If the spam probability is above the threshold (usually 0.5), the message is labeled spam.

**What the weights mean** (when spam is the positive class):

| Weight | Meaning | Example (illustrative only) |
|---|---|---|
| Positive | Pushes the prediction toward **spam** | "free": +2.5 |
| Negative | Pushes the prediction toward **ham** | "meeting": −2.0 |
| Close to zero | Has little effect | — |

**How to inspect what the model learned.** After training, read the weights from `coef_` and the words from the vectorizer, then sort them:

```python
vectorizer = model.named_steps["vectorizer"]
classifier = model.named_steps["classifier"]

words = vectorizer.get_feature_names_out()
weights = classifier.coef_[0]
```

The highest weights are the strongest spam words. The lowest (most negative) weights are the strongest ham words.

**Be careful:** A weight shows a pattern in the training data. It does not prove that a word always means spam.

**References**

- Scikit-learn Developers. (n.d.). *LogisticRegression*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- Jurafsky, D., & Martin, J. H. (2025). *Speech and language processing* (3rd ed. draft). https://web.stanford.edu/~jurafsky/slp3/

---

### 5. Accuracy, Precision, Recall, and F1

A **confusion matrix** compares real labels with predicted labels. Here, spam is the positive class.

| | Predicted spam | Predicted ham |
|---|---|---|
| **Actual spam** | TP (true positive) | FN (false negative, missed spam) |
| **Actual ham** | FP (false positive, false alarm) | TN (true negative) |

| Metric | Formula | Simple meaning |
|---|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | How many predictions were correct |
| Precision | TP / (TP + FP) | Of messages marked spam, how many were really spam |
| Recall | TP / (TP + FN) | Of all real spam, how many we caught |
| F1 | 2 × (Precision × Recall) / (Precision + Recall) | One score that balances precision and recall |

**Why accuracy can mislead on imbalanced data.** Imagine 950 ham and 50 spam messages. A model that predicts "ham" every time gets 95% accuracy, but it catches 0 of the 50 spam messages. Precision, recall, and F1 for the spam class show this problem clearly.

**References**

- Scikit-learn Developers. (n.d.). *Metrics and scoring: Quantifying the quality of predictions*. https://scikit-learn.org/stable/modules/model_evaluation.html
- Scikit-learn Developers. (n.d.). *confusion_matrix*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
- Scikit-learn Developers. (n.d.). *f1_score*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html

---

### 6. Handling Class Imbalance

Class imbalance means one class has many more examples than another. A model can then lean toward the big class and miss the small one.

| Method | What it does | Trade-off |
|---|---|---|
| **Class weights** | Makes mistakes on the small class count more during training (`class_weight="balanced"`) | No data is changed, and recall usually goes up. But false alarms can increase and precision can drop. |
| **Oversampling** | Adds more copies or new samples of the small class | Helps the model learn the small class, but can cause overfitting |
| **Undersampling** | Removes examples from the big class | Faster and more balanced, but throws away useful data |
| **Threshold change** | Changes the probability cutoff (for example, 0.30 instead of 0.50) | A lower cutoff catches more spam but flags more good messages. A higher cutoff does the opposite. |

**Important:** Resampling must be done on the training data only, after the split. Doing it before the split causes data leakage. Thresholds and weights should be tuned on validation data, not on the test set.

The best method depends on which mistake costs more. For SMS filtering, that means deciding if a missed spam or a blocked real message is worse.

**References**

- Scikit-learn Developers. (n.d.). *LogisticRegression*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- Scikit-learn Developers. (n.d.). *Tuning the decision threshold for class prediction*. https://scikit-learn.org/stable/modules/classification_threshold.html
- Imbalanced-learn Developers. (n.d.). *Common pitfalls and recommended practices*. https://imbalanced-learn.org/stable/common_pitfalls.html
- Imbalanced-learn Developers. (n.d.). *Over-sampling*. https://imbalanced-learn.org/stable/over_sampling.html
- Imbalanced-learn Developers. (n.d.). *Under-sampling*. https://imbalanced-learn.org/stable/under_sampling.html
- He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284.

---

### 7. Case Study: SMS Spam Detection with Classical Machine Learning

**Paper:** Soysaldı Şahin, M., Şahin, D. Ö., & Salah, A. F. (2026). Revisiting SMS spam detection: The impact of feature representation on classical machine learning models. *Electronics, 15*(4), 894. https://doi.org/10.3390/electronics15040894

**Goal:** The authors wanted to know which text features and which classical classifiers work best for SMS spam, and whether the choice of features matters more than the choice of model.

| Part | Summary |
|---|---|
| **Data** | The SMS Spam Collection: 5,574 messages (747 spam = 13.4%, 4,827 ham = 86.6%). The data is imbalanced. |
| **Preprocessing** | Lowercasing, removing numbers, symbols and punctuation, tokenizing, removing stop words, and lemmatization |
| **Features (7)** | Count Vectorization, Binary Bag of Words, TF-IDF, word n-grams, character 3-grams, Enhanced TF-IDF (TF-IDF plus six extra features such as message length and URL use), and a Hybrid of word and character features |
| **Models (6)** | Naive Bayes, Linear SVM, RBF SVM, Random Forest, K-Nearest Neighbors, Logistic Regression |
| **Evaluation** | 42 combinations (7 × 6), tested with stratified 10-fold cross-validation. No class weights or resampling were used. |

**Best result:** Character 3-grams with Logistic Regression.

| Metric | Result |
|---|---:|
| Accuracy | 98.55% |
| Spam precision | 98.55% |
| Spam recall | 90.50% |
| F1-score | 94.32% |
| AUC | 0.9893 |

In the confusion matrix, 4,817 ham messages were correct and only 10 were wrongly marked as spam. The model caught 676 spam messages and missed 71.

**Main findings:**
- Feature representation mattered more than classifier complexity.
- Character-level features did best, because they handle misspellings and tricks used by spammers.
- Linear SVM gave almost the same results as Logistic Regression.
- Naive Bayes had lower recall and F1 on the spam class, even though its accuracy was high.

**Limits:** The dataset is from around 2012 and in English only, so results may not hold for modern or other-language spam. The authors also did not run statistical significance tests.

**Why it matters here:** It uses the same dataset and the same kind of models as this assignment, and it also warns that accuracy alone is not enough.

**References**

- Soysaldı Şahin, M., Şahin, D. Ö., & Salah, A. F. (2026). Revisiting SMS spam detection: The impact of feature representation on classical machine learning models. *Electronics, 15*(4), 894. https://doi.org/10.3390/electronics15040894
- Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 2011 ACM Symposium on Document Engineering*. https://doi.org/10.1145/2034691.2034742
- Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

---

## Part B: Practical Work

All numbers below come from my own run (`output.txt`). Spam is the positive class. Where a number was not printed in the output, I calculated it from printed counts and say so.

### Task 1: Explore the data

The raw file had **5,572 rows and 5 columns**. Only `v1` (label) and `v2` (text) were useful. The other three columns were almost empty (50, 12, and 6 filled values), so I removed them and renamed the columns to `label` and `text`. No messages were missing, and **403 messages were duplicates**. After cleaning, spam was **653 of 5,169 messages (12.63%)**, so the data is imbalanced.

| Label | Messages | Share |
|---|---:|---:|
| Ham | 4,516 | 87.37% |
| Spam | 653 | 12.63% |

### Task 2: Clean and split

I removed the 403 duplicates (5,572 → **5,169** rows) and saved the clean file. Then I split it with `test_size=0.2`, `random_state=7`, and `stratify` on the label.

| Set | Total | Ham | Spam | Spam share* |
|---|---:|---:|---:|---:|
| Training | 4,135 | 3,613 | 522 | 12.62% |
| Testing | 1,034 | 903 | 131 | 12.67% |

\*Calculated from the printed counts.

The spam shares are almost the same because `stratify` keeps the class proportions equal in both sets. Without it, a random split could put too little spam in the test set.

### Task 3: Five pipelines

I trained five pipelines on the same split and printed a classification report for each: (1) Count + Naive Bayes, (2) TF-IDF + Naive Bayes, (3) TF-IDF + Logistic Regression, (4) TF-IDF + Balanced Logistic Regression, and (5) TF-IDF with stop words + Balanced Logistic Regression. All five trained successfully, and the reports are in `output.txt`.

### Task 4: Comparison table

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| 1. Count + NB | 0.98 | 0.97 | **0.89** | **0.93** |
| 2. TF-IDF + NB | 0.95 | **1.00** | 0.61 | 0.76 |
| 3. TF-IDF + LR | 0.96 | 0.98 | 0.69 | 0.81 |
| 4. Balanced LR | 0.97 | 0.88 | 0.88 | 0.88 |
| 5. Balanced LR + Stop Words | 0.98 | 0.93 | 0.88 | 0.91 |

**Best spam recall:** Model 1 (Count + NB) with 0.89. Models 4 and 5 are very close at 0.88.

**Counts or TF-IDF with Naive Bayes?** Counts worked much better on this split. Spam recall was 0.89 with counts and 0.61 with TF-IDF. TF-IDF had perfect precision (1.00), but it missed many spam messages.

### Task 5: Confusion matrices

Rows are actual labels and columns are predicted labels, in the order ham, spam.

| | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| **Model 3** (TF-IDF + LR) | 901 | 2 | 40 | 91 |
| **Model 4** (Balanced LR) | 887 | 16 | 16 | 115 |

Model 3 caught 91 of 131 spam messages. Model 4 caught 115 of 131.

### Task 6: Metrics by hand (Model 4)

Using TP = 115, FP = 16, FN = 16, TN = 887:

| Metric | Calculation | Result |
|---|---|---:|
| Precision | 115 / (115 + 16) = 115 / 131 | **0.8779** |
| Recall | 115 / (115 + 16) = 115 / 131 | **0.8779** |
| F1 | 2 × (0.8779 × 0.8779) / (0.8779 + 0.8779) | **0.8779** |
| Accuracy | (887 + 115) / 1,034 | **0.9691** |

These match the classification report (0.88, 0.88, 0.88, and 0.97). Precision and recall are equal because FP and FN are both 16.

### Task 7: Class imbalance (Model 3 vs Model 4)

| | Model 3 | Model 4 | Change |
|---|---:|---:|---:|
| Spam caught (TP) | 91 | 115 | **+24** |
| Spam missed (FN) | 40 | 16 | −24 |
| False alarms (FP) | 2 | 16 | **+14** |

`class_weight="balanced"` caught **24 more spam messages** but caused **14 extra false alarms**. This is the trade-off: higher recall, lower precision.

### Task 8: What the model learned (Model 4)

| Strongest spam words | Weight | Strongest ham words | Weight |
|---|---:|---|---:|
| call | 5.33 | me | −3.13 |
| txt | 4.66 | my | −2.73 |
| text | 3.97 | it | −1.94 |
| free | 3.68 | ok | −1.85 |
| stop | 3.55 | that | −1.80 |
| mobile | 3.45 | lt | −1.80 |
| www | 3.34 | gt | −1.78 |
| uk | 3.34 | come | −1.65 |
| to | 3.02 | how | −1.63 |
| 150p | 3.01 | am | −1.57 |

Most words make sense. Spam words are about calls, texts, offers, links, and prices (`150p`). Ham words are everyday personal talk (`me`, `my`, `ok`, `come`). Two things are surprising. First, `to` is a strong spam word, which is odd for such a common word. Second, `lt` and `gt` are leftovers of the web codes `&lt;` and `&gt;` in the messages, so they are data artifacts and not real words.

### Task 9: Error analysis (Model 4)

**Missed spam (examples):** "Not heard from U4 a while. Call me now…", "Did you hear about the new Divorce Barbie?…", "Hi its LUCY Hubby at meetins all day Fri…", "Latest News! Police station toilet stolen…", "Babe: U want me dont u baby!…"

**Pattern:** These spam messages sound like normal chat, jokes, or personal texts. They have few promotional words and often use ham-like words such as `me` and `u`, so the model was fooled.

**False alarms (examples):** "Please protect yourself from e-threats…", "You call him now ok i said call him", "Sorry i missed your call. Can you please call b…", "I'm at home. Please call", "Can… I'm free…"

**Pattern:** Four of the five contain `call` or `free`, which are strong spam words in the model. A normal message can be flagged just because it uses these words.

*Note:* The output cuts the long messages short, so I could only see the beginning of some.

### Task 10: New messages (Model 4)

| Message | Actual | Predicted | Spam probability |
|---|---|---|---:|
| Congratulations! You won a free iPhone. Call now! | Spam | Spam | 0.9139 |
| Hey, are you coming to class today? | Ham | Ham | 0.1122 |
| URGENT! Claim your prize by clicking this link. | Spam | Spam | 0.9564 |
| Hi friend, I will meet you tomorrow. | Ham | Ham | 0.0933 |
| Free entry in our weekly competition. Reply now! | Spam | Spam | 0.8600 |

All five predictions were correct, and none was close to 0.5, so none was uncertain. The least certain was the last spam message (0.86). However, these messages are very typical (`free`, `claim`, `prize`, `call`), so this was an easy test. It does not show how the model handles tricky spam like the missed examples in Task 9.

### Final choice: a phone spam filter

I would choose **Model 1, CountVectorizer + Naive Bayes**. On this split it had the highest spam F1 (0.93) and the best spam recall (0.89), and its spam precision was high (0.97), so it should cause few false alarms. Balanced Logistic Regression (Model 4) caught more spam than ordinary Logistic Regression (115 vs 91), but it gave 16 false alarms and did not beat Model 1. Model 5 (stop words) was a close second with F1 0.91.

For a phone, I think a **false alarm is the worse mistake**. A missed spam message is annoying, and the user can usually ignore it. But a false alarm can hide an important real message, such as a code, a bill, or a message from family. The risk is smaller if flagged messages go to a spam folder instead of being deleted. One limit is that these results come from one split and one old dataset, so they may differ on modern messages.