# Assignment 4 — Classical Classification

## Part A — Research

### 1. Supervised text classification: binary, multiclass and multilabel

**Supervised text classification** is a machine-learning task in which a model learns a relationship between examples of text and labels supplied by humans or another trusted labeling process. After training, the model assigns labels to previously unseen texts. A typical system turns text into numerical features and then estimates which label best matches the evidence in those features [1, 2].

| Type | What the model predicts | Real-life example |
|---|---|---|
| **Binary** | One of two mutually exclusive classes | A bank checks whether a customer-support message is **fraud-related** or **not fraud-related**. |
| **Multiclass** | Exactly one class from three or more choices | A news service assigns each article to **business**, **sports**, **technology**, or **health**. |
| **Multilabel** | Any combination of labels; more than one may apply | A customer complaint may be tagged **refund**, **late delivery**, and **damaged item** simultaneously. |

The difference matters during evaluation. For example, a multilabel classifier needs to assess whether each label was correctly assigned, rather than assuming every document has just one correct category. **Spam versus ham** is an example of binary classification.

### 2. Train/test splitting, stratification, duplicates and honest evaluation

A **training set** provides examples from which the model learns; a **test set** is held aside to estimate how well the trained model generalizes. **Stratification** preserves approximately the same proportions of each label in both groups. This is particularly important for spam detection because legitimate messages substantially outnumber spam messages in many SMS datasets [2, 3].

Duplicates should be removed **before** splitting: otherwise the same SMS might appear in training and testing, allowing the classifier to recognize an already-seen message rather than generalize to an unfamiliar one. Exact duplicates are an initial concern; near-duplicates can also matter in spam campaigns. The test set must not be used to choose features, tune hyperparameters, select a decision threshold, or decide which model to deploy: those decisions require a separate validation procedure or cross-validation performed only on training data. Fitting TF-IDF on training and test messages together is another form of **data leakage** [3, 4].

### 3. How Multinomial Naive Bayes classifies text

**Multinomial Naive Bayes (MNB)** is a probabilistic classifier commonly used with nonnegative word-count features. It estimates how likely words are within each class and combines that evidence with the prior frequency of the classes. For a class \(c\) and word features \(x_i\), its decision score is based on a class prior plus contributions from each word's conditional probability: \(\log P(c)+\sum_i x_i\log P(w_i\mid c)\). Smoothing avoids assigning a probability of zero to a word simply because it was not observed in a class's training samples [1, 5].

The **“naive” assumption** is that word features are conditionally independent given the class, even though words in natural language often occur in related phrases. The assumption is not fully realistic, but the method is fast, handles large sparse vocabularies, and can still produce useful classification decisions without accurately modeling every linguistic dependency. MNB is designed for counts, although scikit-learn notes that fractional TF-IDF features can also work in practice [5, 6].

### 4. How Logistic Regression classifies text and interprets weights

**Logistic Regression** is a linear discriminative classifier. It combines feature values (such as TF-IDF scores) using learned coefficients and an intercept, then passes the result through the logistic or sigmoid function to estimate the probability of the positive class: \(P(y=1\mid x)=1/(1+e^{-(b+\sum_i w_i x_i)})\) [2, 7]. A threshold—often 0.5 by default—converts this score into a class prediction.

For a binary classifier in which **spam is the positive class**, a large positive coefficient contributes evidence toward predicting spam, and a large negative coefficient contributes evidence toward ham, all else held constant. These coefficients are associations learned from this dataset, not proof that a word causes spam. Inspecting the highest and lowest coefficients can reveal useful signals, dataset artifacts, or unexpected shortcuts the model has learned.

### 5. Accuracy, precision, recall, F1 and the confusion matrix

Taking **spam** as the positive class, a confusion matrix contains four outcomes:

| | Predicted spam | Predicted ham |
|---|---|---|
| **Actual spam** | True positive (**TP**) | False negative (**FN**) |
| **Actual ham** | False positive (**FP**) | True negative (**TN**) |

- **Precision** = TP / (TP + FP): of messages predicted as spam, the proportion that really are spam.
- **Recall** = TP / (TP + FN): of all actual spam messages, the proportion detected.
- **F1** = 2 × Precision × Recall / (Precision + Recall) = 2TP / (2TP + FP + FN): the harmonic mean balancing precision and recall.
- **Accuracy** = (TP + TN) / (TP + TN + FP + FN): the proportion of all correct predictions [8].

Accuracy can be misleading with **class imbalance**. For example, if 95% of incoming texts are ham, a classifier that always says ham achieves 95% accuracy but detects **zero spam** (recall = 0). A practical evaluation should therefore include spam precision, spam recall, spam F1 and a confusion matrix, not accuracy alone.

### 6. Handling class imbalance and its trade-offs

**Class weighting** increases the cost of misclassifying the less frequent class during model training. With `class_weight="balanced"`, scikit-learn adjusts weights using inverse class frequencies. This often improves minority-class recall but can also increase **false positives** because the model becomes more willing to predict the minority class [7].

**Resampling** changes the distribution of the training examples: oversampling repeats or creates additional minority examples, while undersampling removes some majority examples. Oversampling can encourage the model to recognize more minority cases but may increase overfitting; undersampling can lose useful ham patterns. Methods such as SMOTE generate synthetic numerical training points, but applying them to extremely sparse text vectors requires care because artificial feature combinations may not correspond to realistic sentences [9]. Resampling must be applied **only to training data**, never before the train/test split.

**Threshold adjustment** changes how high the estimated spam probability must be before an SMS is blocked. Lowering it may catch more spam but wrongly block more legitimate texts; raising it generally protects legitimate messages but lets more spam through. The appropriate threshold depends on user costs and must be selected using validation data, not the final test set [3, 8].

### 7. Case study — SMS spam filtering on a public dataset

A relevant study is **Almeida, Gómez Hidalgo, and Yamakami (2011), “Contributions to the Study of SMS Spam Filtering: New Collection and Results.”** The authors built a collection of **5,574 real SMS messages**, comprising **4,827 ham messages and 747 spam messages**, then examined duplicate messages and compared traditional spam classifiers. The evaluated methods included several forms of Naive Bayes, decision trees, k-nearest neighbors and a **linear Support Vector Machine (SVM)** [10].

The paper investigated alternative **tokenization methods** for extracting word-like features from short, informal SMS messages. In its reported comparison, the best-ranked linear SVM configuration caught **83.10% of spam**, incorrectly blocked **0.18% of ham**, and achieved **97.64% accuracy**; a boosted Naive Bayes configuration caught **84.48% of spam** but blocked **0.53% of ham**, illustrating a precision/recall-related trade-off. The study concluded that linear SVM provided a strong baseline on this dataset. [10].

These findings show the importance of measuring both successful spam detection and wrongful blocking. They also highlight the role of duplicate analysis in reliable classifier evaluation.

---

## Part B — Practical

### Task 1 — Explore the raw SMS data

The input contained **5,582 rows**, including **20 missing texts** and **430 text duplicates** before cleaning. Its raw label values were inconsistently written (`ham`, `HAM `, `Ham`, `ham.`, `Spam`, and others), so the literal `'spam'` count alone represented 13.35% of raw rows. After normalizing labels but before duplicate removal, the spam share was **13.43%** among the 5,562 rows with nonmissing text; the final cleaned spam share was **12.49%**.

### Task 2 — Clean and split

After normalizing labels, decoding HTML entities and standardizing spaces, **422 duplicate messages** were removed, leaving **5,140 unique SMS texts** (**4,498 ham** and **642 spam**). Using `test_size=0.2`, `random_state=7`, and `stratify=df["label"]`, the split produced **4,112 training messages (12.50% spam)** and **1,028 test messages (12.45% spam)**. The spam shares are close because stratification preserves class proportions during splitting.

### Task 3 — Train five pipelines

**CountVectorizer + MultinomialNB**, **TF-IDF + MultinomialNB**, **TF-IDF + LogisticRegression**, **TF-IDF + balanced LogisticRegression**, and **TF-IDF with English stopword removal + balanced LogisticRegression** were trained and evaluated. All five models used the same stratified train/test split. Their classification reports and comparison metrics are included in the results.

### Task 4 — Model comparison table

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| 1. Count + Naive Bayes | 0.985 | 0.975 | 0.906 | 0.939 |
| 2. TF-IDF + Naive Bayes | 0.956 | 1.000 | 0.648 | 0.787 |
| 3. TF-IDF + Logistic Regression | 0.965 | 0.989 | 0.727 | 0.838 |
| 4. TF-IDF + Balanced Logistic Regression | 0.981 | 0.915 | **0.930** | 0.922 |
| 5. TF-IDF + Stopwords + Balanced LR | 0.979 | 0.914 | 0.914 | 0.914 |

**Model 4 achieved the best spam recall (0.930)**, so it detected the highest proportion of actual spam in this experiment. For Naive Bayes, **raw word counts worked better than TF-IDF** on this split: Model 1 had spam F1 **0.939**, versus **0.787** for Model 2. The comparison is specific to this dataset and split.

### Task 5 — Confusion matrices for Models 3 and 4

**Model 3 — TF-IDF + Logistic Regression**

| Actual / predicted | Spam | Ham |
|---|---:|---:|
| Actual spam | TP = **93** | FN = **35** |
| Actual ham | FP = **1** | TN = **899** |

**Model 4 — TF-IDF + Balanced Logistic Regression**

| Actual / predicted | Spam | Ham |
|---|---:|---:|
| Actual spam | TP = **119** | FN = **9** |
| Actual ham | FP = **11** | TN = **889** |

Model 4 caught more spam but also incorrectly labeled more ham messages as spam. The rows represent **actual labels**; the columns represent **predicted labels**, with spam chosen as the positive class.

### Task 6 — Calculate Model 4 metrics by hand

From Model 4's confusion matrix, **TP = 119**, **FP = 11**, and **FN = 9**:

```text
Precision = TP / (TP + FP)
          = 119 / (119 + 11)
          = 119 / 130 = 0.915385

Recall    = TP / (TP + FN)
          = 119 / (119 + 9)
          = 119 / 128 = 0.929688

F1        = 2 × Precision × Recall / (Precision + Recall)
          = 2 × 119 / (2 × 119 + 11 + 9)
          = 238 / 258 = 0.922481
```

These calculations match the unrounded scikit-learn results printed by the script. The classification report displays rounded values of **precision 0.915**, **recall 0.930**, and **F1 0.922**.

### Task 7 — Class imbalance and class weights

Ordinary Logistic Regression (Model 3) caught **93 of 128** spam messages and produced **1** false alarm. The balanced version (Model 4) caught **119 of 128** spam messages but produced **11** false alarms. Therefore, class weighting caught **26 additional spam messages** at the cost of **10 additional false alarms**.

### Task 8 — What the balanced model learned

The ten largest **positive (spam-associated)** features were `call`, `txt`, `text`, `uk`, `reply`, `www`, `free`, `stop`, `150p`, and `claim`. The ten most **negative (ham-associated)** features were `me`, `my`, `ok`, `that`, `it`, `am`, `come`, `can`, `but`, and `da`. These mostly make sense because promotional SMS often request a reply, mention websites or fees, while ordinary SMS contain conversational words; `stop` is an interesting spam-associated feature because marketing messages often include opt-out instructions.

### Task 9 — Error analysis

Model 4 missed **9 spam messages** and incorrectly flagged **11 ham messages**, and the script printed the first five examples from each group. Among missed spam, several examples resemble sports updates, movie quizzes, ringtone notices, or unusually formatted/abbreviated promotional texts rather than a typical prize advertisement. Among false alarms, messages about account balance or a missed call contain words and patterns also used in legitimate promotions, so a classifier relying on word evidence can confuse them.

### Task 10 — Five new messages

| Intended category | Short description | Predicted | Estimated spam probability |
|---|---|---|---:|
| Spam | Free shopping voucher claim | spam | 0.973 |
| Spam | Urgent cash reward | spam | 0.989 |
| Ham | Homework notes request | ham | 0.063 |
| Ham | Meet after class | ham | 0.084 |
| Context-dependent | Parcel collection and address confirmation | spam | 0.713 |

The first four predictions matched their intended categories. The parcel notification could be a legitimate delivery message **or** a phishing attempt; its meaning depends on the sender and context. None of the five probabilities fell between **0.4 and 0.6**, although the parcel message’s score of **0.713** does not guarantee it is spam.

### Model choice for a phone spam filter

For a phone's default spam filter, I would choose **Model 1 (CountVectorizer + MultinomialNB)** from these five tested pipelines because it has the strongest **spam F1 (0.939)** and **accuracy (0.985)**, while retaining high **spam precision (0.975)** and **recall (0.906)**. From its precision and recall on 128 spam and 900 ham messages, it caught **116 spam messages** with **3 false alarms** (compared with Model 4's 119 spam caught and 11 false alarms). In a phone app, wrongly hiding a legitimate banking, family, medical or work message can be particularly harmful, so I would value the substantial reduction in false alarms more than catching three additional spam messages. Model 4 would be worth testing for a user who prefers maximum spam detection and can review a spam folder, but I would validate the models on a separate dataset and examine threshold calibration before real deployment.

---

## References

[1] Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. https://doi.org/10.1017/CBO9780511809071

[2] Jurafsky, D., & Martin, J. H. (2026). *Speech and Language Processing* (3rd ed., online manuscript, August 19, 2026). Stanford University. https://web.stanford.edu/~jurafsky/slp3/

[3] scikit-learn developers. *train_test_split* documentation. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html

[4] scikit-learn developers. *Common pitfalls and recommended practices: Data leakage*. https://scikit-learn.org/stable/common_pitfalls.html

[5] scikit-learn developers. *MultinomialNB* documentation. https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html

[6] Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). *Tackling the Poor Assumptions of Naive Bayes Text Classifiers*. Proceedings of ICML 2003. https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf

[7] scikit-learn developers. *LogisticRegression* documentation. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

[8] scikit-learn developers. *Metrics and scoring: Quantifying the quality of predictions*. https://scikit-learn.org/stable/modules/model_evaluation.html

[9] Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. *Journal of Artificial Intelligence Research, 16*, 321–357. https://doi.org/10.1613/jair.953

[10] Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. Proceedings of the ACM Symposium on Document Engineering (DocEng '11), 259–262. https://doi.org/10.1145/2034691.2034742
