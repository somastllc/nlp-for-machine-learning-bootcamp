## Part A – Research

### 1. Supervised Text Classification and Problem Types

**Supervised text classification** means training a machine learning model on examples that already have known labels so it can assign categories to new, unlabeled text. During training, the model learns which words or patterns tend to go with each label, then applies those learned patterns to unseen messages or documents (Jurafsky & Martin, 2024; Aggarwal & Zhai, 2012).

Three common setups are:

* **Binary classification:** Each text gets one label out of **two** mutually exclusive classes.
  * *Example:* Marking an incoming SMS message as **`spam`** or **`ham`** (normal message).
* **Multiclass classification:** Each text gets **one** label out of **three or more** mutually exclusive classes.
  * *Example:* Sorting incoming customer support emails into **`billing`**, **`technical_issue`**, **`returns`**, or **`general_inquiry`**.
* **Multilabel classification:** Each text can have **zero, one, or multiple** labels at the same time because the categories are not mutually exclusive.
  * *Example:* Tagging a health or science article with **`nutrition`**, **`mental_health`**, and **`public_policy`** simultaneously.

---

### 2. Train/Test Split, Stratification, Duplicates, and Test-Set Discipline

A **train/test split** separates a dataset into a training set (to fit the vectorizer and classifier) and a held-out test set (used only at the end to check how well the model works on new examples). **Stratification** keeps the class ratios close to the same across both splits—for instance, if about 14.7% of your messages are `spam`, a stratified split keeps roughly that same `spam` percentage in both the training and test sets instead of letting random chance skew one split (Géron, 2022).

**Why remove duplicates before splitting:** If exact duplicate messages are in the dataset and you split first, identical messages can show up in both training and test sets. That inflates test scores because the model is tested on wording it has already seen during training.

**Why the test set must never influence model choices:** If you change vectorizers, hyperparameters, stopwords, or thresholds after looking at test results, your choices start fitting to that particular test set. The test set is no longer an honest check of real-world generalization; tuning and model comparisons belong on training/validation data, saving the test set for final evaluation (Hastie et al., 2009).

---

### 3. Multinomial Naive Bayes for Text

**Multinomial Naive Bayes** uses Bayes' theorem to estimate the probability of each class given a document's word counts or token features, predicting whichever class gets the highest posterior score (Manning et al., 2008).

The **"naive" assumption** is **conditional independence of features given the class**: it treats each word/feature in a message as occurring independently of the other words once you know the class (`spam` or `ham`). In real messages, words like `"free"` and `"prize"` or `"call"` and `"now"` obviously co-occur rather than appearing independently.

Even with that oversimplification, Naive Bayes works well on text because:
1. Classification only needs the right **order** between class scores to pick the top class, not exact calibrated probabilities.
2. High-dimensional word spaces have too many combinations to estimate full joint distributions reliably from limited data, whereas simple per-word likelihoods are fast, stable, and effective (Jurafsky & Martin, 2024).

---

### 4. Logistic Regression for Text

For text classification, **Logistic Regression** is a linear model that takes a weighted sum of a document's features (such as TF-IDF values) plus an intercept, then passes that sum through the sigmoid function to produce a probability between `0` and `1` (Jurafsky & Martin, 2024).

Each feature has a learned **weight (coefficient)**:
* A **positive weight** pushes the prediction toward the positive class (`spam`).
* A **negative weight** pushes the prediction toward the negative class (`ham`).
* A weight close to **`0`** has very little impact.

Sorting the model's feature weights lets you inspect what it learned: the largest positive weights show which words push messages toward `spam`, and the most negative weights show which words push messages toward `ham`—helping you spot genuine patterns alongside quirks in the data.

---

### 5. Confusion Matrix Metrics and Why Accuracy Can Mislead

In a binary confusion matrix (with `spam` as the positive class and `ham` as the negative class):
* **TP (True Positive):** Actual `spam` predicted as `spam`.
* **FP (False Positive):** Actual `ham` predicted as `spam` (false alarm).
* **FN (False Negative):** Actual `spam` predicted as `ham` (missed spam).
* **TN (True Negative):** Actual `ham` predicted as `ham`.

The formulas are:

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$

$$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

$$\text{F1-Score} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}$$

$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

**Why accuracy can mislead on imbalanced data:** When normal `ham` messages make up most of the dataset (around 85% here), a model that predicts `"ham"` on every message still achieves **~85.9% accuracy** while missing **100% of spam** ($\text{Recall} = 0$). High accuracy can hide a model that completely fails on the minority class.

---

### 6. Handling Class Imbalance and Their Trade-Offs

When one class is much smaller than the other, models can default too often to the majority class. Common ways to handle this include:

* **Class weights (`class_weight="balanced"`):** Gives higher loss penalties to mistakes on the rarer class during training.
  * *Trade-off:* Raises **recall** on the minority class (fewer missed spam messages), but can create more **false positives** (`ham` flagged as `spam`), lowering precision.
* **Resampling (oversampling minority or undersampling majority):** Duplicates/synthesizes minority samples or removes majority samples.
  * *Trade-off:* Oversampling increases training cost and can overfit repeated examples; undersampling discards data and can lose helpful majority-class examples.
* **Changing the decision threshold:** Lowers or raises the probability cutoff required to predict `spam` (instead of a fixed `0.5` threshold).
  * *Trade-off:* Lets you trade precision for recall without retraining, though picking the threshold on test data would leak evaluation information.

---

### 7. Case Study: SMS Spam Detection with Classical Models and TF-IDF

* **Study:** Comparative research on SMS spam classification using classical machine learning models and TF-IDF text representations on SMS spam corpora (e.g., *Short Message Spam Classification using Decision Tree, Naive Bayes, and Logistic Regression*, 2026 / SMS Spam Collection studies).
* **Data:** Short SMS text messages labeled as `ham` or `spam`, with `ham` forming the majority class and `spam` forming a smaller share.
* **Features:** Cleaned text converted into numerical vectors using **TF-IDF** (and compared against count/bag-of-words features).
* **Models Compared:** Classifiers such as **Naive Bayes**, **Logistic Regression**, and **Decision Trees**, compared on accuracy, precision, recall, and F1-score.
* **Results:** Classical linear and probabilistic models on TF-IDF features train quickly and reach strong overall accuracy on SMS spam tasks, though catching minority `spam` messages reliably depends on balancing class weights or thresholds and evaluating `spam` precision/recall rather than accuracy alone. Bag-of-words and TF-IDF representations also depend on token statistics rather than deeper semantic context.

---

### References

* Aggarwal, C. C., & Zhai, C. (2012). *A Survey of Text Mining Algorithms*. In C. C. Aggarwal & C. Zhai (Eds.), *Mining Text Data* (pp. 163–222). Springer.
* Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media.
* Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
* Jurafsky, D., & Martin, J. H. (2024). *Speech and Language Processing* (3rd ed. draft). Stanford University.
* Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.

---

## Part B – Practical Report

### Task 4: Model Comparison Table (`test_size=0.2`, `random_state=7`, `stratify=y`)

| # | Model Pipeline | Accuracy | Spam Precision | Spam Recall | Spam F1 |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | `CountVectorizer` + `MultinomialNB` | `0.9859` | `1.0000` | `0.9000` | `0.9474` |
| 2 | `TfidfVectorizer` + `MultinomialNB` | `0.8592` | `0.0000` | `0.0000` | `0.0000` |
| 3 | `TfidfVectorizer` + `LogisticRegression(max_iter=1000)` | `0.8592` | `0.0000` | `0.0000` | `0.0000` |
| 4 | `TfidfVectorizer` + `LogisticRegression(max_iter=1000, class_weight="balanced")` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| 5 | `TfidfVectorizer(stop_words="english")` + `LogisticRegression(max_iter=1000, class_weight="balanced")` | `0.9859` | `0.9091` | `1.0000` | `0.9524` |

### Task 6: Hand Calculation for Model 4

From Model 4's confusion matrix on the 71 test messages (`TP = 10`, `FP = 0`, `FN = 0`, `TN = 61`):

* $\text{Precision}_{\text{spam}} = \frac{10}{10 + 0} = \frac{10}{10} = \mathbf{1.0000}$
* $\text{Recall}_{\text{spam}} = \frac{10}{10 + 0} = \frac{10}{10} = \mathbf{1.0000}$
* $\text{F1}_{\text{spam}} = \frac{2 \times 1.0000 \times 1.0000}{1.0000 + 1.0000} = \mathbf{1.0000}$

These match the `spam` row (`precision = 1.0000`, `recall = 1.0000`, `f1-score = 1.0000`) in Model 4's classification report.

### Short Answers to Tasks 1–10

* **Task 1 (Explore):** The raw dataset has **361** rows with columns `Class` and `Message`, **0** missing text values, **7** duplicate `Message` rows, and label counts of **308** `ham` and **53** `spam`. Before deduplication, `spam` makes up **14.68%** of the 361 rows (and **14.69%**, or 52 out of 354, after cleaning).
* **Task 2 (Clean and split):** After dropping missing text, normalizing labels/HTML entities/whitespace, and removing duplicates, **354** unique rows (`302` `ham`, `52` `spam`) are saved to `dataset/clean_sms_spam_practice.csv`. Splitting with `test_size=0.2` and `random_state=7` gives **283** training messages (**14.84%** `spam`) and **71** test messages (**14.08%** `spam`), which stay close because `stratify` preserves the class ratio across both sets.
* **Task 3 (Five pipelines):** All five pipelines are fit on the 283 training messages and evaluated on the 71 test messages. On this split, unadjusted `TfidfVectorizer` + `MultinomialNB` (Model 2) and unadjusted `TfidfVectorizer` + `LogisticRegression` (Model 3) predict `ham` for all 71 test messages, whereas `CountVectorizer` + `MultinomialNB` (Model 1) and the `class_weight="balanced"` Logistic Regression models (Models 4 and 5) catch spam strongly.
* **Task 4 (Comparison table):** Models 4 and 5 tie for the highest spam recall at **`1.0000`** (catching all 10 test spam messages), with Model 4 reaching `1.0000` across all metrics on this 71-message test set. Between the two Naive Bayes models on this split, raw counts (`CountVectorizer` + `MultinomialNB`, spam F1 `0.9474`) worked much better than `TfidfVectorizer` + `MultinomialNB` (spam F1 `0.0000`).
* **Task 5 (Confusion matrices):** Model 3 has `TP = 0`, `FP = 0`, `FN = 10`, and `TN = 61` (it misses all 10 spam messages). Model 4 has `TP = 10`, `FP = 0`, `FN = 0`, and `TN = 61` (getting all 10 spam and all 61 ham messages right on this test split).
* **Task 6 (Metrics by hand):** Using `TP = 10`, `FP = 0`, and `FN = 0` from Model 4 gives `10 / (10 + 0) = 1.0000` for precision, `10 / (10 + 0) = 1.0000` for recall, and `1.0000` for F1. That matches Model 4's classification report exactly.
* **Task 7 (Class imbalance):** Moving from Model 3 (`TP = 0`, `FP = 0`) to Model 4 (`TP = 10`, `FP = 0`) catches **`10` more spam messages** and causes **`0` extra false alarms** on this test split. Because this dataset has only 354 messages total (and 10 test spam messages), `class_weight="balanced"` overcomes the majority-class bias without hurting precision on the test set.
* **Task 8 (What the model learned):** Model 4's top positive weights include spam-related terms like `free`, `mobile`, `txt`, `ur`, `prize`, `claim`, and `call`, alongside `to` and `from`, while negative weights include everyday conversational words like `me`, `my`, `can`, `when`, `how`, `ok`, and `just`. Having `to` at the top (`+2.0858`) is a bit surprising, likely because promotional texts frequently use phrases like `"reply to"` or `"call to"` in this small sample.
* **Task 9 (Error analysis):** Model 4 had **`0` missed spam** messages and **`0` false alarms** on this test split, so there are no test-set mistakes to print. In general on small splits, missed spam usually happens when a spam text uses casual wording without typical promo terms, while false alarms happen when a normal message mentions words like `"free"` or `"call"`.
* **Task 10 (New messages):** Model 4 predicts `spam` for the first two spammy messages (`p(spam) = 0.8250` and `0.7770`), `ham` for the two normal messages (`0.2626` and `0.2343`), and `spam` (`p(spam) = 0.6227`) for `"I won a free ticket from the student club raffle today!"`. That fifth message is a borderline case (a friendly raffle message that uses `"won"` and `"free"`), showing why `p(spam)` is moderately high (`0.6227`) even though it is meant as a normal message.

### Recommended Model for a Phone's Spam Filter

For a phone's spam filter, I would pick a balanced **TF-IDF + Logistic Regression** classifier (like Model 4, with careful threshold/validation tuning on a larger dataset)—backed by my test results where Model 4 achieved `1.0000` accuracy, `1.0000` spam precision, and `1.0000` spam recall (`TP = 10`, `FP = 0`, `FN = 0`), compared to Model 3 missing all 10 spam messages (`FN = 10`). On a real phone, **false alarms (`FP`)** are particularly costly because hiding a legitimate personal or important message in spam can make you miss something urgent, while **missed spam (`FN`)** lets unwanted texts reach your inbox; therefore, a filter should aim for high spam recall without letting false alarms pile up on normal messages.