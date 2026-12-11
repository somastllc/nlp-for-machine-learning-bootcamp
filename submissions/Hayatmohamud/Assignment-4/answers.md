# Assignment 4 – Classical Classification

---

## Part A – Research

### 1. Supervised Text Classification and Label Structures

**Supervised text classification** is the task of assigning predefined category labels to natural language documents (such as SMS messages, emails, reviews, or news articles) using a model trained on labeled examples. During training, the algorithm learns mapping rules or probability distributions from numerical text representations (such as bag-of-words counts or TF-IDF weights) to target labels, and then predicts labels on unseen documents.

| Classification Type | Label Structure | Real-Life Example |
| :--- | :--- | :--- |
| **Binary** | Each document belongs to **one of two mutually exclusive classes** (typically positive vs. negative or present vs. absent). | **SMS spam filtering:** Classifying an incoming text message as either `spam` (unsolicited/fraudulent) or `ham` (legitimate message). |
| **Multiclass** | Each document belongs to **exactly one class out of three or more mutually exclusive categories** ($K \ge 3$). | **Customer support ticket routing:** Routing an incoming support message to one distinct department—`Billing`, `Technical Support`, `Shipping`, or `Account Security`. |
| **Multilabel** | Each document can simultaneously be assigned **zero, one, or multiple non-exclusive labels** from a set of categories. | **Academic paper or article tagging:** Tagging a research abstract with `Machine Learning`, `Natural Language Processing`, and `Climate Hazard` at the same time. |

---

### 3. Train/Test Split, Stratification, Leakage, and Deduplication

#### Train/Test Split and Stratification
A **train/test split** divides a labeled dataset into a **training set** (used to fit model parameters) and a **held-out test set** (reserved strictly to estimate generalization performance on unseen data). **Stratified splitting** preserves the class proportion of each label across both subsets. For example, if a dataset contains ~13.4% spam and ~86.6% ham, a stratified `80/20` split ensures both the training set and the test set maintain roughly 13.4% spam rather than drifting by chance in a finite sample.

#### Why Remove Duplicates Before Splitting
If duplicate or identical messages exist across the dataset before splitting, the same text can appear in **both** the training set and the test set. That causes **data leakage** and artificially inflates test metrics: the model appears accurate simply because it memorized an exact training example rather than generalizing to new wording. Removing duplicates prior to splitting also prevents over-weighting repeated boilerplate messages during training.

#### Why the Test Set Must Never Influence Model Choices
The test set simulates future, unseen production data. If you inspect test errors, tune hyperparameters, choose feature sets, or pick the winning model based on test-set performance, you indirectly fit your modeling decisions to that specific test sample. Its evaluation metric becomes optimistically biased and no longer reflects real-world generalization. Model selection and hyperparameter tuning should rely on cross-validation or a separate validation split, saving the test set strictly for final reporting.

---

### 4. Multinomial Naive Bayes for Text Classification

**Multinomial Naive Bayes (MNB)** is a generative probabilistic classifier designed for discrete count or frequency-like features (such as token counts in a document). Given a document represented by feature vector $\mathbf{x} = (x_1, x_2, \dots, x_V)$ over vocabulary size $V$, MNB estimates the posterior probability of each class $c$ using Bayes' theorem:

$$P(c \mid \mathbf{x}) \propto P(c) \prod_{i=1}^{V} P(w_i \mid c)^{x_i}$$

where $P(c)$ is the prior probability of class $c$, $P(w_i \mid c)$ is the conditional probability of token $w_i$ occurring given class $c$ (typically estimated with Laplace/additive smoothing $\alpha > 0$ so unseen words do not zero out the product), and $x_i$ is the count or weight of term $w_i$ in the message. The classifier selects the class with the highest posterior probability (equivalently, the largest log-posterior score).

#### The "Naive" Assumption and Why It Works for Text
The **naive conditional independence assumption** states that given the class label $c$, the occurrence of each word/feature in a document is independent of all other words in that document. In natural language, words are clearly not independent—phrases, grammar, and co-occurrence patterns matter.

Even so, MNB performs remarkably well on text classification for several reasons:
1. **Decision boundary vs. calibrated probabilities:** Classification only requires ranking classes accurately; even when probability estimates are skewed by feature correlation, the highest-scoring class often remains right.
2. **High dimensionality and sparsity:** Text vocabularies contain thousands of features, and most words appear rarely. Estimating full joint distributions over thousands of dimensions is data-hungry and noisy, whereas per-word conditional probabilities are fast to estimate reliably.
3. **Strong lexical signals:** In tasks like spam detection, individual tokens (`free`, `claim`, `prize`, `urgent`, verification codes) carry strong independent discriminative signal even on short messages.

---

### 5. Logistic Regression for Text Classification

**Logistic Regression** is a discriminative linear classifier that models the conditional probability of a positive class directly from a feature vector $\mathbf{x}$:

$$P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}$$

where $\mathbf{w}$ is the learned weight vector, $b$ is the bias (intercept) term, and $\sigma(\cdot)$ is the logistic sigmoid function mapping real scores to $(0, 1)$. During training, the model minimizes regularized log-loss (cross-entropy), typically with $L_2$ (Ridge) regularization controlled by inverse regularization strength $C$. At prediction time, a message is assigned to class `1` if $P(y = 1 \mid \mathbf{x}) \ge \tau$ (default threshold $\tau = 0.5$).

#### Meaning of Feature Weights and Model Inspection
Each weight $w_j$ measures how strongly feature $x_j$ shifts the **log-odds** of the positive class (`spam`), holding other features fixed:
* **Positive weights ($w_j > 0$):** Push the log-odds and predicted probability toward the positive class (`spam`).
* **Negative weights ($w_j < 0$):** Push the log-odds and predicted probability toward the negative class (`ham`).
* **Near-zero weights ($w_j \approx 0$):** Have little directional effect (often due to regularization or weak class separation).

Inspecting the highest positive and negative weights lets you audit what the classifier learned—confirming whether it relies on genuine domain cues (e.g., promotional/scam terms vs. everyday conversational terms) or spurious dataset artifacts that could fail in deployment.

---

### 6. Confusion Matrix and Evaluation Metrics on Imbalanced Data

For binary classification with positive class `1` (e.g., spam) and negative class `0` (e.g., ham):
* **True Positive (TP):** Actual positive (`1`) predicted as positive (`1`).
* **False Positive (FP):** Actual negative (`0`) predicted as positive (`1`) — a false alarm.
* **False Negative (FN):** Actual positive (`1`) predicted as negative (`0`) — a missed positive.
* **True Negative (TN):** Actual negative (`0`) predicted as negative (`0`).

| Metric | Formula | What It Measures |
| :--- | :--- | :--- |
| **Precision** | $\frac{\text{TP}}{\text{TP} + \text{FP}}$ | Of all items predicted positive, what fraction are truly positive? |
| **Recall** (Sensitivity) | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ | Of all actual positive items, what fraction did the model catch? |
| **F1-Score** | $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\text{TP}}{2\text{TP} + \text{FP} + \text{FN}}$ | Harmonic mean of precision and recall, balancing false alarms and misses. |
| **Accuracy** | $\frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$ | Overall fraction of all predictions that are correct. |

#### Why Accuracy Can Be Misleading Under Class Imbalance
When one class dominates (for instance, ~86.6% ham vs. ~13.4% spam), a trivial baseline that predicts `ham` for **every** message achieves **~86.6% accuracy** while catching **0% of spam** ($\text{Recall} = 0$). Because accuracy weights every example equally, high performance on the majority class masks poor detection of the minority class—the exact class we care most about catching.

---

### 7. Methods for Handling Class Imbalance and Their Trade-Offs

| Method | How It Works | Key Trade-Off |
| :--- | :--- | :--- |
| **Class Weights** (`class_weight="balanced"`) | Penalizes misclassifying minority-class examples more heavily in the training loss (inversely proportional to class frequencies). | Boosts minority-class recall and decision boundary sensitivity, but typically **increases false positives** on the majority class and can slightly lower precision or overall accuracy. |
| **Resampling** (Oversampling / Undersampling / SMOTE) | Alters training-set class balance by duplicating/synthesizing minority samples or dropping majority samples. | Oversampling risks **overfitting** repeated examples and slows training; undersampling **discards potentially informative majority data**, risking lost context or distorted class priors. |
| **Decision Threshold Tuning** (e.g., adjusting $\tau \neq 0.5$) | Keeps the trained probabilities fixed and changes the probability cutoff required to predict the positive class. | Lowering the threshold catches more positives (higher recall) at the cost of **more false alarms** (lower precision); raising it reduces false alarms while **missing more positives**—without needing retraining. |

---

### 8. Research Case Study: SMS Spam Filtering with Classical Machine Learning

A foundational benchmark in this domain is the **SMS Spam Collection** compiled by Tiago A. Almeida, José María G. Hidalgo, and Akebo Yamakami (2011), comprising **5,574 real English SMS messages** labeled as **4,827 ham (86.59%)** and **747 spam (13.41%)**, assembled from sources such as the Grumbletext mobile spam corpus, the NUS SMS Corpus, and Caroline Tag's PhD thesis corpus.

* **Data & Preprocessing:** Short mobile text messages containing informal abbreviations, URLs, phone numbers, and pronounced class imbalance (~6.5:1 ham-to-spam ratio). Standard preprocessing pipelines normalize case, tokenize text, filter noise/stopwords where appropriate, and deduplicate overlapping sources.
* **Features:** Sparse lexical representations such as **Bag-of-Words (term counts)** and **TF-IDF (term frequency–inverse document frequency)** weighted n-grams, capturing high-signal promotional/scam terms alongside message length and token patterns.
* **Models Compared:** Classical classifiers commonly benchmarked on this corpus include **Multinomial Naive Bayes**, **Logistic Regression**, **Support Vector Machines (SVM)**, and **Random Forest / ensemble models**, evaluated with precision, recall, F1-score, and confusion matrices rather than raw accuracy alone.
* **Results & Takeaway:** Studies on SMS spam consistently show that sparse linear and probabilistic models (such as Multinomial Naive Bayes and Logistic Regression/linear SVMs on TF-IDF features) achieve high overall performance quickly on short messages. However, because spam is the minority class, precision, recall, and F1 on the `spam` class reveal critical operational differences—such as whether a model aggressively catches scam texts (high recall) or protects legitimate messages from being falsely flagged (high precision).

### References
* Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11)*, 259–262.
* Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (3rd ed. draft). Chapters on Naive Bayes and Logistic Regression text classification.
* Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
* Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

---

## Part B – Practical

### Comparison Table (Task 4)

*(Fill in the exact values printed in your `output.txt`)*

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
| :--- | :---: | :---: | :---: | :---: |
| 1. `CountVectorizer` + `MultinomialNB` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |
| 2. `TfidfVectorizer` + `MultinomialNB` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |
| 3. `TfidfVectorizer` + `LogisticRegression(max_iter=1000)` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |
| 4. `TfidfVectorizer` + `LogisticRegression(max_iter=1000, class_weight="balanced")` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |
| 5. `TfidfVectorizer(stop_words="english")` + `LogisticRegression(max_iter=1000, class_weight="balanced")` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |

### Hand Calculation for Model 4 (Task 6)

*(Replace `TP`, `FP`, `FN`, `TN` with your exact counts from `output.txt`)*

* **Confusion Matrix Counts (Model 4):** $\text{TP} = \text{[TP]}$, $\text{FP} = \text{[FP]}$, $\text{FN} = \text{[FN]}$, $\text{TN} = \text{[TN]}$
* **Precision:**
  $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{\text{[TP]}}{\text{[TP]} + \text{[FP]}} = \text{[0.XXXX]}$$
* **Recall:**
  $$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{\text{[TP]}}{\text{[TP]} + \text{[FN]}} = \text{[0.XXXX]}$$
* **F1-Score:**
  $$\text{F1} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \times \text{[0.XXXX]} \times \text{[0.XXXX]}}{\text{[0.XXXX]} + \text{[0.XXXX]}} = \text{[0.XXXX]}$$

These hand-calculated values match the `spam` row of Model 4's `classification_report` in `output.txt`.

---

### Practical Questions (Tasks 1–10)

1. **Explore (Task 1):** The raw dataset contains `[N]` total rows, `[M]` missing/empty text rows, and `[D]` duplicate text messages. Across the dataset, there are `[H]` ham messages and `[S]` spam messages, meaning spam makes up `[XX.XX]%` of all messages.
2. **Clean and Split (Task 3):** After removing missing and duplicate messages, `[N_clean]` unique messages remain and are saved to `dataset/clean_sms_spam_practice.csv`. Splitting with `test_size=0.2`, `random_state=7`, and `stratify=y` produces `[N_train]` training messages (`[XX.XX]%` spam) and `[N_test]` test messages (`[XX.XX]%` spam); the spam shares match closely because `stratify=y` enforces identical class proportions across both subsets.
3. **Five Pipelines (Task 4):** All five pipelines were trained on the exact same `random_state=7` training split and evaluated on the held-out test set. Comparing their classification reports shows how representation (`CountVectorizer` vs. `TfidfVectorizer`), classifier family (`MultinomialNB` vs. `LogisticRegression`), class weighting, and stopword removal shift precision and recall on the minority `spam` class.
4. **Comparison Table (Task 5):** Model `[X]` achieved the highest spam recall (`[0.XXXX]`). Comparing the two Naive Bayes models on this split, `[CountVectorizer / TfidfVectorizer]` performed better with `MultinomialNB` because `[explain using your exact F1/recall values from output.txt]`.
5. **Confusion Matrices (Task 6):** For Model 3 (unweighted Logistic Regression), the confusion matrix yields $\text{TP} = \text{[TP3]}$, $\text{FP} = \text{[FP3]}$, $\text{FN} = \text{[FN3]}$, and $\text{TN} = \text{[TN3]}$. For Model 4 (`class_weight="balanced"`), the confusion matrix yields $\text{TP} = \text{[TP4]}$, $\text{FP} = \text{[FP4]}$, $\text{FN} = \text{[FN4]}$, and $\text{TN} = \text{[TN4]}$.
6. **Metrics by Hand (Task 7):** Using Model 4's confusion matrix counts, computing $\frac{\text{TP}}{\text{TP}+\text{FP}}$, $\frac{\text{TP}}{\text{TP}+\text{FN}}$, and their harmonic mean yields Precision = `[0.XXXX]`, Recall = `[0.XXXX]`, and F1 = `[0.XXXX]`. These numbers match scikit-learn's `classification_report` output to four decimal places.
7. **Class Imbalance (Task 8):** Adding `class_weight="balanced"` in Model 4 caught `[TP4 - TP3]` more spam messages than Model 3 (`[TP3]` $\rightarrow$ `[TP4]`). In exchange for catching those additional spam texts, Model 4 produced `[FP4 - FP3]` extra false alarms (`[FP3]` $\rightarrow$ `[FP4]`).
8. **What the Model Learned (Task 9):** The top 10 positive weights in Model 4 are `[list top positive tokens]` (strongly associated with spam calls-to-action, prizes, and contact numbers), while the top 10 negative weights are `[list top negative tokens]` (everyday conversational pronouns and words). Most weights align with intuition, though `[mention any specific token/number]` is notable because `[explain why it stood out]`.
9. **Error Analysis (Task 10):** Among the 5 missed spam messages in Model 4, a common pattern is `[e.g., short conversational phrasing or uncommon wording without standard promotional keywords]`. Among the 5 false alarms, a common pattern is `[e.g., legitimate messages containing numbers, urgent wording, or uppercase abbreviations that resemble promotional texts]`.
10. **New Messages (Task 11):** Model 4 classified `[X/5]` of the new custom messages as expected, outputting `P(spam)` values of `[list probabilities]`. `[Note whether any message was misclassified or had an uncertain probability near 0.50, such as the ham message containing the word "free"]`.

---

### Phone Spam Filter Recommendation

For a personal phone's SMS spam filter, I would choose **Model 4 (`TfidfVectorizer` + `LogisticRegression(max_iter=1000, class_weight="balanced")`)** [or **Model 3**, depending on your exact `output.txt` trade-off] because it achieves strong spam recall (`[0.XXXX]`) and competitive spam F1 (`[0.XXXX]`), catching `[TP4]` out of `[TP4 + FN4]` test spam messages while keeping false alarms low at `[FP4]` out of `[FP4 + TN4]` legitimate texts. On a personal phone, a **false alarm (false positive)** is generally worse than a missed spam message if legitimate texts are silently blocked, because missing a time-sensitive bank verification code, delivery alert, or message from family carries immediate real-world consequences, whereas an occasional spam text in the inbox is merely an annoyance. Routing Model 4's flagged messages into a separate "Junk/Spam" folder rather than deleting them outright captures the high recall of balanced class weighting while letting users recover any rare false alarms.