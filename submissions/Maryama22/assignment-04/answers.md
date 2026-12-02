# Assignment 4 – Classical Classification

## Part A – Research

### 1. Supervised Text Classification
Supervised text classification is a machine learning task where a model learns to map text documents to predefined categories using labeled training data. During training, the algorithm examines examples paired with their known labels and adjusts parameters to capture statistical patterns that separate one class from another. Once trained, the classifier predicts categories for unseen text.

* **Binary Classification:** Assigns each text item to one of two mutually exclusive classes.
  * *Real-life example:* Classifying incoming SMS or email messages as **spam** or **ham** (legitimate).
* **Multiclass Classification:** Assigns each text item to exactly one category from three or more mutually exclusive options.
  * *Real-life example:* Categorizing a news article into a single topic such as **Sports**, **Politics**, **Business**, or **Science**.
* **Multilabel Classification:** Allows a text item to receive zero, one, or multiple labels at the same time because the labels are not mutually exclusive.
  * *Real-life example:* Tagging a support ticket or online course lesson with multiple applicable topics simultaneously, such as **Python**, **Data Cleaning**, and **Beginner**.

---

### 2. Train/Test Split and Stratification
A **train/test split** divides data into a training set (used to fit preprocessing transformers and model weights) and a held-out test set (used to evaluate generalization on unseen examples). **Stratification** preserves the class distribution across both subsets so that rare or skewed classes are represented proportionally in the training and test sets instead of being distorted by random sampling.

* **Why duplicates must be removed before splitting:** If identical messages remain before splitting, the same text can appear in both the training set and the test set. A model could memorize exact strings rather than learning generalizable patterns, inflating reported performance. Removing duplicates prior to splitting prevents exact text leakage between train and test data.
* **Why the test set must never influence model choices:** Selecting features, tuning hyperparameters, or picking models based on test-set performance leaks evaluation signal into model selection and risks overfitting to the test split. The test set should provide an unbiased estimate of generalization; model decisions should rely on training data and validation methods (such as validation splits or cross-validation).

---

### 3. Multinomial Naive Bayes
Multinomial Naive Bayes is a probabilistic classifier commonly applied to discrete token counts or frequency-style text features. Using Bayes' theorem, it computes a score proportional to the posterior probability of class $c$ given feature vector $\mathbf{x} = (x_1, x_2, \dots, x_d)$:

$$P(c \mid \mathbf{x}) \propto P(c) \prod_{j=1}^{d} P(x_j \mid c)^{x_j}$$

Here $P(c)$ is the class prior probability, $x_j$ is the count or weight of feature $j$, and $P(x_j \mid c)$ is the conditional probability of feature $j$ given class $c$ (typically estimated with Laplace/additive smoothing so unseen words do not zero out the product). The classifier selects the class with the highest posterior score.

* **The "naive" assumption:** It assumes **conditional independence** among features given the class—meaning that once the class label is known, each word's occurrence is treated as independent of every other word in the message.
* **Why it still works well for text:** Words in natural language often co-occur and correlate, violating strict independence. However, classification depends on comparing relative class scores rather than estimating exact joint probabilities across a large, sparse vocabulary. Summing log-probabilities across many tokens yields a fast, stable classifier that often performs well on text.

---

### 4. Logistic Regression
Logistic Regression is a linear discriminative classifier that models the probability of the positive class by applying the sigmoid (logistic) function to a linear combination of input features:

$$z = b + \sum_{j=1}^{d} w_j x_j, \qquad P(y = 1 \mid \mathbf{x}) = \frac{1}{1 + e^{-z}}$$

Each feature $x_j$ is weighted by a learned coefficient $w_j$, added to an intercept $b$, and mapped to a probability in $(0, 1)$. Unlike Naive Bayes, Logistic Regression optimizes all weights jointly (typically with regularization) to separate classes directly.

* **What feature weights mean:** A positive weight ($w_j > 0$) shifts the log-odds toward the positive class (`spam`), a negative weight ($w_j < 0$) shifts the log-odds toward the negative class (`ham`), and a weight near zero has weak directional effect. Larger absolute values indicate stronger influence on the prediction.
* **Inspecting what the model learned:** Sorting features by their learned weights shows which words push messages toward `spam` or `ham`. Reviewing these top terms helps check whether the model relies on genuine domain indicators (such as promotional offers or urgent calls to action) or spurious dataset artifacts.

---

### 5. Precision, Recall, F1, and Accuracy
For binary classification with positive class `spam` and negative class `ham`:
* **True Positive (TP):** Actual `spam` predicted as `spam`.
* **False Positive (FP):** Actual `ham` predicted as `spam`.
* **False Negative (FN):** Actual `spam` predicted as `ham`.
* **True Negative (TN):** Actual `ham` predicted as `ham`.

| Metric | Formula | Definition |
| :--- | :--- | :--- |
| **Precision** | $\frac{\text{TP}}{\text{TP} + \text{FP}}$ | Fraction of messages predicted as `spam` that are actually `spam`. |
| **Recall** | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ | Fraction of actual `spam` messages that the model successfully catches. |
| **F1-Score** | $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ | Harmonic mean of precision and recall, balancing false alarms and missed positives. |
| **Accuracy** | $\frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$ | Fraction of all test messages predicted correctly across both classes. |

* **Why accuracy can be misleading on imbalanced data:** When one class is much larger than the other (such as far more `ham` messages than `spam`), predicting the majority class frequently or always can yield high accuracy even when almost all minority (`spam`) cases are missed. Overall accuracy can therefore hide poor minority detection.

---

### 6. Methods for Handling Class Imbalance
Standard training and a fixed `0.5` probability threshold can favor the majority class under class imbalance. Common approaches include:

* **Class Weights (`class_weight="balanced"`):** Assigns higher error penalties to minority-class examples during training.
  * *Trade-off:* Typically increases minority recall and catches more positives, but often raises false positives (lowering precision) and may slightly reduce overall accuracy.
* **Resampling (Oversampling / Undersampling):** Balances class counts in the training set by duplicating/synthesizing minority instances or dropping majority instances.
  * *Trade-off:* Oversampling adds training overhead and risks overfitting repeated texts; undersampling discards potentially informative majority examples and can affect probability calibration.
* **Decision Threshold Tuning:** Changes the probability threshold used to classify a message as positive after training (for example, lowering it below `0.5`).
  * *Trade-off:* Can improve recall without retraining, but increases false alarms (lower precision) and requires a validation set to avoid overfitting the threshold to the test set.

---

### 7. Case Study: SMS Spam Classification
A standard case study in classical text classification is **SMS spam detection** using the **SMS Spam Collection** dataset (short text messages labeled `ham` or `spam`).

* **Data:** The SMS Spam Collection dataset (5,574 English SMS messages labeled `ham` or `spam`), which is imbalanced toward `ham` messages.
* **Features:** Preprocessing and **TF-IDF** vectorization, weighting terms higher when frequent in a message but rare across the corpus.
* **Models Compared:** Classical text classifiers such as **Multinomial Naive Bayes** and **Logistic Regression** (or **SVM**) evaluated on train/test splits using accuracy, precision, recall, and F1.
* **Results:** Classical TF-IDF pipelines achieve high overall accuracy and strong spam F1 scores on short SMS messages, showing that lightweight sparse token representations remain effective and fast for spam detection.

#### References
* Almeida, T. A., & Hidalgo, J. M. G. (2011). *SMS Spam Collection Data Set*. UCI Machine Learning Repository.
* Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (3rd ed.). Chapters on Naive Bayes, Logistic Regression, and Text Classification.
* Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

---

## Part B – Practical

### Task 4 – Comparison Table
*(Replace `[...]` placeholders with exact values from `output.txt`.)*

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
| :--- | :---: | :---: | :---: | :---: |
| 1. `CountVectorizer` + `MultinomialNB` | `[acc_1]` | `[prec_1]` | `[rec_1]` | `[f1_1]` |
| 2. `TfidfVectorizer` + `MultinomialNB` | `[acc_2]` | `[prec_2]` | `[rec_2]` | `[f1_2]` |
| 3. `TfidfVectorizer` + `LogisticRegression(max_iter=1000)` | `[acc_3]` | `[prec_3]` | `[rec_3]` | `[f1_3]` |
| 4. `TfidfVectorizer` + `LogisticRegression(max_iter=1000, class_weight="balanced")` | `[acc_4]` | `[prec_4]` | `[rec_4]` | `[f1_4]` |
| 5. `TfidfVectorizer(stop_words="english")` + `LogisticRegression(max_iter=1000, class_weight="balanced")` | `[acc_5]` | `[prec_5]` | `[rec_5]` | `[f1_5]` |

---

### Task 6 – Hand Calculation (Model 4)
*(Replace `[...]` placeholders with Model 4 confusion matrix values and metrics from `output.txt`.)*

* **Precision:** $\frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{\text{[TP4]}}{\text{[TP4]} + \text{[FP4]}} = \text{[prec_4]}$
* **Recall:** $\frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{\text{[TP4]}}{\text{[TP4]} + \text{[FN4]}} = \text{[rec_4]}$
* **F1-Score:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \text{[f1_4]}$

These manual results match Model 4's spam scores in the classification report.

---

### Short Answers (Tasks 1–10)
*(Fill in the bracketed items from your `output.txt`.)*

1. **Explore:** The raw file contains `[total_rows]` rows, `[missing_text]` missing-text rows, and `[duplicate_text]` duplicate text rows. Label counts are `[ham_count]` `ham` and `[spam_count]` `spam`, giving a spam share of `[spam_share]%`.
2. **Clean and split:** Removing missing and duplicate messages leaves `[clean_rows]` rows saved in `dataset/clean_sms_spam_practice.csv`. Using `test_size=0.2`, `random_state=7`, and `stratify` creates `[train_size]` training rows (`[train_spam_share]%` spam) and `[test_size]` test rows (`[test_spam_share]%` spam). Stratification keeps the spam shares nearly equal across both splits.
3. **Five pipelines:** All five pipelines were fit on the same training split and evaluated on the test set with full classification reports in `output.txt`. Changing vectorization and `class_weight="balanced"` alters precision, recall, and F1 on the minority `spam` class.
4. **Comparison table:** `[best_recall_model]` achieved the highest spam recall (`[best_recall_value]`). For Naive Bayes on this split, `[nb_better_vec]` had higher spam F1 (`[nb_better_f1]`) than `[nb_other_vec]` (`[nb_other_f1]`).
5. **Confusion matrices:** Model 3 produced `TP=[TP3]`, `FP=[FP3]`, `FN=[FN3]`, and `TN=[TN3]`. Model 4 produced `TP=[TP4]`, `FP=[FP4]`, `FN=[FN4]`, and `TN=[TN4]`.
6. **Metrics by hand:** Calculating from Model 4's confusion matrix (`TP=[TP4]`, `FP=[FP4]`, `FN=[FN4]`) gives precision `[prec_4]`, recall `[rec_4]`, and F1 `[f1_4]`, matching the classification report.
7. **Class imbalance:** Model 4 (`class_weight="balanced"`) caught `[extra_spam]` more spam messages than Model 3 (`[TP4] - [TP3]`) while adding `[extra_fp]` false alarms (`[FP4] - [FP3]`). Higher spam recall came at the cost of extra false positives.
8. **What the model learned:** Model 4's top positive weights include `[top_pos_words]`, while its top negative weights include `[top_neg_words]`. Most positive terms reflect common spam offers or prompts, and `[weight_observation]` stands out upon inspection.
9. **Error analysis:** Among Model 4's missed spam messages (`FN`), a recurring pattern is `[fn_pattern]`. Among false alarms (`FP`), a recurring pattern is `[fp_pattern]`.
10. **New messages:** Model 4 predicted `SPAM, SPAM, HAM, HAM, HAM` for the five new messages with spam probabilities `0.6438, 0.5928, 0.3565, 0.4255, 0.3629`. `All 5 messages were classified as expected (2 SPAM, 3 HAM), though several probabilities sit near the borderline (0.35–0.65) due to the small practice dataset.`

---

### Phone Spam Filter Recommendation
For a phone spam filter, I would choose `[chosen_model]` based on its test performance (`Spam F1=[f1]`, `Precision=[prec]`, `Recall=[rec]`, `TP=[tp]`, `FP=[fp]`, and `FN=[fn]` in `output.txt`). On a personal phone, a **false alarm** (`FP`, flagging a real message as spam) is worse than a **missed spam** (`FN`, letting a spam text through) because missing an important personal or work message disrupts communication, whereas an occasional spam message can simply be ignored or deleted. I prefer a model that balances strong spam detection with low false alarms.