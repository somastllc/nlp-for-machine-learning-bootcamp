 Assignment-4 Classical Classification

## Part A – Research

### 1. Supervised Text Classification
Supervised learning is a machine learning technique that uses labeled data sets to train artificial intelligence (AI) models to identify the underlying patterns and relationships.

binary classification problems, a model predicts whether data fits into one of two classes. The learning techniques that are applied during training have models assess the features in the training data and predict which of two possible labels apply to each data point: positive or negative, true or false, and yes or no. (example: Credit risk prediction (Default/No Default)

Multiclass classification problems classify data with more than two class labels, all of which are mutually exclusive. In this way, multiclass challenges are similar to binary classification tasks, except with more classes. (example: Digit recognition (0–9)

Multilabel classification is used in situations where multiple nonexclusive labels can be assigned to each data point. Unlike exclusivity-based classification types, multilabel classification allows for the possibility that data points exhibit characteristics of more than one category—a closer reflection of the real-world ambiguity in big data collections.(example: Music genre classification)

### 2. Train/Test Split and Stratification
The train-test split is a technique for evaluating the performance of a machine learning algorithm.It can be used for classification or regression problems and can be used for any supervised learning algorithm.

The training set contains most of the available data (typically 60-80% of the total data set) and is used to teach the machine learning model

The test set is an entirely separate part of the data (typically 10-20% of the total data set), kept aside from both training and validation data. It evaluates final model performance after training is complete.

Stratified ensures the same class distribution appears in the training set, validation set, and test set, producing class balanced data sets across all splits.

* **Why duplicates must be removed before splitting:** If duplicate messages remain in the dataset before splitting, one copy can be placed in the training set while an identical copy lands in the test set. Evaluating on exact duplicates already seen during training inflates test performance and hides overfitting rather than measuring true generalization to unseen messages.
* **Why the test set should never influence model choices:** If model selection, hyperparameter tuning, or feature engineering decisions are based on test-set scores, information from the test set leaks into the modeling process. The test set then stops acting as an unbiased final benchmark and produces overly optimistic estimates of real-world performance.

### 3. Multinomial Naive Bayes
Multinomial Naive Bayes is a variation of the Naive Bayes algorithm designed for discrete data. It is commonly used in text classification, where features represent word counts or frequencies.

* **How Multinomial Naive Bayes classifies text:** Using Bayes' theorem, it calculates the posterior probability of each class $c$ given a document $d$ by multiplying the class prior probability $P(c)$ by the likelihood of the document's observed word counts $\prod_{i} P(w_i \mid c)^{x_i}$ (typically with Laplace smoothing so unseen words do not produce zero probabilities), and assigns the document to the class with the highest posterior score.
* **What the "naive" assumption is:** It assumes that all word occurrences in a document are conditionally independent of one another given the class label—meaning the presence or count of one word does not affect the probability of any other word appearing once the class is known.
* **Why it still works well for text:** Even though words in real sentences are not independent, classification only requires selecting the class with the largest score rather than estimating exact probabilities. Because strong class-specific keywords accumulate evidence in the right direction, Multinomial Naive Bayes remains fast, scalable to large vocabularies, and highly effective for text categorization.

### 4. Logistic Regression
logistic regression algorithm for classification, and apply it to text categorization, the task of assigning a label or text categorization category to a text or document.

* **How Logistic Regression classifies text:** Logistic Regression represents a document as a numerical feature vector $\mathbf{x}$ (such as word counts or TF-IDF weights), computes a weighted linear combination $\mathbf{w}^\top \mathbf{x} + b$, and passes that score through the sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$ to output a probability between $0$ and $1$ for the positive class.
* **What its feature weights mean:** Each weight $w_j$ measures the direction and strength of feature $j$'s effect on the log-odds of the positive class. Positive weights push predictions toward the positive class (e.g., spam), negative weights push predictions toward the negative class (e.g., ham), and weights close to zero contribute very little to the decision.
* **How weights can be used to inspect what the model learned:** By pairing the learned coefficient vector $\mathbf{w}$ with the vectorizer's vocabulary and sorting from largest positive to most negative weights, we can directly see which specific words or phrases drive the classifier's predictions and verify whether it learned meaningful domain signals.

### 5. Confusion Matrix, Precision, Recall, F1, and Accuracy
A confusion matrix confusion matrix is a table for visualizing how an algorithm performs with respect to the human gold labels, using two dimensions (system output and gold labels), and each cell labeling a set of possible outcomes.

Precision focus on the quality of the model’s positive predictions. It tells us how many of the "positive" predictions were actually correct. It is important in situations where false positives need to be minimized such as detecting spam emails or fraud. Precision is defined as Precision = true positives /true positives + false positives
Recall measures the percentage of items actually present in the input that were correctly identified by the system. Recall is defined as Recall = true positives /true positives + false negatives

Accuracy shows how many predictions the model got right out of all the predictions. It gives idea of overall performance but it can be misleading when one class is more dominant over the other.
F1-Score combines precision and recall into a single metric to balance their trade-off. It provides a better sense of a model’s overall performance particularly for imbalanced datasets.

### 6. Handling Class Imbalance
Class imbalance occurs when one class (the majority class) has far more examples than the other class (the minority class), causing standard classifiers to favor the majority class. Common methods for handling class imbalance include:

* **Class Weights (e.g., `class_weight="balanced"`):** Assigns higher misclassification penalties to errors on the minority class during training so the model pays greater attention to minority examples.
  * *Trade-off:* Improves minority-class recall without duplicating data, but usually decreases precision by generating more false positives (false alarms) and can shift predicted probabilities away from true base rates.
* **Resampling (Oversampling or Undersampling):** Balances the training set by either duplicating/synthesizing minority-class examples (oversampling/SMOTE) or removing majority-class examples (undersampling) strictly on the training split.
  * *Trade-off:* Oversampling increases training time and can cause overfitting to repeated minority examples, while undersampling speeds up training at the cost of discarding potentially useful majority-class examples.
* **Changing the Decision Threshold:** Keeps the trained model unchanged and adjusts the classification probability threshold (e.g., lowering the cutoff from $0.5$ to $0.3$ to catch more positive instances).
  * *Trade-off:* Allows direct control over the balance between precision and recall for a specific application, but lowering the threshold to increase recall inevitably raises false positives (and raising the threshold lowers recall).

### 7. Case Study: Comparative Analysis of Machine Learning Models for Spam Email Detection (Almarri, 2025)
* **Source:** Almarri, R. (2025). *Comparative Analysis of Machine Learning Models for Spam Email Detection* (Master's Thesis, Rochester Institute of Technology, RIT Digital Institutional Repository).
* **Data:** A publicly available Kaggle email dataset containing **5,572 labeled email messages** categorized into spam and legitimate (ham) emails.
* **Features:** Natural language processing (NLP) preprocessing steps including **tokenization**, **lemmatization**, and **TF-IDF vectorization** to convert raw email text into weighted numerical feature vectors.
* **Models Compared:** Classical supervised machine learning approaches for spam email detection centered on **Logistic Regression** paired with TF-IDF features, alongside comparative evaluation of classical classification baselines (with ensemble methods and deep learning models noted for future real-time extensions).
* **Results:** Quantitative model training, evaluation, and visualization demonstrated that properly preprocessed **Logistic Regression** achieved high accuracy, high precision, and strong **ROC-AUC** scores, proving that a low-cost linear classifier with TF-IDF features provides strong, interpretable spam-detection performance.


---

### References
* Almarri, R. (2025). *Comparative Analysis of Machine Learning Models for Spam Email Detection*. Master's Thesis, Rochester Institute of Technology (RIT Digital Institutional Repository).
* Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer.
* He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263–1284.
* Jurafsky, D., & Martin, J. H. (2024). *Speech and Language Processing* (3rd ed. draft). Stanford University.


## Part B: Practical

### Comparison Table (Task 4)

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
| :--- | :---: | :---: | :---: | :---: |
| 1. CountVectorizer + MultinomialNB | 0.98 | 0.97 | 0.89 | 0.93 |
| 2. TfidfVectorizer + MultinomialNB | 0.95 | 1.00 | 0.63 | 0.78 |
| 3. TfidfVectorizer + LogisticRegression | 0.97 | 0.99 | 0.77 | 0.87 |
| 4. TfidfVectorizer + LogisticRegression (balanced) | 0.98 | 0.94 | 0.92 | 0.93 |
| 5. TfidfVectorizer (stop_words) + LogisticRegression (balanced) | 0.98 | 0.92 | 0.90 | 0.91 |

### Hand Calculation (Task 6)

Using the confusion matrix for **Model 4** (`[[892, 8], [11, 120]]`), the values are: **TN = 892**, **FP = 8**, **FN = 11**, and **TP = 120**[span_0](start_span)[span_0](end_span)[span_1](start_span)[span_1](end_span).

* **Precision:** $\text{TP} / (\text{TP} + \text{FP}) = 120 / (120 + 8) = 120 / 128 = 0.9375$
* **Recall:** $\text{TP} / (\text{TP} + \text{FN}) = 120 / (120 + 11) = 120 / 131 \approx 0.9160$
* **F1 Score:** $2 \times (\text{Precision} \times \text{Recall}) / (\text{Precision} + \text{Recall}) = 2 \times (0.9375 \times 0.9160) / (0.9375 + 0.9160) \approx 0.9266$[span_2](start_span)[span_2](end_span)[span_3](start_span)[span_3](end_span)

These manually calculated values (`0.9375`, `0.9160`, `0.9266`) match the `spam` metrics in Model 4's `classification_report` (`0.94`, `0.92`, `0.93`) when rounded to two decimal places[span_4](start_span)[span_4](end_span)[span_5](start_span)[span_5](end_span).

---

### Short Answers (Tasks 1–10)

* **Task 1 (Data loading & cleaning):** The cleaned dataset `dataset/clean_sms.csv` (5,151 total messages: 4,498 `ham` and 653 `spam`) was loaded with `pandas` to inspect the `text` and `label` columns[span_6](start_span)[span_6](end_span). Separating the features (`X`) and target labels (`y`) prepared the text for vectorization. Clean input text ensures consistent tokenization across all models.

* **Task 2 (Train / test split):** The dataset was split into 80% training (`4,120` samples: `3,598` ham, `522` spam) and 20% testing (`1,031` samples: `900` ham, `131` spam) using `random_state=7` and `stratify=y`[span_7](start_span)[span_7](end_span). Stratification preserved the exact class balance (`~87.3%` ham and `~12.7%` spam) across both sets[span_8](start_span)[span_8](end_span). This prevents sampling bias during evaluation.

* **Task 3 (Five classical pipelines):** Five scikit-learn `Pipeline` models were constructed and trained combining `CountVectorizer` or `TfidfVectorizer` with `MultinomialNB` or `LogisticRegression`[span_9](start_span)[span_9](end_span). Class weighting (`class_weight="balanced"`) was added in Models 4 and 5, and English stop words (`stop_words="english"`) were removed in Model 5[span_10](start_span)[span_10](end_span). Fitting inside pipelines prevents data leakage between training and test splits.

* **Task 4 (Comparison table):** **Model 4** (`TfidfVectorizer + LogisticRegression (balanced)`) achieved the highest spam recall (`0.92`) and tied with Model 1 for the highest spam F1 score (`0.93`)[span_11](start_span)[span_11](end_span)[span_12](start_span)[span_12](end_span). With Naive Bayes, `CountVectorizer` (Model 1: `0.93` F1, `0.89` recall) substantially outperformed `TfidfVectorizer` (Model 2: `0.78` F1, `0.63` recall) because raw word counts align better with Multinomial Naive Bayes's probability assumptions[span_13](start_span)[span_13](end_span).

* **Task 5 (Confusion matrices):** With `labels=["ham", "spam"]`, **Model 3** produced `[[899, 1], [30, 101]]` (`TN=899`, `FP=1`, `FN=30`, `TP=101`), whereas **Model 4** produced `[[892, 8], [11, 120]]` (`TN=892`, `FP=8`, `FN=11`, `TP=120`)[span_14](start_span)[span_14](end_span)[span_15](start_span)[span_15](end_span). Model 3 missed 30 spam messages while flagging only 1 false alarm, whereas Model 4 cut missed spam down to 11[span_16](start_span)[span_16](end_span).

* **Task 6 (Metrics by hand):** Calculating precision (`0.9375`), recall (`0.9160`), and F1 (`0.9266`) manually from Model 4's confusion matrix (`TP=120`, `FP=8`, `FN=11`) matched the `classification_report` (`0.94`, `0.92`, `0.93`) after rounding[span_17](start_span)[span_17](end_span)[span_18](start_span)[span_18](end_span). Overall accuracy from the matrix was `(120 + 892) / 1031 = 0.9816` (`0.98`)[span_19](start_span)[span_19](end_span)[span_20](start_span)[span_20](end_span).

* **Task 7 (Class imbalance):** The dataset has a strong class imbalance of `87.29%` ham (`4,498`) versus `12.71%` spam (`653`)[span_21](start_span)[span_21](end_span). Applying `class_weight="balanced"` in Model 4 caused the model to catch **19 extra spam messages** (`120` vs. `101`, raising recall from `0.77` to `0.92`) at the cost of **7 extra false alarms** (`8` vs. `1`)[span_22](start_span)[span_22](end_span)[span_23](start_span)[span_23](end_span).

* **Task 8 (What the model learned):** Model 4's largest positive weights (toward spam) were `call` (`5.0069`), `txt` (`4.8318`), `text` (`3.6146`), `free` (`3.4710`), `claim` (`3.2631`), `stop` (`3.2196`), `reply` (`3.1988`), `mobile` (`3.1588`), `www` (`3.1506`), and `150p` (`2.9601`), while its most negative weights (toward ham) were `me` (`-2.9767`), `my` (`-2.6248`), `ok` (`-2.0668`), `that` (`-1.9079`), `lt` (`-1.8808`), `gt` (`-1.8742`), `come` (`-1.7683`), `it` (`-1.6595`), `can` (`-1.6399`), and `how` (`-1.6125`)[span_24](start_span)[span_24](end_span). These weights make sense because promotional/action words strongly indicate SMS spam, while personal pronouns and casual conversational words indicate normal messages; `lt` and `gt` come from HTML-encoded entities (`&lt;`, `&gt;`) common in ham texts[span_25](start_span)[span_25](end_span).

* **Task 9 (Error analysis):** Model 4's 5 missed spam messages (`FN`: `"ringtoneking 84484"`, `"Sorry I missed your call let's talk when you have the time. I'm on 07090201529"`, `"dating:i have had two of these..."`, `"2/2 146tf150p"`, and `"Goal! Arsenal 4 (Henry, 7 v Liverpool 2..."`) were either very short codes lacking standard spam trigger words or written in a conversational/sports-update style[span_26](start_span)[span_26](end_span). Its 5 false alarms (`FP`: `"Host-based IDPS for Linux systems."`, `"Have you heard from this week?"`, `"Why didn't u call on your lunch?"`, `"I liked the new mobile"`, and `"Waiting for your call."`) were short ham messages containing high-weight spam tokens like `call` and `mobile`[span_27](start_span)[span_27](end_span)[span_28](start_span)[span_28](end_span).

* **Task 10 (New messages):** Testing 5 new messages on Model 4 yielded: (1) `"Congratulations! You won a free iPhone..."` → `SPAM` (`0.9873`), (2) `"URGENT: Your bank account is suspended..."` → `SPAM` (`0.6969`), (3) `"Hey, are we still meeting at the library..."` → `HAM` (`0.0399`), (4) `"Can you send me the notes from today's lecture..."` → `HAM` (`0.0861`), and (5) `"Don't forget to buy milk and bread..."` → `HAM` (`0.3024`)[span_29](start_span)[span_29](end_span)[span_30](start_span)[span_30](end_span). None of the predictions were wrong, though message #5 had a slightly elevated spam probability (`0.3024`) because it was short and lacked strong ham keywords (`me`, `my`, `ok`)[span_31](start_span)[span_31](end_span)[span_32](start_span)[span_32](end_span).

---

### Final Recommendation (Phone Spam Filter)

I would choose **Model 4 (`TfidfVectorizer + LogisticRegression (balanced)`)** for a phone's spam filter because it achieved `0.98` overall accuracy, `0.92` spam recall, `0.94` spam precision, and `0.93` spam F1—catching `120` out of `131` spam messages (`19` more than the unbalanced Model 3) while producing only `8` false alarms out of `900` legitimate messages[span_33](start_span)[span_33](end_span)[span_34](start_span)[span_34](end_span). For a mobile phone spam filter, a **missed scam (`FN`) is worse than a false alarm (`FP`)**, because allowing a phishing link or financial scam to reach a user's main inbox can lead to fraud or financial loss, whereas a small number of false alarms (`0.89%` of ham) can easily be reviewed in a spam folder.

* Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
* Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management*, 45(4), 427–437.
