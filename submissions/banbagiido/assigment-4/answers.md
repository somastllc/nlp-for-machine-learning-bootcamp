# Assignment 4 – Classical Classification

# Part A – Research

## 1. Supervised text classification

**Definition.** Supervised text classification is the task of learning a function that maps a piece of text (an email, an SMS, a review, a news article) to a label from a fixed set, using a training set of texts whose correct labels are already known. The model sees labelled examples, finds statistical regularities between the words in the text and the labels, and then applies them to new texts it has never seen (Jurafsky & Martin, 2024, ch. 4; Sebastiani, 2002). The word *supervised* means that a human (or some trusted process) supplied the answers during training.

A typical pipeline has three steps: (1) turn text into numbers (features, for example word counts or TF-IDF weights); (2) fit a classifier on those features; (3) evaluate on held-out data.

| Type | Definition | Real-life example |
|---|---|---|
| **Binary** | Exactly two classes; each text gets one of them. | An SMS is either *spam* or *ham* (not spam). |
| **Multiclass** | Three or more classes; each text gets exactly **one** class. | A news article is assigned to one of *sports, politics, business, technology*. |
| **Multilabel** | Several labels exist and each text can have **zero, one or many** of them at the same time. | A Stack Overflow question tagged with *python*, *pandas* and *dataframe* simultaneously. |

In binary and multiclass problems the classes are mutually exclusive; in multilabel problems the labels are independent yes/no decisions (often handled as one binary classifier per label).

## 2. Train/test split, stratification, duplicates and the test set

**Train/test split.** We divide the labelled data into a **training set** (used to fit the model) and a **test set** (used once, at the end, to estimate how well the model will work on new data). Measuring performance on the same data used for training is misleading, because a model can simply memorise the training examples; the test set gives an honest estimate of *generalisation* (Hastie, Tibshirani & Friedman, 2009, ch. 7). In scikit-learn this is done with `train_test_split`, for example with `test_size=0.2`.

**Stratification.** With random splitting, the class proportions in the train and test sets can drift, especially when one class is rare. *Stratified* splitting forces both sets to keep (almost) the same class proportions as the full dataset (scikit-learn developers, 2024). If spam is 13% of all messages, a stratified split gives roughly 13% spam in both train and test. This makes the evaluation more stable and prevents an unlucky split with too few positives in the test set.

**Why duplicates must be removed before splitting.** If the same message appears several times, a copy may land in the training set and another copy in the test set. The model then "predicts" a test message that it has literally seen during training, so test scores become too optimistic. This is a form of **data leakage**. Removing duplicates first guarantees that the test messages are genuinely unseen. (Duplicates also give repeated messages extra weight during training.)

**Why the test set must never influence model choices.** If we try many models, features or hyperparameters and keep the one that scores best on the test set, then the test set has been used for selection. The reported score is then biased upward because we picked the configuration that happened to fit that particular sample best; the test set is no longer an unbiased estimate of future performance (Hastie et al., 2009; Raschka, 2018). Choices should be made with cross-validation or a separate validation set taken from the training data; the test set is touched once, for the final report.

## 3. Multinomial Naive Bayes

**How it classifies.** Naive Bayes applies Bayes' rule. For a document *d* with words *w₁ … wₙ* and a class *c*:

> P(c | d) ∝ P(c) × P(w₁ | c) × P(w₂ | c) × … × P(wₙ | c)

The classifier computes this score for every class and predicts the class with the highest value (Jurafsky & Martin, 2024, ch. 4; Manning, Raghavan & Schütze, 2008, ch. 13).

- **Prior P(c):** how common the class is in the training data (for example, the fraction of spam messages).
- **Likelihood P(w | c):** in the *multinomial* model, the probability of word *w* appearing in a document of class *c*, estimated from word counts in that class: (count of *w* in class *c* + α) / (total words in class *c* + α × vocabulary size). The α (usually 1) is **Laplace/additive smoothing**, which prevents a word never seen in a class from producing a probability of zero.
- In practice, log-probabilities are summed to avoid numerical underflow.

The multinomial model uses word **counts** (a word appearing three times counts three times); TF-IDF values, though not integers, also work in practice.

**The "naive" assumption.** Naive Bayes assumes that, given the class, all words are **conditionally independent** of each other and their positions do not matter (bag of words). In reality words are strongly related ("free" and "prize" tend to occur together in spam), so the assumption is false.

**Why it still works well for text.**

1. For *classification*, we only need the correct class to have the highest score, not accurate probabilities. Domingos & Pazzani (1997) showed that Naive Bayes can be optimal even when the independence assumption is violated, because dependencies often affect all classes in a similar way and cancel out in the comparison.
2. Text has many features and relatively little data per feature; a simple model with very few parameters has low variance and rarely overfits (Ng & Jordan, 2001).
3. Training is just counting, so it is extremely fast and scales to large vocabularies.
4. Strongly indicative words ("winner", "claim", "txt") dominate the sum, so even rough probabilities give the right decision.

Its weakness is that the probabilities it outputs are usually over-confident (close to 0 or 1) and poorly calibrated (Rennie et al., 2003).

## 4. Logistic Regression

**How it classifies.** Logistic regression is a **discriminative** linear model: it directly models P(class | text). Each document is a feature vector **x** (for example TF-IDF weights); the model learns one weight *wⱼ* per feature and a bias *b*. It computes a score

> z = w · x + b

and converts it to a probability with the sigmoid (logistic) function:

> P(spam | x) = 1 / (1 + e^(−z))

By default, the message is classified as spam if this probability is ≥ 0.5 (equivalently z ≥ 0). Training finds the weights that minimise the **log-loss** (cross-entropy), usually with L2 regularisation to prevent overfitting (Jurafsky & Martin, 2024, ch. 5).

**What the weights mean.** Each weight tells how a feature pushes the score. A **positive** weight on a word increases the log-odds of the positive class (spam); a **negative** weight pushes toward the other class (ham); a weight near zero means the word is not informative. Precisely, increasing a feature by one unit multiplies the odds of the positive class by e^(wⱼ), all other features held fixed.

**Inspecting the model.** After training, we pair each weight with its word (from the vectorizer's vocabulary), sort them, and look at the largest positive and most negative ones. This reveals what the model relies on, lets us check whether it uses sensible signals (e.g. "claim", "prize", "urgent" for spam), and can expose problems such as dataset artefacts or spurious correlations (Ribeiro, Singh & Guestrin, 2016). Caveat: correlated features share weight, so a low weight does not always mean a word is unimportant.

## 5. Precision, recall, F1 and accuracy

With spam as the **positive** class, the confusion matrix has four cells:

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actually ham** | TN (true negative) | FP (false positive: a false alarm) |
| **Actually spam** | FN (false negative: missed spam) | TP (true positive) |

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN): the share of all predictions that are correct.
- **Precision** = TP / (TP + FP): of the messages flagged as spam, how many really are spam.
- **Recall** (sensitivity) = TP / (TP + FN): of all real spam, how much was caught.
- **F1** = 2 × precision × recall / (precision + recall): the harmonic mean of precision and recall; it is low if either one is low.

**Why accuracy misleads on imbalanced data.** Suppose 87% of messages are ham. A useless model that always predicts "ham" gets 87% accuracy while catching **0%** of spam (recall = 0). Because the majority class dominates the count, accuracy hides poor performance on the minority class, which is usually the class we care about (He & Garcia, 2009; Saito & Rehmsmeier, 2015). Per-class precision, recall and F1 give a more honest picture.

## 6. Handling class imbalance

| Method | How it works | Trade-off |
|---|---|---|
| **Class weights** (e.g. `class_weight='balanced'`) | Errors on the minority class get a larger penalty in the loss; the weight is inversely proportional to class frequency. | Usually raises minority recall but lowers precision (more false alarms). No data is changed, so it is cheap. |
| **Oversampling** (random, or SMOTE; Chawla et al., 2002) | Duplicate or synthesise minority examples until classes are balanced. | Increases minority recall; random duplication can cause overfitting, and synthetic text examples are hard to make meaningful. |
| **Undersampling** | Remove majority-class examples. | Fast and balances classes, but throws away information and may hurt overall performance. |
| **Changing the decision threshold** | Predict spam when P(spam) ≥ t instead of 0.5, with t chosen on validation data. | Lowering t increases recall and reduces precision; raising t does the opposite. The model itself is unchanged (Elkan, 2001). Needs reasonably calibrated probabilities. |
| **Better metrics / cost-sensitive evaluation** | Use precision, recall, F1 or precision–recall curves; assign explicit costs to FP and FN. | Does not change the model by itself but ensures we optimise what matters. |

The common theme is that these methods **move the balance between false positives and false negatives**; none of them makes the model better at the underlying problem for free.

## 7. Case study: SMS spam filtering

**Source.** Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the study of SMS spam filtering: new collection and results.* Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11), 259–262. https://doi.org/10.1145/2034691.2034742 — Dataset: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

- **Data:** The authors built the **SMS Spam Collection**, with 5,574 English messages labelled *ham* (4,827, about 86.6%) or *spam* (747, about 13.4%), gathered from public sources. The dataset is strongly imbalanced.
- **Features:** Text was tokenised into words (bag of words), with experiments on lower-casing and tokenisation choices; SMS-specific problems (short length, abbreviations, informal spelling) were discussed.
- **Models compared:** Several well-known classifiers, including Naive Bayes variants, Support Vector Machines, k-nearest neighbours and others, compared using cross-validation.
- **Results:** The SVM gave the best overall results, with a high spam-catching rate and a low rate of blocked legitimate messages; Naive Bayes-based methods were competitive and very fast.

*Verify the exact figures in the paper before submitting.*

## References

Each entry has a link (DOI, arXiv or publisher/author page). Open each one before submitting to confirm it loads and matches what you cite.

- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: new collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11)*, 259–262. https://doi.org/10.1145/2034691.2034742
- Almeida, T. A., & Gómez Hidalgo, J. M. (n.d.). SMS Spam Collection (dataset, UCI Machine Learning Repository). https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357. https://doi.org/10.1613/jair.953 (free copy: https://arxiv.org/abs/1106.1813)
- Domingos, P., & Pazzani, M. (1997). On the optimality of the simple Bayesian classifier under zero-one loss. *Machine Learning, 29*, 103–130. https://doi.org/10.1023/A:1007413511361
- Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of IJCAI 2001*, 973–978. https://ijcai.org/proceedings/2001/133
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-84858-7 (free PDF: https://hastie.su.domains/ElemStatLearn/)
- He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239
- Jurafsky, D., & Martin, J. H. (2024). *Speech and Language Processing* (3rd ed. draft), ch. 4 (Naive Bayes) and ch. 5 (Logistic Regression). https://web.stanford.edu/~jurafsky/slp3/
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*, ch. 13. Cambridge University Press. https://nlp.stanford.edu/IR-book/
- Ng, A. Y., & Jordan, M. I. (2001). On discriminative vs. generative classifiers: A comparison of logistic regression and naive Bayes. *Advances in Neural Information Processing Systems 14 (NIPS 2001)*. https://ai.stanford.edu/~ang/papers/nips01-discriminativegenerative.pdf
- Raschka, S. (2018). Model evaluation, model selection, and algorithm selection in machine learning. arXiv:1811.12808. https://arxiv.org/abs/1811.12808
- Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). Tackling the poor assumptions of naive Bayes text classifiers. *Proceedings of ICML 2003*, 616–623. https://web.stanford.edu/class/cs276/handouts/rennie.icml03.pdf
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *KDD 2016*. https://arxiv.org/abs/1602.04938
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
- Sebastiani, F. (2002). Machine learning in automated text categorization. *ACM Computing Surveys, 34*(1), 1–47. https://doi.org/10.1145/505282.505283 (free copy: https://arxiv.org/abs/cs/0110053)
- scikit-learn developers. User guide: model evaluation and `train_test_split`. https://scikit-learn.org/stable/modules/cross_validation.html and https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html

---

# Part B – Practical

> All numbers below must come from your own `output.txt`. Replace every **[FILL]** after running:
> `python data_processing_practice.py > output.txt` then `python classification_practice.py >> output.txt`

## Comparison table (Task 4)

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|
| 1 Count + MultinomialNB | [FILL] | [FILL] | [FILL] | [FILL] |
| 2 TF-IDF + MultinomialNB | [FILL] | [FILL] | [FILL] | [FILL] |
| 3 TF-IDF + LogReg | [FILL] | [FILL] | [FILL] | [FILL] |
| 4 TF-IDF + LogReg balanced | [FILL] | [FILL] | [FILL] | [FILL] |
| 5 TF-IDF stop words + LogReg balanced | [FILL] | [FILL] | [FILL] | [FILL] |

## Hand calculation (Task 6, model 4)

- Precision = TP / (TP + FP) = [FILL TP] / ([FILL TP] + [FILL FP]) = [FILL]
- Recall = TP / (TP + FN) = [FILL TP] / ([FILL TP] + [FILL FN]) = [FILL]
- F1 = 2 × P × R / (P + R) = [FILL]
- Matches the classification report: [FILL yes/no]

## Answers to tasks 1–10

**Task 1: Explore.** The raw dataset has [FILL] rows, [FILL] missing texts and [FILL] duplicate texts. The label counts are [FILL] ham and [FILL] spam, so spam is about [FILL]% of the messages. The data is imbalanced, so accuracy alone will not be enough to judge models.

**Task 2: Clean and split.** After removing missing and duplicate texts, [FILL] rows remained. Training set: [FILL] messages with [FILL]% spam; test set: [FILL] messages with [FILL]% spam. The shares are close because `stratify=y` makes `train_test_split` keep the same class proportions in both parts; without it, chance could shift them, especially for the small spam class.

**Task 3: Five pipelines.** All five models were trained on the same split and evaluated with `classification_report`. [FILL: which model has the highest spam F1, and whether removing stop words changed anything.]

**Task 4: Comparison.** The model with the best spam recall is [FILL] (recall = [FILL]). With Naive Bayes, [counts / TF-IDF, FILL] worked better on this split, because [FILL: refer to numbers in the table]. This is one split, so small differences may be noise.

**Task 5: Confusion matrices.** Model 3: TP = [FILL], FP = [FILL], FN = [FILL], TN = [FILL]. Model 4: TP = [FILL], FP = [FILL], FN = [FILL], TN = [FILL]. FP are ham messages wrongly flagged as spam; FN are spam messages that were missed.

**Task 6: Metrics by hand.** Using the model 4 counts, precision = [FILL], recall = [FILL] and F1 = [FILL], which [matches] the classification report. Precision depends on false alarms (FP) while recall depends on missed spam (FN).

**Task 7: Class imbalance.** Compared with model 3, `class_weight="balanced"` caught [FILL] more spam messages (TP4 − TP3) and caused [FILL] extra false alarms (FP4 − FP3). A higher penalty for spam errors raises recall but lowers precision.

**Task 8: What the model learned.** Top spam words: [FILL]. Top ham words: [FILL]. [FILL: do they make sense? Which one is surprising and why?]

**Task 9: Error analysis.** Missed spam: [FILL pattern]. False alarms: [FILL pattern]. [FILL: explain each in 1–2 sentences.]

**Task 10: New messages.** [FILL: table of my five messages, predicted label and P(spam)]. [FILL: which one was wrong or uncertain, and why.]

## Final choice for a phone spam filter

[FILL: one paragraph in your own words. State which model you choose, give evidence from your table and confusion matrices (recall, precision, number of false alarms), and say which mistake you think is worse. Suggested reasoning: a false alarm can hide an important message such as a bank code, while a missed spam is only an annoyance, so precision matters a lot.]
