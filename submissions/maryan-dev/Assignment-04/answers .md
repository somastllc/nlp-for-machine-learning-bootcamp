# Supervised Text Classification: Part A Research Answers and Part B Practical Report
---

# Part A: Research Answers

## 1. Supervised Text Classification

### 1.1 Definition

Supervised text classification is the task of learning a function *f* that maps a piece of text (an email, a tweet, a review, a news article) to one or more predefined categories, using a collection of texts whose correct categories were assigned beforehand by humans or by a trusted process (Sebastiani, 2002; Manning, Raghavan & Schütze, 2008). The word "supervised" refers to the fact that the learning algorithm is shown *labelled* examples: pairs (text, label). From these pairs it infers a rule that it can then apply to new, unseen text.

In practice the pipeline has four stages:

1. **Collect and label** a corpus of documents.
2. **Represent** each document numerically, most commonly as a bag-of-words vector (word counts or TF-IDF weights), because standard learning algorithms operate on numbers and not on raw strings (Jurafsky & Martin, 2024).
3. **Train** a classifier (e.g. Naive Bayes, Logistic Regression, SVM) to minimise errors on the labelled training documents.
4. **Evaluate and deploy**, measuring how well the classifier labels documents it has never seen.

The central goal is **generalisation**: good performance on new text, not merely on the text the model was trained on.

### 1.2 Binary, multiclass and multilabel classification

The three settings differ in how many categories exist and how many of them can apply to one document at the same time.

| Setting | Number of classes | Labels per document | Typical output | Real-life example |
|---|---|---|---|---|
| **Binary** | 2 | Exactly 1 | One of two classes | Email/SMS spam filtering: each message is *spam* or *ham* (legitimate) |
| **Multiclass** | 3 or more | Exactly 1 (classes are mutually exclusive) | One class from a set | News categorisation: an article is assigned to exactly one of *politics, sport, business, technology, health* |
| **Multilabel** | 2 or more | 0, 1 or several at once | A set of labels | Tagging a Stack Overflow question as *python*, *pandas* and *dataframe* simultaneously |

**Binary classification.** The model decides between two outcomes. Because it only needs to separate one class from the other, a single decision boundary or a single probability P(positive | text) is enough. Spam filtering is the classic case: a message either is or is not spam.

**Multiclass classification.** Each document belongs to exactly one of *K* > 2 classes. Algorithms such as Multinomial Naive Bayes handle this natively; Logistic Regression does so through a *softmax* (multinomial) formulation or by combining several binary classifiers in a *one-vs-rest* scheme (Hastie, Tibshirani & Friedman, 2009). A news portal that routes each article to one section is a typical use.

**Multilabel classification.** Here the classes are not mutually exclusive, so the model must answer a yes/no question *independently for every label*. A common strategy, called *binary relevance*, trains one binary classifier per label; more elaborate methods model dependencies between labels (Tsoumakas & Katakis, 2007). A key conceptual point is that multilabel is **not** the same as multiclass: in multiclass the probabilities of classes sum to 1, whereas in multilabel each label has its own independent probability. Evaluation also differs, using measures such as Hamming loss or micro/macro-averaged F1.

---

## 2. Train/Test Split, Stratification, Duplicates and Test-Set Discipline

### 2.1 Why we split

A model evaluated on the same data it learned from will almost always look better than it really is, because it can memorise training examples. To estimate real-world performance we therefore hold back a portion of the labelled data, the **test set**, which the model never sees during training. A typical split is 70/30 or 80/20. The training set is used to fit parameters; the test set provides an honest, one-time estimate of generalisation error (Hastie et al., 2009). When hyper-parameters must be tuned (for example the smoothing value of Naive Bayes or the regularisation strength of Logistic Regression), a further **validation set** or cross-validation inside the training data is used for that purpose, so the test set remains untouched.

### 2.2 Stratification

A plain random split can, by chance, give the training and test sets different class proportions. This matters most when a class is rare. Suppose only 13% of messages are spam: a random test set might contain 9% or 17%, making scores unstable and sometimes leaving too few minority examples to measure anything reliably.

**Stratified splitting** forces each subset to preserve the class proportions of the full dataset. In scikit-learn this is achieved with the `stratify=y` argument of `train_test_split`, or with `StratifiedKFold` for cross-validation (Pedregosa et al., 2011). Stratification does not add information; it reduces the *variance* of the evaluation and guarantees that each class is represented in every subset.

### 2.3 Why duplicates must be removed before splitting

Real text collections often contain exact or near-identical copies: forwarded emails, repeated spam campaigns, retweets, scraped web pages. If duplicates are not removed *before* the split, the same document can land in both the training and the test set. The test example is then not "unseen" at all; the model can simply recall it. This is a form of **data leakage**, and it inflates every metric (Kaufman, Rosset & Perlich, 2012; Lones, 2021).

Empirical studies confirm the problem is not hypothetical. Barz and Denzler (2020) found that a measurable share of the test images in the popular CIFAR benchmarks have near-duplicates in the training data, which flatters reported accuracy; Lee et al. (2022) reached a similar conclusion for large text corpora used to train language models. Gómez Hidalgo, Almeida and Yamakami (2012) explicitly analysed the SMS Spam Collection for such overlap because duplicates could make the learning task artificially easy and compromise method comparisons.

The order of operations matters: **deduplicate first, split second.** Removing duplicates *after* splitting would not fix cross-set overlap.

### 2.4 Why the test set must never influence model choices

Every decision that is informed by test-set performance (choosing between algorithms, picking a TF-IDF setting, tuning a threshold, deciding which features to drop) quietly fits the model to that test set. The more choices are made this way, the more the reported score becomes an optimistic, selection-biased number; this is sometimes called *overfitting to the test set* or *adaptive overfitting*, and Cawley and Talbot (2010) show that selection bias of this kind can be as large as the differences between competing methods.

The test set is only useful as an unbiased witness if it plays that role **exactly once**, at the very end, after all design decisions are final. All tuning should instead use cross-validation or a separate validation set drawn from the training data. Other leakage sources to avoid include fitting the vectoriser (vocabulary, IDF values) on the full dataset before splitting; the vocabulary and IDF must be learned from the training data alone, ideally inside a pipeline.

---

## 3. Multinomial Naive Bayes for Text

### 3.1 How classification works

Naive Bayes is a *generative* probabilistic classifier built on Bayes' theorem. For a document *d* and class *c*:

```
P(c | d)  ∝  P(c) × P(d | c)
```

The classifier picks the class with the largest posterior. The term P(c) is the **prior**, estimated as the fraction of training documents in class *c*. The term P(d | c) is the **likelihood** of the document under that class.

In the **multinomial** model (McCallum & Nigam, 1998), a document is treated as a bag of word occurrences, where each word *w* has a probability P(w | c) of being generated by class *c*. With the naive assumption (below), the likelihood factorises into a product over the words in the document, and in practice the computation is done in log space to avoid numerical underflow:

```
predicted class = argmax over c of [ log P(c) + sum over words w in d of n(w,d) * log P(w | c) ]
```

where n(w,d) is how often *w* occurs in *d*. The word probabilities are estimated from training counts, with **Laplace/additive smoothing** (parameter α) so that a word never seen in a class does not force the whole product to zero:

```
P(w | c) = (count of w in class c + α) / (total words in class c + α * |V|)
```

The procedure is therefore extremely cheap: training is a single pass of counting, and prediction is a sum of logarithms. TF-IDF weights can be used in place of raw counts and often work well in practice, although they violate the strict count interpretation of the model (Rennie et al., 2003).

### 3.2 The "naive" assumption

The assumption is **conditional independence**: given the class, every word is assumed to occur independently of all the others. Under this assumption, P(d | c) = Π P(w | c). In language this is plainly false: *"New"* and *"York"*, or *"free"* and *"prize"*, are strongly dependent, and word order and grammar are ignored entirely.

### 3.3 Why it nevertheless works well

Several complementary explanations appear in the literature:

- **Classification needs the right ranking, not the right probability.** Domingos and Pazzani (1997) showed that Naive Bayes can be optimal for classification even when the independence assumption is badly violated, because the decision depends only on which class's score is *highest*, not on whether the probability estimates are well calibrated. Zhang (2004) later characterised when dependencies between features cancel out or do not change the decision.
- **High dimension, little data per parameter.** Text vocabularies have tens of thousands of features. A model with few parameters and strong bias (Naive Bayes) has low variance and can beat a more flexible model on small datasets (Ng & Jordan, 2001).
- **Evidence accumulates.** Texts such as spam contain many class-indicative words; even if each word's contribution is counted slightly redundantly, the overall direction of the evidence usually stays correct.
- **Speed and simplicity.** It is robust, trains in one pass and is a standard baseline (Manning et al., 2008).

**Known weaknesses.** Probabilities are typically over-confident (pushed toward 0 or 1), long documents magnify the effect of the independence error, and skewed class sizes bias the model. Rennie et al. (2003) proposed practical corrections such as TF-IDF transformation, length normalisation and *complement* Naive Bayes.

---

## 4. Logistic Regression for Text

### 4.1 How classification works

Logistic Regression is a *discriminative* linear model: instead of modelling how the text is generated, it directly models the probability of the label given the features **x** (e.g. a TF-IDF vector):

```
P(y = 1 | x) = sigmoid(w · x + b),   where sigmoid(z) = 1 / (1 + e^(-z))
```

The model first computes a weighted sum of the features, the *score* z = w·x + b, and then squashes it through the sigmoid function into a probability between 0 and 1. A document is assigned to the positive class if the probability exceeds a **threshold** (0.5 by default). The weights **w** and bias *b* are learned by minimising the **log-loss** (cross-entropy) over the training data, usually with a **regularisation** penalty (L2 or L1) that discourages very large weights and combats overfitting in high-dimensional sparse text spaces (Hastie et al., 2009; Jurafsky & Martin, 2024). For more than two classes the model uses the *softmax* function, which assigns a separate weight vector to each class.

Because the decision boundary w·x + b = 0 is a hyperplane, the classifier is linear. This is usually adequate for text, where classes are often close to linearly separable in a high-dimensional word space (Joachims, 1998).

### 4.2 Meaning of the feature weights

Each feature (typically a word or n-gram) has one weight:

- A **positive weight** pushes the score toward the positive class (e.g. spam); a **negative weight** pushes it toward the other class.
- The **magnitude** reflects the strength of the push: with all other words fixed, increasing the feature's value by one unit changes the **log-odds** of the positive class by exactly that weight. Equivalently, exp(weight) is the **odds ratio**; a weight of 1.0 multiplies the odds of the positive class by about 2.7.
- A weight near **zero** means the feature carries little discriminative information (L1 regularisation drives many weights to exactly zero, producing sparse, compact models).

### 4.3 Inspecting what the model learned

Because the model is linear and each weight is tied to a readable token, it is one of the more interpretable text classifiers. A typical inspection routine:

1. Fit the vectoriser and the classifier, then pair `vectorizer.get_feature_names_out()` with `clf.coef_`.
2. Sort weights and list the **top positive** and **top negative** features. For a spam filter one would expect tokens such as *"free"*, *"claim"*, *"txt"* or *"prize"* near the top for spam.
3. For a single prediction, compute the contribution of each word as weight × feature value to explain *why that message* was classified as it was.
4. Look for **red flags**: weights dominated by artefacts (message-length proxies, boilerplate, names, formatting tokens) indicate that the model has learned a shortcut or that data leakage exists.

**Caveats.** Weights are only directly comparable when features are on similar scales (TF-IDF with normalisation helps). Correlated features share credit unpredictably, so a word with a small weight may still be informative if a synonym absorbed its weight; and weights describe association in the training data, not causation. Local-explanation tools such as LIME (Ribeiro, Singh & Guestrin, 2016) can complement weight inspection for non-linear models.

### 4.4 Comparison with Naive Bayes

| Aspect | Multinomial Naive Bayes | Logistic Regression |
|---|---|---|
| Type | Generative: models P(d \| c) and P(c) | Discriminative: models P(c \| d) directly |
| Training | Counting (closed form, one pass) | Iterative optimisation of the log-loss |
| Feature independence | Assumed given the class | Not assumed; weights are learned jointly |
| Probabilities | Often over-confident | Usually better calibrated |
| Best when | Little data, need a fast baseline | More data; usually higher asymptotic accuracy (Ng & Jordan, 2001) |

---

## 5. Precision, Recall, F1 and Accuracy

### 5.1 The confusion matrix

For a binary problem, with one class designated *positive* (spam), every prediction falls in one of four cells:

| | **Predicted positive** | **Predicted negative** |
|---|---|---|
| **Actually positive** | True Positive (TP) | False Negative (FN) |
| **Actually negative** | False Positive (FP) | True Negative (TN) |

### 5.2 Definitions

| Metric | Formula | Plain-language meaning |
|---|---|---|
| **Accuracy** | (TP + TN) / (TP + TN + FP + FN) | Share of *all* predictions that were correct |
| **Precision** | TP / (TP + FP) | Of everything flagged positive, how much really was positive? Measures the cost of false alarms |
| **Recall** (sensitivity, TPR) | TP / (TP + FN) | Of all real positives, how many were found? Measures the cost of misses |
| **F1 score** | 2 · P · R / (P + R) | Harmonic mean of precision and recall; high only when *both* are high |

The harmonic mean is used rather than the arithmetic mean because it is dominated by the lower value, so a model cannot hide terrible recall behind perfect precision (Sokolova & Lapalme, 2009). The more general F-beta score weights recall β times as much as precision. For multiclass problems these metrics are computed per class and then averaged: *macro* (every class counts equally), *micro* (every document counts equally) or *weighted* (by class size).

### 5.3 Why accuracy misleads on imbalanced data

Accuracy treats every error equally and is dominated by the majority class. Consider 1,000 messages, of which 20 are spam (2%). A useless "classifier" that labels *everything* as ham gets 980 right: **98% accuracy**, yet its recall for spam is **0%** and its precision is undefined. The F1 score of the spam class is 0, which reveals the failure immediately.

In the same spirit, a model with 99% accuracy may sound excellent, but if the minority class is the one of interest (fraud, disease, spam), the relevant question is how many minority cases are caught (recall) and how trustworthy its alerts are (precision). Accuracy also ignores that error types usually carry **different costs**: wrongly blocking a legitimate email (FP) is typically worse than letting one spam through (FN), whereas in medical screening the opposite holds. For this reason, imbalanced tasks are better judged with per-class precision/recall/F1, the confusion matrix itself, and curve-based measures. Saito and Rehmsmeier (2015) show that the precision-recall curve is more informative than the ROC curve when positives are rare, because ROC's false-positive rate is diluted by the large number of true negatives.

---

## 6. Handling Class Imbalance

Imbalance means one class is far rarer than the other(s). Standard learners minimise overall error, so they are drawn toward the majority class. Methods fall into three families: modifying the *loss*, modifying the *data*, and modifying the *decision rule* (He & Garcia, 2009; Japkowicz & Stephen, 2002).

| Method | What it does | Trade-off it makes |
|---|---|---|
| **Class weights** (cost-sensitive learning) | Multiplies the training loss of minority-class errors by a larger factor (e.g. `class_weight="balanced"` in scikit-learn, which weights classes inversely to frequency) | Raises recall for the minority class but lowers precision (more false alarms). No data is changed, but the estimated probabilities become shifted and less calibrated (Elkan, 2001) |
| **Random oversampling** | Duplicates minority examples until classes are balanced | Simple and keeps all information, but copies can cause overfitting to repeated examples; training time grows |
| **Random undersampling** | Discards majority examples | Fast and balanced, but throws away potentially useful data, increasing variance |
| **Synthetic oversampling (SMOTE)** | Creates new minority points by interpolating between neighbouring minority examples (Chawla et al., 2002) | Reduces the duplicate-overfitting problem, but interpolation in sparse, very high-dimensional text vectors can create unrealistic points; it must be applied **only to the training folds**, never before splitting |
| **Threshold moving** | Keeps the trained model but changes the cut-off on the predicted probability (e.g. flag as spam if P > 0.3 instead of 0.5) | Slides the operating point along the precision-recall curve: a lower threshold gives higher recall and lower precision, and vice versa. It needs reasonably calibrated scores, and the threshold must be chosen on validation data, not the test set |
| **Collecting more minority data / data augmentation** | Adds real or paraphrased minority examples | Most principled, but costly; augmentation may add label noise |

**Practical guidance.** (1) Resampling and class weights change the training distribution, so the evaluation set must keep the *original* distribution to give realistic numbers. (2) Because threshold moving and class weighting have similar effects on the decision boundary, they are often alternatives rather than additions. (3) The right choice depends on the relative cost of false positives versus false negatives; there is no universally best method, so the decision should be made with cross-validation and a metric that suits the task (F1 of the minority class, PR-AUC, or a cost-weighted score).

---

## 7. Case Study: SMS Spam Filtering

**Source.** Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the study of SMS spam filtering: new collection and results.* Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11), pp. 259–262. https://doi.org/10.1145/2034691.2034742

### 7.1 Problem and motivation

Almeida et al. (2011) explain that the growth of mobile phone use led to a sharp rise in SMS spam. The authors note that filtering is hard because SMS messages are very short, which gives content-based filters less evidence to work with, and because little public data existed to compare methods. Their main contribution was a new, public, real and non-encoded collection, which they describe as the largest of its kind at the time, together with baseline experiments.

### 7.2 Data

The **SMS Spam Collection v.1** is now hosted by the UCI Machine Learning Repository. According to the dataset documentation (UCI Machine Learning Repository, n.d.):

- **5,574 English messages**, labelled *ham* (legitimate) or *spam*.
- **4,827 ham (86.6%)** and **747 spam (13.4%)**, so the task is moderately **imbalanced** and binary.
- Sources: 425 spam messages manually extracted from the UK Grumbletext forum; ham messages from volunteers who knew their contributions would be made public (including a National University of Singapore SMS corpus); and the earlier SMS Spam Corpus v.0.1 Big (1,002 ham and 322 spam).
- Messages are not chronologically sorted.

A follow-up paper by the same group (Gómez Hidalgo et al., 2012) analysed the collection specifically to check that duplication or overlap would not make the learning task artificially easy, which connects directly to the point in Section 2.3.

### 7.3 Features

Messages were treated as text and converted into **bag-of-words style vectors** (tokenisation of words and symbols, with the standard text-representation techniques used in the earlier SMS and email spam literature, such as Cormack et al., 2007). Because SMS texts are short and contain abbreviations, digits and symbols, tokenisation choices matter more than in long documents.

### 7.4 Models compared

The authors evaluated a range of established classifiers from the spam-filtering and text-categorisation literature, including **Naive Bayes variants, Support Vector Machines (SVM), k-nearest neighbours, boosted Naive Bayes, and other tree/rule-based learners**, using held-out evaluation and measures that distinguish the two error types: the percentage of spam *caught* (recall on spam) and the percentage of legitimate messages *blocked* (false-positive rate on ham), along with overall accuracy and a combined score.

### 7.5 Results

The reported conclusion of the study and its later extension (Almeida, Gómez Hidalgo & Silva, 2013) is that **SVM achieved the best overall performance** among the compared methods, outperforming Naive Bayes while keeping the number of blocked legitimate messages low. This is consistent with the general finding in the text-classification literature that linear SVMs (and, similarly, regularised Logistic Regression) are very strong on high-dimensional sparse text (Joachims, 1998), with Naive Bayes serving as a fast baseline.

> **Verification note.** Dataset statistics above were checked against the official dataset README and the UCI repository page. For the precise per-model percentages, consult the results table of the original DocEng '11 paper (and the 2013 extension) directly; I have deliberately not quoted exact figures from memory, so that no numbers are reported that I have not been able to confirm.

### 7.6 Lessons for Part B

- The data are **imbalanced (about 13% spam)**, so accuracy alone would flatter weak models; spam recall, precision and F1 should be reported (Section 5).
- Deduplication and a leakage check are part of dataset validity (Section 2).
- The two error types are not equally costly: blocking a genuine message is worse than missing a spam, which motivates **threshold moving** or **class weights** (Section 6).
- A sensible experimental design compares Multinomial Naive Bayes and Logistic Regression on the same stratified split with the same features, which is what Part B below does.

---

## References

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: new collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11)*, 259–262. https://doi.org/10.1145/2034691.2034742

Almeida, T. A., Gómez Hidalgo, J. M., & Silva, T. P. (2013). Towards SMS spam filtering: Results under a new dataset. *International Journal of Information Security Science, 2*(1), 1–18.

Barz, B., & Denzler, J. (2020). Do we train on test data? Purging CIFAR of near-duplicates. *Journal of Imaging, 6*(6), 41.

Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research, 11*, 2079–2107.

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357.

Cormack, G. V., Gómez Hidalgo, J. M., & Puertas Sánz, E. (2007). Spam filtering for short messages. *Proceedings of the 16th ACM Conference on Information and Knowledge Management (CIKM '07)*, 313–320.

Domingos, P., & Pazzani, M. (1997). On the optimality of the simple Bayesian classifier under zero-one loss. *Machine Learning, 29*(2–3), 103–130.

Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI)*, 973–978.

Gómez Hidalgo, J. M., Almeida, T. A., & Yamakami, A. (2012). On the validity of a new SMS spam collection. *Proceedings of the 11th International Conference on Machine Learning and Applications (ICMLA)*.

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.

He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284.

Japkowicz, N., & Stephen, S. (2002). The class imbalance problem: A systematic study. *Intelligent Data Analysis, 6*(5), 429–449.

Joachims, T. (1998). Text categorization with support vector machines: Learning with many relevant features. *Proceedings of ECML-98*, 137–142.

Jurafsky, D., & Martin, J. H. (2024). *Speech and Language Processing* (3rd ed. draft), chapters on Naive Bayes, text classification and Logistic Regression. https://web.stanford.edu/~jurafsky/slp3/

Kaufman, S., Rosset, S., & Perlich, C. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 15.

Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2022). Deduplicating training data makes language models better. *Proceedings of ACL 2022*, 8424–8445.

Lones, M. A. (2021). How to avoid machine learning pitfalls: A guide for academic researchers. *arXiv:2108.02497*.

Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. (Chapters 13–15.) https://nlp.stanford.edu/IR-book/

McCallum, A., & Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*, 41–48.

Ng, A. Y., & Jordan, M. I. (2001). On discriminative vs. generative classifiers: A comparison of logistic regression and naive Bayes. *Advances in Neural Information Processing Systems 14*.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. (Documentation: https://scikit-learn.org)

Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). Tackling the poor assumptions of Naive Bayes text classifiers. *Proceedings of ICML 2003*, 616–623.

Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of KDD 2016*, 1135–1144.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432.

Sebastiani, F. (2002). Machine learning in automated text categorization. *ACM Computing Surveys, 34*(1), 1–47.

Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management, 45*(4), 427–437.

Tsoumakas, G., & Katakis, I. (2007). Multi-label classification: An overview. *International Journal of Data Warehousing and Mining, 3*(3), 1–13.

UCI Machine Learning Repository. (n.d.). SMS Spam Collection [Data set]. https://archive.ics.uci.edu/dataset/228/sms+spam+collection

---

# Part B: Practical Report

All numbers below come from my own run of `data_processing_practice.py` and `classification_practice.py` (stratified 80/20 split, `random_state=7`, 1,028 test messages of which 128 are spam).

## Model comparison table (task 4)

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|
| Model 1: Count + NB | 0.985 | 0.975 | 0.906 | 0.939 |
| Model 2: TF-IDF + NB | 0.956 | 1.000 | 0.648 | 0.787 |
| Model 3: TF-IDF + Logistic | 0.965 | 0.989 | 0.727 | 0.838 |
| Model 4: Balanced Logistic | 0.981 | 0.915 | 0.930 | 0.922 |
| Model 5: Stopwords + Balanced | 0.979 | 0.914 | 0.914 | 0.914 |

## Hand calculation for Model 4 (task 6)

Confusion matrix for Model 4 (rows = actual, columns = predicted, order ham, spam):

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | TN = 889 | FP = 11 |
| **Actual spam** | FN = 9 | TP = 119 |

- Precision = TP / (TP + FP) = 119 / (119 + 11) = 119 / 130 = **0.9154**
- Recall = TP / (TP + FN) = 119 / (119 + 9) = 119 / 128 = **0.9297**
- F1 = 2 × P × R / (P + R) = 2 × 0.9154 × 0.9297 / (0.9154 + 0.9297) = **0.9225**
- Check: F1 = 2TP / (2TP + FP + FN) = 238 / 258 = 0.9225
- Accuracy = (TN + TP) / total = (889 + 119) / 1028 = 0.9805

These match the sklearn values (0.9154, 0.9297, 0.9225).

## Short answers

*Tasks are numbered 1 to 10 in the order the script prints them: 1 dataset, 2 split, 3 models, 4 comparison, 5 confusion matrices, 6 hand calculation, 7 Model 3 vs 4, 8 feature weights, 9 error analysis, 10 new messages.*

**1. Dataset.** The clean file has 5,140 rows and two columns (`label`, `text`), with no missing text and no duplicates. It has 4,498 ham and 642 spam messages, so spam is only 12.49% of the data (about 1 spam per 7 ham). This is imbalanced, so a model that always says "ham" would already score about 87.5% accuracy. The cleaning script reported 5,137 rows (4,495 ham), so the 3-row difference probably comes from the three raw rows labelled `"ham."`, which the script drops because its label filter does not strip the full stop.

**2. Train/test split.** I split 80/20 with `stratify=y`, giving 4,112 training and 1,028 test rows. Spam is 12.5% of the training set and 12.45% of the test set, so stratification kept the proportions almost identical. Duplicates were removed in the cleaning step before splitting, so the same message cannot appear in both sets. The test set has only 128 spam messages, so each missed spam changes spam recall by about 0.8 percentage points.

**3. The five models.** Models 1 and 2 use Multinomial NB with raw counts and TF-IDF; Models 3 to 5 use Logistic Regression with TF-IDF, then add `class_weight="balanced"`, then also remove English stop words. The reports show that all models have ham precision and recall around 0.95 to 1.00, so the differences are all in the spam class. Models 2 and 3 are very precise (1.00 and 0.99) but miss many spam messages (recall 0.65 and 0.73).

**4. Comparison.** Accuracy only ranges from 0.956 to 0.985, but spam recall ranges from 0.648 to 0.930, so accuracy hides the real differences between models. Model 1 has the best accuracy and spam F1 (0.939), and Model 4 has the best spam recall (0.930). Model 2 has perfect precision but the lowest F1 (0.787). Balancing the weights in Model 4 improved F1 from 0.838 to 0.922 compared with Model 3.

**5. Confusion matrices.** Model 3 has TN = 899, FP = 1, FN = 35, TP = 93, and Model 4 has TN = 889, FP = 11, FN = 9, TP = 119. Model 3 almost never blocks a real message but lets 35 of the 128 spam messages through. Model 4 makes 20 errors in total compared with 36 for Model 3, and the two models make very different kinds of errors.

**6. Hand calculation.** For Model 4, precision is 119/130 = 0.9154, recall is 119/128 = 0.9297 and F1 is 0.9225, matching sklearn exactly. Precision answers "when it says spam, how often is it right", and recall answers "how much of the real spam does it catch". The full working is in the section above.

**7. Model 3 vs Model 4.** Class weighting caught 26 more spam messages (missed spam fell from 35 to 9) but caused 10 more false alarms (from 1 to 11). That is roughly 2.6 extra spam caught for every extra legitimate message flagged. Whether this is a good trade depends on how bad a false alarm is compared with a missed spam.

**8. Feature weights (Model 4).** The strongest spam words are `call` (4.98), `txt` (4.79), `text`, `uk`, `reply`, `www`, `free`, `stop`, `150p` and `claim`. The strongest ham words are everyday conversational words such as `me` (-2.97), `my`, `ok`, `that`, `it`, `am`, `come`, `can`, `but` and `da`. A positive weight raises the log-odds of spam and a negative weight lowers it, so the model learned the typical marketing vocabulary (calls to action, prices, URLs) and the personal tone of normal chat. `uk` is a warning sign, because the model may partly be using where the spam was collected rather than what spam is.

**9. Error analysis.** The five missed spam messages (a football score alert, a garbled ringtone link, a movie quiz, a complaint-style message in capitals and a ringtone notice) mostly avoid the usual trigger words or look like normal information. The five false alarms include a bank balance notification, a message containing "call" and "Call", and an unusual technical sentence, so ham that contains spam-like words or looks different from the training chat gets flagged. These are only the first five errors of each type (`head(5)`), so they illustrate patterns but do not prove them.

**10. New messages.** All five of my own test messages were classified correctly: the three spam messages got spam probabilities of 0.973, 0.906 and 0.947, and the two ham messages got 0.070 and 0.157. This is encouraging, but these messages were written by me with obvious trigger words ("free", "claim", "call now"), so they are easy cases. Five messages are far too few to say anything about real performance, which is better judged on the 1,028-message test set.

## Which model for a phone spam filter?

I would choose **Model 1 (Count + Naive Bayes)**. It had the best accuracy (0.985) and the best spam F1 (0.939), and its metrics imply only about 3 false alarms and 12 missed spam messages on the test set (derived from precision 0.975 and recall 0.906 with 128 spam messages), compared with 11 false alarms and 9 missed spam for Model 4. Model 3 had the fewest false alarms (1) but let through 35 spam messages, so a user would still see a lot of spam. For a phone I think a **false alarm is the worse mistake**: a real message sent to the spam folder (a friend, a delivery code, or a bank alert like the one Model 4 wrongly flagged in my error analysis) can cause real harm and the user may never notice it, whereas a missed spam is only an annoyance the user can delete. That is why I prefer Model 1's higher precision over Model 4's slightly higher recall. The main caveat is that with only 128 spam messages in the test set, a difference of two or three messages between Models 1 and 4 could be luck, so before deploying I would confirm the choice with cross-validation and could tune the decision threshold to push false alarms even lower.
