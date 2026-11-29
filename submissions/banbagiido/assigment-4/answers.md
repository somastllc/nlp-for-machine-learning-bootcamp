# Assignment 4 – Classical Classification

# Part A – Research

## 1. Supervised text classification

Supervised text classification means learning a rule that assigns a label to a text, using training examples whose labels are already known. The model reads many labelled documents, finds which words and word patterns go with which label, and then applies that knowledge to new documents [1][2]. A typical workflow has three stages: convert the text to numeric features (word counts or TF-IDF), fit a classifier on those features, and evaluate it on documents it has not seen.

| Type | Definition | Example |
|---|---|---|
| Binary | Two classes; each text receives exactly one. | An SMS is spam or ham. |
| Multiclass | Three or more classes; each text receives exactly one. | A news article is placed in sports, politics, business or technology. |
| Multilabel | Several labels; each text can receive none, one or many. | A programming question tagged `python`, `pandas` and `dataframe` at once. |

The key difference is that classes in binary and multiclass problems exclude each other, while multilabel labels are independent yes/no decisions, which are often implemented as one binary classifier per label [2].

## 2. Train/test split, stratification, duplicates and the test set

A model fitted on some data will usually score better on that data than on new data, because it can memorise details of the training examples. To estimate real performance, the labelled data is divided into a training set, used to fit the model, and a test set, used to measure it [3]. In scikit-learn this is done with `train_test_split`, and `test_size=0.2` reserves 20% of the rows for testing [4].

Stratification keeps the class proportions the same in both parts. With plain random sampling, a rare class can end up over- or under-represented in the test set by chance. Passing `stratify=y` to `train_test_split` prevents this [4]. For a dataset with about 13% spam, both parts keep roughly 13% spam.

Duplicates must be removed before splitting. If an identical message lands in both the training and the test set, the model is tested on something it has already seen, so the score is inflated. This is a form of data leakage. Removing duplicates first guarantees that each test message is new to the model.

The test set must not influence model choices. If several models, features or settings are compared on the test set and the best one is kept, the test score becomes an optimistic estimate, because the choice itself was fitted to that sample [3][5]. Model selection should use cross-validation or a validation set taken from the training data, and the test set is used once at the end.

## 3. Multinomial Naive Bayes

Naive Bayes classifies a document *d* by choosing the class *c* with the highest posterior probability. From Bayes' rule, and dropping the denominator that is the same for all classes [1][6]:

$$\hat{c} = \arg\max_c \; P(c)\prod_{i=1}^{n} P(w_i \mid c)$$

Here *P(c)* is the prior, the fraction of training documents in class *c*, and *P(w | c)* is the probability of word *w* in class *c*. In the multinomial model it is estimated from word counts with add-α smoothing:

$$P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{\sum_{w'} \text{count}(w', c) + \alpha |V|}$$

Smoothing prevents a word that never occurred in a class from setting the whole product to zero. In practice the logarithms of the probabilities are added to avoid numerical underflow [1].

The naive assumption is that, given the class, words are conditionally independent and their order does not matter. This is clearly false: "free" and "prize" occur together far more often than chance in spam. The model still works for text for several reasons. Classification only needs the correct class to receive the highest score, not accurate probabilities, and Domingos and Pazzani showed that the classifier can be optimal under zero-one loss even when the independence assumption is strongly violated [7]. Text also has many features and little data for each, so a model with few parameters has low variance, and Naive Bayes can reach its best accuracy with fewer training examples than logistic regression [8]. Its main weakness is that the probabilities it outputs are often too extreme, so they should not be read as calibrated confidence [9].

## 4. Logistic Regression

Logistic regression is a discriminative linear model: it models *P(class | text)* directly. Each document is a feature vector **x** (for example TF-IDF values), and the model learns a weight *w_j* for every feature and a bias *b*. It computes a score and turns it into a probability with the sigmoid function [1]:

$$z = \mathbf{w}\cdot\mathbf{x} + b, \qquad P(\text{spam}\mid \mathbf{x}) = \frac{1}{1 + e^{-z}}$$

With the default threshold, a message is labelled spam when this probability is at least 0.5, which is the same as *z ≥ 0*. The weights are found by minimising the log-loss, normally with L2 regularisation to limit overfitting [1].

The sign and size of a weight show how a feature affects the decision. A positive weight raises the log-odds of spam, a negative weight lowers them, and a weight near zero means the word adds little. Increasing a feature by one unit multiplies the odds of spam by *e^(w_j)* when the other features are fixed [1].

To inspect what the model learned, each weight is matched to its word through the vectorizer vocabulary, then sorted. The largest positive and most negative weights show which words the model relies on. This helps to check that the model uses sensible signals such as "prize" or "claim" and not accidental patterns in the dataset [10]. A limitation is that correlated words share weight, so a small weight does not always mean that a word is unimportant.

## 5. Precision, recall, F1 and accuracy

With spam as the positive class, the confusion matrix contains four counts [11]:

| | Predicted ham | Predicted spam |
|---|---|---|
| Actual ham | TN | FP (false alarm) |
| Actual spam | FN (missed spam) | TP |

$$\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\quad \text{Precision}=\frac{TP}{TP+FP},\quad \text{Recall}=\frac{TP}{TP+FN},\quad F_1=\frac{2PR}{P+R}$$

Precision answers how many of the messages flagged as spam really are spam. Recall answers how much of the real spam was caught. F1 is the harmonic mean of the two, so it is low when either one is low.

Accuracy can mislead on imbalanced data. If 87% of messages are ham, a model that always predicts ham reaches 87% accuracy and catches no spam at all. The majority class dominates the count, so accuracy hides failure on the minority class, which is usually the class that matters [11][12]. Per-class precision, recall and F1 give a more honest view.

## 6. Handling class imbalance

| Method | What it does | Trade-off |
|---|---|---|
| Class weights | Errors on the minority class cost more in the loss. In scikit-learn, `class_weight="balanced"` uses *n_samples / (n_classes × class_count)* [17]. | Usually raises minority recall and lowers precision, since the model accepts more false alarms. The data is unchanged. |
| Oversampling (random, SMOTE) | Duplicates or synthesises minority examples [13]. | Can improve minority recall, but random duplication risks overfitting and synthetic text examples are hard to make realistic. |
| Undersampling | Removes majority-class examples [12]. | Balances the classes cheaply but discards information. |
| Decision threshold | Predicts spam when *P(spam) ≥ t* for a chosen *t* instead of 0.5. | Lowering *t* trades precision for recall and raising it does the reverse. The model is unchanged, and the probabilities should be reasonably calibrated [14]. |

All of these methods move the balance between false positives and false negatives. None removes the underlying difficulty, so the right choice depends on which error is more costly in the application [14].

## 7. Case study: SMS spam filtering

The study is Almeida, Gómez Hidalgo and Yamakami (2011), published at the ACM Symposium on Document Engineering [15].

- **Data.** The authors released the SMS Spam Collection, which they describe as a real, public and non-encoded collection and the largest of its kind known to them at that time. It contains 5,574 English messages, 4,827 ham (86.6%) and 747 spam (13.4%). The messages come from a UK forum where users report spam (425 spam messages), the NUS SMS Corpus, volunteer contributions and an earlier SMS spam corpus [16].
- **Task.** The paper notes that SMS messages are short, so content-based filters can lose accuracy, and that public SMS datasets for comparing classifiers were scarce [15].
- **Models and result.** Several established machine learning methods were compared, and the support vector machine outperformed the others, so the authors propose it as a baseline for later work [15].
- **Limitation of this summary.** The paper's exact feature settings, the list of all compared models and its numeric scores were not checked here, so they are not reported.

## References

[1] D. Jurafsky and J. H. Martin, *Speech and Language Processing*, 3rd ed. draft, ch. 4–5. https://web.stanford.edu/~jurafsky/slp3/

[2] F. Sebastiani, "Machine learning in automated text categorization," *ACM Computing Surveys*, 34(1), 1–47, 2002. https://doi.org/10.1145/505282.505283

[3] T. Hastie, R. Tibshirani and J. Friedman, *The Elements of Statistical Learning*, 2nd ed., Springer, 2009. https://doi.org/10.1007/978-0-387-84858-7

[4] scikit-learn developers, `sklearn.model_selection.train_test_split`. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html

[5] S. Raschka, "Model evaluation, model selection, and algorithm selection in machine learning," arXiv:1811.12808, 2018. https://arxiv.org/abs/1811.12808

[6] C. D. Manning, P. Raghavan and H. Schütze, *Introduction to Information Retrieval*, ch. 13, Cambridge University Press, 2008. https://nlp.stanford.edu/IR-book/

[7] P. Domingos and M. Pazzani, "On the optimality of the simple Bayesian classifier under zero-one loss," *Machine Learning*, 29, 103–130, 1997. https://doi.org/10.1023/A:1007413511361

[8] A. Y. Ng and M. I. Jordan, "On discriminative vs. generative classifiers: a comparison of logistic regression and naive Bayes," *NIPS 14*, 2001. https://ai.stanford.edu/~ang/papers/nips01-discriminativegenerative.pdf

[9] J. D. M. Rennie, L. Shih, J. Teevan and D. R. Karger, "Tackling the poor assumptions of naive Bayes text classifiers," *ICML 2003*, 616–623. https://web.stanford.edu/class/cs276/handouts/rennie.icml03.pdf

[10] M. T. Ribeiro, S. Singh and C. Guestrin, "Why should I trust you?: Explaining the predictions of any classifier," *KDD 2016*. https://arxiv.org/abs/1602.04938

[11] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLoS ONE*, 10(3), e0118432, 2015. https://doi.org/10.1371/journal.pone.0118432

[12] H. He and E. A. Garcia, "Learning from imbalanced data," *IEEE Trans. Knowledge and Data Engineering*, 21(9), 1263–1284, 2009. https://doi.org/10.1109/TKDE.2008.239

[13] N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *JAIR*, 16, 321–357, 2002. https://doi.org/10.1613/jair.953

[14] C. Elkan, "The foundations of cost-sensitive learning," *IJCAI 2001*, 973–978. https://ijcai.org/proceedings/2001/133

[15] T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the study of SMS spam filtering: new collection and results," *DocEng '11*, 259–262, 2011. https://doi.org/10.1145/2034691.2034742

[16] T. A. Almeida and J. M. Gómez Hidalgo, SMS Spam Collection, UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/228/sms+spam+collection

[17] scikit-learn developers, `sklearn.linear_model.LogisticRegression`. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

---

# Part B – Practical

The experimental results of Part B depend on the output of the two scripts on `dataset/sms_spam.csv`. That dataset was not available when this report was written, so no results are reported below and none were estimated. This section lists what must be filled from `output.txt`.

<<<<<<< HEAD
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

=======
| Item | Source in output.txt |
|---|---|
| Comparison table (accuracy, spam precision, recall, F1 for models 1–5) | Section 4 |
| Hand calculation for model 4 | Section 6 |
| Short answers for Tasks 1–10 | Sections 1–10 |
| Final model recommendation | Sections 4, 5 and 7 |
>>>>>>> b31a6a0 (Fix answers and practice files)
