# Assignment 6 – Sentiment Analysis

**Author:** ⟨your name⟩ | **GitHub:** ⟨your username⟩

---

# Part A – Research

## 1. Sentiment analysis and its three levels

**Sentiment analysis** (opinion mining) is the computational study of people's opinions, attitudes and emotions toward products, services, events or topics expressed in text [4].

| Level | What it decides | Example |
|---|---|---|
| Document | Overall opinion of a whole text | A full hotel review "We loved our stay…" → positive |
| Sentence | Opinion (or none) of each sentence | "The battery life is awful." → negative; "The phone launches Friday." → neutral |
| Aspect-based | Opinion about each aspect of an entity | "Great location, poor breakfast" → location +, breakfast − |

## 2. Classification vs. regression

Classification predicts a category (positive/negative); every wrong class is equally wrong. Regression predicts a number, so error size matters (9 vs 10 is small, 4 vs 10 is large). Predict a **class** when the next action is a yes/no decision; predict a **number** when the degree matters (ranking, tracking satisfaction). **Ordinal** targets such as stars have an order but unequal gaps, so they can be treated as classes (ignores order), as numbers (assumes equal gaps, may go out of range, so clip) or with ordinal methods [5].

## 3. Linear Regression with TF-IDF and overfitting

TF-IDF gives each word a weight that is high when it is frequent in a review but rare in the corpus [7]. Linear Regression predicts ŷ = b + Σ wⱼxⱼ and chooses weights that minimise the squared error on training data [2]. With bigrams the number of features p is as large as, or larger than, the number of reviews n; then the training data can be fitted perfectly, rare words get huge weights that memorise noise, training error is near 0, test error is high and predictions can fall outside the score range [2].

## 4. Regularization, Ridge and Lasso

Regularization adds a penalty on large weights: a little more bias for much less variance. **Ridge (L2)** minimises Σ(y−ŷ)² + α·Σw² [3]. `alpha` is the strength: 0 = ordinary regression (overfits), moderate = best balance, very large = weights near 0 and predictions near the mean (underfits). **Lasso (L1)** uses α·Σ|w| [2] and sets many weights exactly to 0 (feature selection), while Ridge only shrinks them and spreads weight over correlated words.

## 5. MAE, RMSE, R² and baselines

- MAE = (1/n)·Σ|y−ŷ| – average error in score points.
- RMSE = √((1/n)·Σ(y−ŷ)²) – squares errors, so large misses count more [1]. It is more useful when big errors are especially costly.
- R² = 1 − Σ(y−ŷ)² / Σ(y−ȳ)² – share of variance explained. **Negative R²** means the model is worse than always predicting the mean (typical of overfitting).

A **baseline** (always predict mean or median) shows the error you get for free; a model is useful only if it clearly beats it.

## 6. Challenges and negation

Main challenges: **negation** ("not clean"), **mixed opinions**, **sarcasm** ("Oh great, cold breakfast") and **domain differences** ("unpredictable" is good for a film, bad for steering) [4]. **Negation marking** adds a prefix NOT_ to every word after a negation word until the next punctuation mark, so NOT_clean becomes a separate feature [6]. Limitation: the scope rule is a guess ("not only … but also") and it misses implicit negation ("couldn't fault anything").

## 7. Case study: Pang & Lee (2005) [5]

- **Task:** predict the star rating of a movie review (three- and four-class versions).
- **Data:** four corpora of movie reviews, 1,770, 902, 1,307 and 1,027 reviews, each written by one author.
- **Models:** multi-class SVM, SVM regression, and a *metric labeling* meta-algorithm that makes similar reviews get similar labels.
- **Result:** with a similarity measure designed for the task, metric labeling gave significant improvements over both the multi-class and regression SVMs, so using the order and similarity of ratings helps.

## References

1. Chai, T., & Draxler, R. R. (2014). RMSE or MAE? – Arguments against avoiding RMSE in the literature. *Geoscientific Model Development, 7*, 1247–1250. https://doi.org/10.5194/gmd-7-1247-2014
2. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-84858-7
3. Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634
4. Liu, B. (2012). *Sentiment Analysis and Opinion Mining.* Morgan & Claypool. https://doi.org/10.2200/S00416ED1V01Y201204HLT016
5. Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales. *ACL 2005*, 115–124. https://aclanthology.org/P05-1015/
6. Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *EMNLP 2002*, 79–86. https://aclanthology.org/W02-1011/
7. Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523. https://doi.org/10.1016/0306-4573(88)90021-0

---

# Part B – Practical

> Run both scripts, then replace every ⟨ ⟩ with numbers from **your own** `output.txt`.

## Comparison table (Task 5)

| Model | Train MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Baseline mean | – | ⟨ ⟩ | ⟨ ⟩ | ≈ 0 |
| Baseline median | – | ⟨ ⟩ | ⟨ ⟩ | – |
| 1) Linear Regression | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| 2) Ridge α=0.1 | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| 3) Ridge α=1 | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| 4) Ridge α=10 | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |
| 5) Ridge α=1, no stopwords | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |

## Hand calculation (Task 6, model 3, first 5 test reviews)

| # | True | Predicted | Error | \|Error\| | Error² |
|---|---|---|---|---|---|
| 1–5 | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ | ⟨ ⟩ |

MAE = (⟨sum of |errors|⟩) / 5 = **⟨ ⟩**; RMSE = √(⟨sum of errors²⟩ / 5) = **⟨ ⟩**. Both match scikit-learn (`Match: True`).

## Short answers

**1 Explore.** ⟨rows⟩ rows; missing values only in ⟨columns⟩; ⟨n⟩ "No Positive" and ⟨n⟩ "No Negative" placeholders; ⟨n⟩ different scores, mean ⟨ ⟩ (skewed high).

**2 Clean and split.** Rows after each step: ⟨…⟩ → ⟨…⟩ → ⟨final⟩. Train ⟨n⟩ (mean ⟨ ⟩), test ⟨n⟩ (mean ⟨ ⟩). No `stratify` because the target is a number, not classes.

**3 Baselines.** Mean: MAE ⟨ ⟩, RMSE ⟨ ⟩; median: MAE ⟨ ⟩, RMSE ⟨ ⟩. The median has the lower MAE because the median minimises absolute error (the mean minimises squared error).

**4 Pipelines.** Results are in the table above and in `output.txt`.

**5 Comparison.** Linear Regression overfits most (train MAE ⟨ ⟩ vs test ⟨ ⟩, R² ⟨ ⟩). As alpha grows, train MAE ⟨rises⟩ and the gap ⟨shrinks⟩. Choosing alpha on the test set leaks test information; use a validation set or cross-validation on the training data.

**6 By hand.** MAE ⟨ ⟩ and RMSE ⟨ ⟩, equal to scikit-learn; RMSE is larger because squaring emphasises the biggest error.

**7 Clipping.** Raw predictions range ⟨min⟩ to ⟨max⟩. Clipped: MAE ⟨ ⟩, RMSE ⟨ ⟩, R² ⟨ ⟩; ⟨ ⟩ % within 1 point. Clipping never hurts, because true scores are always inside 2.5–10.

**8 Negation.** Model 3 MAE ⟨ ⟩ vs model 5 ⟨ ⟩. For my three reviews model 3 gives ⟨ ⟩ and model 5 gives ⟨ ⟩. `stop_words="english"` removes "not", "no", "nothing", so "not good" becomes "good".

**9 Learned words.** Most negative: ⟨…⟩; most positive: ⟨…⟩. Surprising word "⟨word⟩" (weight ⟨ ⟩): in the reviews it appears in ⟨phrase⟩, so the weight reflects context, not the dictionary meaning.

**10 Error analysis.** Low score bands are predicted too high and high bands slightly too low (pull towards the mean). Overestimates: ⟨pattern⟩. Underestimates: ⟨pattern⟩. Text and score do not always agree.

**11 New reviews.** Predictions: ⟨p1⟩, ⟨p2⟩ (positive), ⟨n1⟩, ⟨n2⟩ (negative), ⟨mixed⟩. Surprising: ⟨which and why⟩.

## Should a hotel use model 3 to find unhappy guests?

⟨Write in your own words.⟩ Model 3 beats the baseline (test MAE ⟨ ⟩ vs ⟨ ⟩, R² ⟨ ⟩), but an MAE of about 0.9 is large when most scores are between ⟨ ⟩ and ⟨ ⟩, and my Task 10 output shows low-score guests are predicted ⟨too high⟩ (band ⟨ ⟩ → ⟨ ⟩). Overestimating is worse: an unhappy guest predicted as happy is missed, while an extra false alarm only costs a quick check. I would not use model 3 alone; I would use it to rank reviews for staff to read, or train a dedicated "unhappy" classifier and judge it by recall.

---

**Submitted files:** `answers.md`, `data_processing_practice.py`, `regression_practice.py`, `output.txt`
