# Assignment 6 – Sentiment Analysis

# Part A – Research

## 1. What is sentiment analysis?

Sentiment analysis (also called opinion mining) is the computational study of people's opinions, evaluations, attitudes and emotions towards entities such as products, services, events or topics, as expressed in text (Liu, 2012; Pang & Lee, 2008). Its output ranges from a simple polarity label (positive/negative/neutral) to a numeric score or a structured record of *who* feels *what* about *which aspect*. Work is usually organised by the **granularity** of the unit that receives a sentiment:

| Level | Unit analysed | Question answered | Real-life example |
|---|---|---|---|
| Document-level | A whole review/article | Is the overall opinion positive or negative? | A shop classifies each full Amazon product review as "thumbs up" or "thumbs down" to compute an average rating. |
| Sentence-level | One sentence | Is this sentence subjective? If so, what polarity? | A news-monitoring tool scores every sentence of a tweet thread about a new phone ("The battery lasts two days" → positive; "It was released in March" → objective/neutral). |
| Aspect-based | An opinion target (aspect) and the opinion about it | Which aspects are mentioned and how does the author feel about each? | The review "The location was perfect but the breakfast was cold and the staff were slow" is turned into *location: positive, breakfast: negative, staff: negative*, so a hotel knows what to fix. |

Document-level analysis assumes one opinion holder and one target per document, which is often false for long reviews; sentence-level analysis removes that assumption but still cannot say *what* the opinion is about; aspect-based analysis is the most informative but needs aspect extraction as well as polarity (Liu, 2012).

## 2. Classification vs regression; ordinal targets

**Classification** predicts a *discrete label* from a finite set (e.g. positive / neutral / negative). **Regression** predicts a *number* on a continuous scale (e.g. 7.4 out of 10). Classification errors are right/wrong (or are counted per class), while regression errors have a size, which is measured with metrics such as MAE and RMSE.

*When to predict a class:* when the downstream decision is categorical and the intensity does not matter – routing a message to a "complaint" queue, filtering abusive content, or producing a positive/negative share for a dashboard. *When to predict a number:* when magnitude matters – ranking hotels by predicted satisfaction, averaging opinions over time, or filling in missing ratings – or when the label set is so fine-grained (here 36 distinct score values) that treating every value as its own class would leave very few examples per class.

**Ordinal targets** such as 1–5 stars are in between: the categories are ordered, but the distance between them is not necessarily equal (the step from 4 to 5 stars may mean something different from the step from 1 to 2). Pang & Lee (2005) point out that "three stars" is intuitively closer to "four stars" than to "one star", which an ordinary multi-class classifier ignores because it treats all wrong labels as equally wrong. There are three main options:

1. *Multi-class classification* – ignores the order, but makes no assumption about spacing and can output class probabilities.
2. *Regression, then rounding or thresholding* – respects "closeness" and works well with limited data, but assumes roughly equal spacing and can predict values outside the scale (e.g. 11.4 on a 10-point scale).
3. *Ordinal regression* (McCullagh, 1980; Herbrich et al., 2000), which models only the ordering – the principled middle route, mentioned by Pang & Lee as future work.

In Pang & Lee's experiments neither of the first two always wins: regression did better with four classes and one-vs-all classification did better with three, so the choice is empirical.

## 3. How Linear Regression predicts a number from TF-IDF – and why it overfits

**TF-IDF.** Each review becomes a vector with one entry per vocabulary term (here unigrams and bigrams). The entry is `tf(t, d) × idf(t)`: the term frequency in the document multiplied by an inverse document frequency that down-weights terms appearing in many documents. In scikit-learn, `idf(t) = ln((1 + n) / (1 + df(t))) + 1`, and each row is then L2-normalised (scikit-learn documentation). Rare, specific terms therefore receive larger values than ubiquitous ones.

**Linear Regression.** With feature vector **x** for a review, the model predicts

ŷ = b + w₁x₁ + w₂x₂ + … + w_p x_p,

so every word (or bigram) has a weight that says how many score points it adds or subtracts when it is present. The weights are chosen by ordinary least squares, i.e. by minimising the sum of squared training errors Σ(yᵢ − ŷᵢ)² (Hastie, Tibshirani & Friedman, 2009).

**Why it overfits when p > n.** If there are more features than training examples, the linear system has more unknowns than equations: infinitely many weight vectors fit the training data *exactly*. Text makes this worse because each review contains n-grams that appear in almost no other review, so the model can "explain" each training score by assigning a private weight to such rare words, which is memorisation of noise, not a learnable rule. Training error then reaches almost zero while errors on unseen reviews are large, because the weights are huge, arbitrary, and mostly irrelevant for new text. (scikit-learn's `LinearRegression` picks the minimum-norm exact solution in this situation, which does not prevent the problem.) My own run shows this: 61,300 features for 23,704 training reviews gave a training MAE of 0.039 but a test MAE of 1.772 and a test R² of −0.87 (see Part B).

## 4. Regularization, Ridge (L2) and Lasso (L1)

**Regularization** adds a penalty on the size of the weights to the training loss, so the model must trade off fitting the training data against keeping the weights small. This deliberately introduces a little bias in exchange for a large reduction in variance, which usually lowers error on new data (Hastie et al., 2009).

**Ridge regression** (Hoerl & Kennard, 1970) minimises

Σ(yᵢ − ŷᵢ)² + α Σ wⱼ².

The L2 penalty shrinks every weight smoothly towards zero, but rarely to exactly zero. The solution (XᵀX + αI)⁻¹Xᵀy exists and is unique for every α > 0 even when p > n, which is what makes Ridge usable for TF-IDF. **α controls the strength of the penalty**: α → 0 recovers ordinary least squares (high variance, overfitting); a very large α pushes all weights to zero so the model predicts roughly the training mean (underfitting). The intercept is not penalised.

**Lasso** (Tibshirani, 1996) uses an L1 penalty, α Σ|wⱼ|. Because of the geometry of the L1 ball (it has corners on the axes), many weights become *exactly* zero, so Lasso does feature selection and produces sparse, easily inspected models.

| | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | α Σ wⱼ² | α Σ \|wⱼ\| |
| Effect on weights | Shrinks all, rarely exactly 0 | Many exactly 0 (sparse) |
| Correlated features (e.g. "great", "wonderful") | Spreads weight among them | Tends to keep one, drops the rest (unstable) |
| Solution | Closed form | Needs iterative solver (coordinate descent) |
| Typical use in text | Dense predictive models where many words each contribute a little | Interpretable models / aggressive vocabulary pruning |

Note that α is not comparable across the two in scikit-learn (Lasso's loss is scaled by 1/(2n), Ridge's is not). Elastic Net combines both penalties.

## 5. MAE, RMSE and R²

For true values yᵢ, predictions ŷᵢ and n test examples:

- **MAE** = (1/n) Σ |yᵢ − ŷᵢ| – the average size of the error, in score points.
- **RMSE** = √[(1/n) Σ (yᵢ − ŷᵢ)²] – the square root of the mean squared error, also in score points.
- **R²** = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)² – the share of variance explained relative to always predicting the mean ȳ.

**MAE vs RMSE.** RMSE is by definition never smaller than MAE; the gap grows with the variability of the error sizes (Chai & Draxler, 2014). Because errors are squared, RMSE gives large errors much more weight, so it is more useful when a few big mistakes are far worse than many small ones (e.g. predicting a furious guest as delighted), and when errors are roughly Gaussian, in which case RMSE is the natural summary (Chai & Draxler, 2014). MAE is easier to explain ("on average we are off by 0.9 points") and is robust to outliers. Hodson (2022) argues that neither is inherently better: RMSE is optimal for normally distributed errors and MAE for Laplacian errors, so reporting both is sensible.

**Negative R².** R² = 0 means the model is exactly as good as predicting the mean; R² < 0 means it is *worse* than that trivial constant prediction, as happened to unregularised Linear Regression in Part B (R² = −0.87). (On a test set R² is computed against the *test* mean.)

**Why a baseline?** An error number has no meaning without a reference: an MAE of 0.9 on a 2.5–10 scale could be excellent or useless. A trivial baseline (training mean or median) sets the minimum that any model must beat and shows whether the text actually carries information. In my data the mean baseline has MAE 1.32, so MAE 0.91 is a real, but not huge, improvement.

## 6. Main challenges and one method for negation

- **Negation.** "The breakfast was *not* good" has the opposite polarity of "good". A bag-of-words model that counts "good" gets this wrong unless it also sees "not" in context.
- **Mixed opinions.** "Great location, terrible room" contains positive and negative opinions at once; a single document label or score cannot capture it, which motivates aspect-based analysis.
- **Sarcasm and irony.** "Oh great, another night without hot water" uses positive words for a negative meaning; detection requires context, world knowledge or tone, which word counts lack.
- **Domain differences.** Words change polarity between domains: "unpredictable" is praise for a film plot but criticism for a car's steering (Pang & Lee, 2008), and "small" is negative for a hotel room but positive for a phone. A model trained on one domain transfers poorly to another.

**Method for handling negation – negation tagging.** Das & Chen (2001), followed by Pang, Lee & Vaithyanathan (2002), mark every word that follows a negation word (not, no, never, n't…) with a prefix such as `NOT_`, up to the next punctuation mark; "not good" thus yields the feature `NOT_good`, which the classifier can learn is negative, separate from `good` (Wiegand et al., 2010). *Limitation:* the scope of negation is only guessed from punctuation, so it is often wrong: it may tag words that are not negated or miss ones that are (Wiegand et al. note that the scope cannot be modelled properly this way). It also cannot cope with non-negating uses of negation words ("not only … but also"), double negation ("not bad" ≈ mildly positive), or negation with intensity ("not terrible" is not "good"). Using bigrams, as in my models, captures only the immediate neighbour ("not good") and nothing at a distance ("was not at all as good as").

## 7. Case study – Pang & Lee (2005), "Seeing Stars"

**Task.** The *rating-inference problem*: predict an author's rating on a multi-point scale (stars) from a movie review's text rather than only positive/negative (Pang & Lee, 2005).

**Data.** Four corpora of English Internet movie reviews, each written by a single author (1,770, 902, 1,307 and 1,027 reviews), with explicit rating indicators and objective sentences removed automatically. Ratings were mapped to a 3-class task (negative / middling / positive) and a 4-class task (five categories whose small extreme class was folded into the neighbour). Using single-author corpora removes the problem that different critics use stars differently. A separate pilot study showed that humans reach 100% accuracy when two reviews differ by ≥3 "notches" but only 69% at one notch (e.g. half a star), which suggests how fine a scale can be predicted at all.

**Features / representations.** All models were built on SVMs (SVM-light). For the new method, the key "feature" is an item-similarity measure: the *positive-sentence percentage* (PSP) – the fraction of subjective sentences judged positive by a Naive Bayes classifier trained on 10,662 Rotten Tomatoes snippets – compared against the usual term-overlap cosine similarity. (The paper does not centre on a feature-engineering comparison, so I do not describe the word features further.)

**Models compared.** (1) Majority-class baseline; (2) one-vs-all SVM classification; (3) linear ε-insensitive SVM *regression*, whose output is rounded to classes with fixed thresholds; (4) *metric labeling* on top of each ("ova+PSP", "reg+PSP"), which adjusts predictions so that similar reviews get similar labels. Meta-parameters were picked by 9-fold cross-validation inside the training set; results are averages of 10-fold cross-validation accuracy, with paired t-tests (p < .05).

**Results.** All methods clearly beat the majority baseline. In the four-class task regression beat one-vs-all (significantly for two authors), while in the three-class task one-vs-all was significantly better for all four authors. Metric labeling with PSP gave the best accuracies overall, often significantly better than its base classifier, and never significantly hurt; in the four-class case reg+PSP and plain regression were roughly equivalent. Replacing PSP by term-overlap cosine often made results significantly worse, showing that the similarity measure must correlate with the label. In a supplementary mixed-author collection (5,394 reviews, 496 authors), the three-class accuracies were: baseline 52.4%, regression 61.4%, one-vs-all 65.4%, ova+PSP 66.3% (four-class: 38.8%, 51.9%, 53.8%, 54.6%). I took these figures from the paper's text; the per-author accuracies are only shown in a figure and I do not quote them.

**Relevance to this assignment.** The paper evaluates accuracy after discretising, not MAE/RMSE, but it supports the same ideas: ratings are ordinal, regression is a legitimate way to exploit that order, and human annotators themselves cannot separate adjacent ratings perfectly, so an error of about a point is partly irreducible.

## References

- Chai, T., & Draxler, R. R. (2014). Root mean square error (RMSE) or mean absolute error (MAE)? – Arguments against avoiding RMSE in the literature. *Geoscientific Model Development, 7*(3), 1247–1250. https://doi.org/10.5194/gmd-7-1247-2014
- Das, S., & Chen, M. (2001). Yahoo! for Amazon: Extracting market sentiment from stock message boards. *Proceedings of the Asia Pacific Finance Association Annual Conference.*
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. (Chapter 3, linear regression and shrinkage.)
- Herbrich, R., Graepel, T., & Obermayer, K. (2000). Large margin rank boundaries for ordinal regression. In *Advances in Large Margin Classifiers*. MIT Press.
- Hodson, T. O. (2022). Root-mean-square error (RMSE) or mean absolute error (MAE): When to use them or not. *Geoscientific Model Development, 15*, 5481–5487. https://doi.org/10.5194/gmd-15-5481-2022
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67.
- Liu, B. (2012). *Sentiment Analysis and Opinion Mining.* Morgan & Claypool.
- McCullagh, P. (1980). Regression models for ordinal data. *Journal of the Royal Statistical Society B, 42*(2), 109–142.
- Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales. *Proceedings of ACL 2005*, 115–124. https://aclanthology.org/P05-1015/
- Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135.
- Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *Proceedings of EMNLP*, 79–86.
- scikit-learn documentation: *TfidfVectorizer*, *Ridge*, *Lasso*, *LinearRegression*. https://scikit-learn.org
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society B, 58*(1), 267–288.
- Wiegand, M., Balahur, A., Roth, B., Klakow, D., & Montoyo, A. (2010). A survey on the role of negation in sentiment analysis. *Proceedings of the Workshop on Negation and Speculation in NLP*, 60–68. https://aclanthology.org/W10-3111/

---

# Part B – Practical

All numbers below come from `output.txt`, produced by `data_processing_practice.py` and `regression_practice.py` (split: `test_size=0.2, random_state=7`; every vectorizer `TfidfVectorizer(ngram_range=(1, 2), min_df=2)` unless stated).

## Task 5 – Comparison table (required deliverable)

| # | Model | Train MAE | Test MAE | Test RMSE | Test R² | Gap (test − train MAE) |
|---|---|---:|---:|---:|---:|---:|
| 1 | TF-IDF + LinearRegression | 0.0387 | 1.7724 | 2.2599 | −0.8744 | 1.7337 |
| 2 | TF-IDF + Ridge(α=0.1) | 0.2681 | 1.0080 | 1.3113 | 0.3689 | 0.7399 |
| 3 | TF-IDF + Ridge(α=1) | 0.6037 | **0.9097** | **1.1908** | **0.4795** | 0.3060 |
| 4 | TF-IDF + Ridge(α=10) | 0.8912 | 0.9616 | 1.2519 | 0.4248 | 0.0704 |
| 5 | TF-IDF (stop_words="english") + Ridge(α=1) | 0.6365 | 0.9392 | 1.2365 | 0.4388 | 0.3027 |

Baselines for reference: mean baseline MAE 1.3229 / RMSE 1.6510; median baseline MAE 1.2600 / RMSE 1.6982.

## Task 6 – Hand calculation (model 3, first five test reviews)

Error = prediction − true score.

| # | True | Prediction | Error | \|Error\| | Error² |
|---|---:|---:|---:|---:|---:|
| 1 | 7.90 | 8.7334 | +0.8334 | 0.8334 | 0.6945 |
| 2 | 9.20 | 8.1634 | −1.0366 | 1.0366 | 1.0746 |
| 3 | 7.10 | 6.2061 | −0.8939 | 0.8939 | 0.7990 |
| 4 | 10.00 | 9.6723 | −0.3277 | 0.3277 | 0.1074 |
| 5 | 10.00 | 8.2512 | −1.7488 | 1.7488 | 3.0585 |

- MAE = (0.8334 + 1.0366 + 0.8939 + 0.3277 + 1.7488) / 5 = 4.8404 / 5 = **0.9681**
- MSE = (0.6945 + 1.0746 + 0.7990 + 0.1074 + 3.0585) / 5 = 5.7340 / 5 = 1.1468; RMSE = √1.1468 = **1.0709**
- `mean_absolute_error` = 0.9681 and `root_mean_squared_error` = 1.0709 – identical to my hand calculation (the script prints `Matches: True`).

## Short answers to tasks 1–11

**1. Explore.** The raw file has 30,000 rows and no missing values, but 2,262 reviews contain the placeholder "No Positive" and 7,914 contain "No Negative". `Reviewer_Score` runs from 2.5 to 10 with **36 different values** and a **mean of 8.38** (median 8.8, std 1.65), so the distribution is skewed towards high scores.

**2. Clean and split.** Rows went 30,000 → 30,000 (placeholders blanked, joined, whitespace normalised) → 29,983 after removing 17 empty reviews → **29,631** after removing 352 duplicates. The split gave 23,704 training reviews (mean score 8.3637) and 5,927 test reviews (mean 8.4007). I do not use `stratify` because it needs discrete classes: the target is a number with 36 values, at least one of which occurs only once (a single example cannot be put in both sets), and stratifying would require inventing bins. It is also unnecessary here since a random split on ~30k rows already gives nearly identical means in both sets.

**3. Baselines.** The mean baseline (8.364) has MAE 1.3229 / RMSE 1.6510, the median baseline (8.80) has MAE 1.2600 / RMSE 1.6982. The median has the lower MAE because the median is the constant that minimises the sum of *absolute* errors, while the mean minimises *squared* errors (hence its lower RMSE); since scores are skewed (many 9–10s and a long tail of low scores) the median sits closer to where most reviews are.

**4–5. Five pipelines and comparison.** **Model 1 (plain Linear Regression) overfits most**: train MAE 0.039 against test MAE 1.772 (gap 1.73), and its test R² of −0.87 and MAE are worse than the mean baseline. As α grows the gap shrinks steadily: 0.74 (α=0.1) → 0.31 (α=1) → 0.07 (α=10). But a smaller gap is not the same as a better model: at α=10 the training MAE rises to 0.89, i.e. the model underfits, and the test MAE is worse (0.962) than at α=1 (0.910), which is the best. Choosing α by looking at the test set is a problem because the test score is then no longer an unbiased estimate of performance on new data (the test set has been used for model selection, so the reported number is optimistic). The proper way is to hold out a validation set from the training data or, better, use k-fold cross-validation on the training set (e.g. `RidgeCV` or `GridSearchCV`), pick α there, and evaluate on the test set once at the end.

**6. Metrics by hand.** For the first five test reviews the errors were +0.83, −1.04, −0.89, −0.33 and −1.75, giving MAE 0.9681 and RMSE 1.0709, exactly equal to scikit-learn's values (table above). RMSE exceeds MAE mainly because of review 5 (true 10, predicted 8.25), whose squared error (3.06) dominates the sum.

**7. Clipping.** Model 3's raw predictions ran from 1.67 to 11.39; 281 test predictions were above 10 and 1 below 2.5. After `np.clip(…, 2.5, 10)` MAE improved from 0.9097 to 0.8959, RMSE from 1.1908 to 1.1852, R² from 0.4795 to 0.4845, and the share within 1 point from 63.4% to 63.9%. Clipping helped, but only slightly, because true scores can never lie outside 2.5–10, so moving an impossible prediction onto the boundary can only reduce its error, and only about 5% of predictions were out of range.

**8. Negation.** Model 3 (keeps "not") predicts 6.93 for "the breakfast was not good" and 4.80 for "the staff were not friendly and the room was not clean", while model 5 predicts 8.66 and 8.76, which are *identical* to its predictions for the un-negated versions (8.66 and 8.76). `stop_words="english"` removes "not" (the script confirms it is on the list) together with "the", "was", "were", "and", so model 5 sees only "breakfast good". Model 3 keeps "not" (weight −4.84) and bigrams like "not good", so it can react to negation, but only by adding a negative amount, not by flipping the meaning: for the double negation "not bad … not uncomfortable" model 3 predicts 4.86, nearly the same as for "bad … uncomfortable" (5.68), i.e. it is wrong, and model 5 (5.77 for both) is equally blind to it.

**9. What the model learned.** The most negative weights are rude (−5.86), dirty (−5.55), terrible, worst, not, poor, bad, "nothing every", horrible and "not helpful"; the most positive are "not to", beautiful, amazing, best, perfect, fault, great, fantastic, wonderful and lovely. Most make sense; surprising are "not to", "fault" (+2.52) and the bigram "nothing every" (which appears in typo-laden reviews such as "Nothing Every thing"). For "fault": it occurs in 235 training reviews whose mean score is 9.21 (overall mean 8.36); typical texts are "couldn t fault the breakfast" and "everything absolutely nothing to fault except…", i.e. praise expressed through negation ("couldn't fault"). A bag-of-n-grams model cannot represent that "fault" is negated, so it simply learns the average score of reviews that contain the word, and that average is high. (A third example, "…probably not the hotel s fault however…", shows the opposite use, which is rarer.)

**10. Error analysis.** The average clipped prediction rises from 6.31 for true-score band 2 (26 reviews) to 9.10 for band 10 (2,169 reviews); predictions are compressed towards the middle (regression to the mean), so low scores are overestimated (band 2 true 2.5 → predicted 6.3) and high scores underestimated (band 10 → 9.1). The five biggest **overestimates** (true 2.5–2.9, predicted 8.3–9.2) are reviews whose text is positive or ambiguous, e.g. "Nice location friendly staff and clean rooms" (true 2.5), or contain "nothing" in a way the model cannot interpret ("Nothing Almost everything", "Ilike nothing in this hotel Nothing"), so a pattern of praise-without-complaint, negation and typos. The five biggest **underestimates** (all true 10, predicted 5.8–6.5) are short complaints ("There was a bad smell in the bathroom", "No aircon") or praise plus minor complaints from guests who still gave full marks. So text and score do **not** always agree: the score reflects the guest's overall judgement, which can differ from what they chose to write.

**11. New reviews.** Clipped model 3 predicted 10.00 and 10.00 for my two positive reviews, 3.00 for the strongly negative one ("Terrible experience… dirty… rude…"), 6.00 for the milder negative one ("Noisy, overpriced… smelled of smoke… waited an hour") and 7.39 for the mixed review. Surprising: both positive predictions hit the ceiling of 10 (the raw output was ≥ 10, which overstates certainty), and the second negative review received 6.0, a middling score, because it lacks the strongest negative words the model has learned (rude, dirty, terrible) and uses weaker ones (noisy, overpriced).

## Would I use model 3 to find unhappy guests?

Not on its own. Its average error looks acceptable (MAE 0.90 raw, 0.896 clipped, versus 1.32 for the mean baseline), but an average hides where it fails: on the 628 test reviews of truly unhappy guests (true score ≤ 6, 10.6% of the test set) the MAE is 1.94 and the mean signed error is +1.90, so it systematically *over*estimates exactly the guests the hotel cares about, while on happy guests (>6) the MAE is only 0.77. This is the compression seen in task 10 (true 2–4 predicted at about 6.2–6.3 on average). Used as a detector, "flag if predicted ≤ 6" has precision 76% but catches only 23% of unhappy guests (recall 0.229); lowering the bar to ≤ 7 raises recall to 62% at 51% precision, and ≤ 7.5 gives recall 76% at 38% precision (extra analysis at the end of `output.txt`). An error of ±0.9 is large compared with the 6–8 region where the decision threshold must sit, and the biggest errors come from negation, typos and reviews whose text disagrees with the score, which a TF-IDF model cannot fix. For this use **overestimating is the worse mistake**: an unhappy guest predicted as satisfied is never contacted and the hotel loses the chance to recover them, whereas underestimating a happy guest only costs a little staff time on a false alarm. I would therefore use model 3 only as a triage/ranking tool with a generous threshold (about 7 or higher) plus human review, evaluate the final detector on recall for unhappy guests, and consider a model trained directly as a classifier (unhappy vs. not) with cost-sensitive weighting or better negation handling.
