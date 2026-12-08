# Assignment 6 – Sentiment Analysis

**Student:** Abdrihman Hussein

## Part A – Research

### 1. Sentiment analysis and its three levels

Sentiment analysis (also called opinion mining) is the computational study of people's opinions, appraisals, attitudes and emotions towards entities, events and their attributes, as expressed in text (Liu, 2012; Pang & Lee, 2008). What distinguishes it from ordinary topic classification is the target of the prediction: the question is not "what is this text about?" but "what evaluative position does the writer take, towards what, and how strongly?". The output can be a polarity label (positive/negative/neutral), an intensity, a numeric rating, or a structured set of opinion tuples of the form *(entity, aspect, polarity, opinion holder, time)* (Liu, 2012).

The three classic levels differ in the unit of text that receives the label and in the assumptions they make.

| Level | Unit that is labelled | Main assumption | Real-life example |
|---|---|---|---|
| Document-level | The whole review/article/post | One document expresses one dominant opinion about one main entity | An Amazon blender review of 300 words is labelled **negative** as a whole, and the label feeds a product-reputation dashboard |
| Sentence-level | Each sentence | Each sentence is short enough to carry one opinion; subjective sentences must often be separated from factual ones first | In a hotel review, "The view from the balcony was spectacular" is labelled positive while "The lift was out of order for two days" is labelled negative, so a manager can see both |
| Aspect-based (ABSA) | The opinion **target** inside the text (entity + aspect) | One sentence can contain several opinions about different aspects with different polarities | In "The pizza was excellent, but the service was slow and the prices were ridiculous", ABSA returns *food: positive*, *service: negative*, *price: negative* (Pontiki et al., 2014) |

The levels are not interchangeable. Document-level labelling is simple and useful for aggregating thousands of reviews, but it hides mixed opinions: a guest who praises the room and complains about the noise is forced into one bucket. Sentence-level analysis exposes that mixture, but still fails when one sentence contains a contrast. ABSA is the most actionable, because a business learns *which* attribute drives dissatisfaction, but it is also the hardest: it requires aspect extraction or an aspect taxonomy, and it must handle implicit aspects ("£200 for one night!" implies *price*) and pronouns. SemEval's ABSA tasks (Pontiki et al., 2014) formalised this as aspect-term extraction, aspect-category detection and polarity classification for restaurant and laptop reviews.

### 2. Classification versus regression, and ordinal star ratings

In **classification** the target is one of a finite set of unordered categories, and the natural losses (0–1 loss, cross-entropy) charge the same price for every wrong label. In **regression** the target is a real number, predictions live on an ordered scale, and the loss depends on *how far* the prediction is from the truth (Bishop, 2006; Hastie et al., 2009). The practical difference is the error structure: for a five-star review, predicting four stars and predicting one star are equally wrong for a plain multi-class classifier, but very different for a regressor.

**When a class is the right output.** When the downstream action is discrete and the magnitude of the mistake does not matter: routing a complaint to the support queue, filtering hateful posts, labelling tweets positive/negative/neutral for a weekly report, or when the business needs calibrated class probabilities ("82% chance this review is negative").

**When a number is the right output.** When the label itself is a measurement and distances are meaningful: predicting a 2.5–10 review score, estimating satisfaction on a 0–100 scale, ranking hotels by predicted score, or monitoring the average predicted rating over time. Regression also gives a continuous signal near the boundaries, which is useful for thresholds set later by the user.

**Star ratings are ordinal, and sit between the two.** A five-star scale has a natural order but no guarantee that the psychological "distance" from one to two stars equals the distance from four to five stars. Three honest options exist:

1. **Ignore the order** and treat stars as unordered classes — simple, but it throws away information and makes all confusions equally costly.
2. **Treat stars as numbers** and regress — exploits the order, is easy to evaluate with MAE/RMSE, but assumes equal spacing and produces fractional predictions such as 3.7 stars.
3. **Use ordinal regression**, which models ordered categories with thresholds rather than a metric distance, for example the proportional-odds model (McCullagh, 1980), or large-margin ordinal approaches (Herbrich et al., 2000).

Pang and Lee (2005) studied exactly this design choice for movie ratings. They compared one-vs-all SVM classification, ε-insensitive SVM regression, and a metric-labelling meta-algorithm that explicitly rewards giving similar reviews similar ratings. Their results show that exploiting the order helps, but that the best choice depends on the granularity: regression beat one-vs-all on the finer four-class scale, while one-vs-all was better on the coarse three-class scale. In my own practical work the target has many distinct decimal values between 2.5 and 10, so treating it as a number is the natural reading, and MAE/RMSE are directly interpretable in score points.

### 3. Linear regression on TF-IDF features, and why it overfits when p > n

TF-IDF converts each review into a sparse vector with one coordinate per vocabulary term. A coordinate combines how often the term occurs in the review (term frequency) with how rare it is across the corpus (inverse document frequency), so a word that is frequent in one review but rare elsewhere gets a large weight (Salton & Buckley, 1988; Manning et al., 2008). With unigrams and bigrams, the matrix $X$ has $n$ rows (reviews) and $p$ columns (terms), where $p$ easily reaches tens or hundreds of thousands.

Linear regression then models the score as an additive function of those weights:

$$\hat{y} = b + \sum_{j=1}^{p} w_j x_j = b + Xw$$

Ordinary least squares chooses $b$ and $w$ to minimise the residual sum of squares $\sum_i (y_i - \hat{y}_i)^2$ on the training reviews (Hastie et al., 2009). The model is attractive for text because each weight is readable: a negative weight for `dirty` pulls the predicted score down and a positive weight for `spotless` pushes it up. Its weakness is structural too — contributions only add, so interactions and word order are invisible unless they are explicitly encoded as features (which is why bigrams such as `not good` matter).

**Why it overfits when there are more features than examples.** The classical OLS solution requires $X^\top X$ to be invertible, i.e. full column rank. When $p > n$ the system is underdetermined: there are infinitely many weight vectors that fit the training responses *exactly*, so training error can be driven to (almost) zero without learning anything general (Hastie et al., 2009, ch. 3; James et al., 2013). Three mechanisms make this worse with text:

- **Rare features become private memory.** A term that appears in two training reviews can receive a huge weight that perfectly explains those two scores and nothing else. `min_df=2` only removes the most extreme case.
- **Correlated n-grams create cancelling giants.** `not`, `good` and `not good` are strongly collinear, so the fit can assign them very large positive and negative weights that cancel on training data but behave erratically on new phrasing.
- **Variance explodes.** In the bias–variance decomposition, a very flexible fit has low bias and high variance; small changes in the training sample produce very different weights, and predictions can leave the legal score range entirely.

The visible symptom is exactly what my practical run shows: training MAE near zero, test MAE worse than a trivial baseline, and predictions far outside 2.5–10.

### 4. Regularization: Ridge (L2), `alpha`, and the comparison with Lasso (L1)

Regularization means deliberately restricting the complexity of the fitted function — trading a little training-set bias for a large reduction in variance (Hastie et al., 2009). **Ridge regression** does this by adding a squared L2 penalty on the weights to the least-squares objective (Hoerl & Kennard, 1970):

$$\hat{w}_{ridge} = \arg\min_{w,b} \; \sum_{i=1}^{n}\left(y_i - b - x_i^\top w\right)^2 + \alpha \sum_{j=1}^{p} w_j^2,
\qquad \hat{w} = (X^\top X + \alpha I)^{-1} X^\top y$$

The intercept is not penalised. The penalty has three consequences that matter for TF-IDF: the solution exists and is unique even when $p \gg n$; enormous cancelling weights become expensive, so rare terms cannot dominate the prediction; and groups of correlated features (word, phrase, phrase variant) share weight instead of fighting each other.

**What `alpha` controls.** In scikit-learn, `Ridge` minimises $\|y - Xw\|_2^2 + \alpha \|w\|_2^2$, so `alpha` is the strength of the penalty: `alpha=0` recovers unregularised least squares (numerically unstable when $p>n$), and larger values shrink the weights more strongly towards zero, increasing bias and decreasing variance (scikit-learn documentation, 2024). Because the data-fitting term is a *sum* over examples, the same `alpha` means different effective strengths at different sample sizes, which is one reason it must be tuned rather than guessed. Too small leaves the overfitting in place; too large underfits and pulls every prediction towards the mean. The principled way to pick it is cross-validation on the training data only, e.g. `RidgeCV`, never by looking at the test set.

| Property | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | $\alpha \sum_j w_j^2$ | $\lambda \sum_j \lvert w_j\rvert$ (Tibshirani, 1996) |
| Weights | Shrunk towards zero, almost never exactly zero | Many weights become **exactly zero** → automatic feature selection |
| Correlated features | Shares weight across the group, stable | Tends to keep one and discard the rest, and the choice can be arbitrary |
| Geometry/solver | Smooth quadratic, closed form or iterative solvers | Non-differentiable at zero; coordinate descent (`Lasso`), needs `max_iter` care |
| Typical effect on n-gram text | Better prediction when thousands of correlated terms all carry a little signal | Useful when a compact, human-readable list of terms is wanted |

Elastic Net mixes the two penalties and is the usual compromise when both sparsity and grouped behaviour are wanted (Zou & Hastie, 2005).

### 5. MAE, RMSE and R² — and why a baseline is mandatory

For true scores $y_i$ and predictions $\hat{y}_i$ on $n$ test reviews:

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} \lvert y_i - \hat{y}_i\rvert,
\qquad
\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2} = 1 - \frac{SS_{res}}{SS_{tot}}$$

MAE is the average absolute distance in score points: "on average, this model is wrong by 0.9 points". RMSE is in the same units but squares the errors first, so one huge miss contributes much more than several small ones; consequently $\text{RMSE} \ge \text{MAE}$, and a large gap between them is a signature of heavy-tailed errors. The literature warns that neither is universally "better": MAE is the more natural measure of *average* error and is less sensitive to outliers, while RMSE is preferable when large errors are disproportionately damaging and when you want a differentiable objective (Willmott & Matsuura, 2005; Chai & Draxler, 2014). **RMSE is more useful than MAE when the cost of a mistake grows faster than its size** — for example when telling a hotel that a furious guest (true score 2.5) is delighted (predicted 9.6) is far worse than being one point off, or when a few catastrophic misses dominate business risk.

**Negative R².** $R^2$ compares the model's squared error with the squared error of predicting the mean. $R^2 = 1$ is perfect, $R^2 = 0$ means "no better than always predicting the mean", and $R^2 < 0$ means the model is **actively worse than that trivial constant**: $SS_{res} > SS_{tot}$. On a test set this is entirely possible — a badly overfit model, a distribution shift, or a target whose test variance is small can all produce it — and out-of-sample $R^2$ is therefore *not* the square of any correlation.

**Why compare with a baseline.** Absolute numbers are meaningless without a reference point: an MAE of 0.9 is excellent if the scores span 0–100 and poor if 80% of reviews sit within half a point of the mean. A constant predictor (training mean or median) costs nothing and already explains most of the variance in an imbalanced review corpus, so any model that cannot beat it has learned nothing usable. R² itself is defined relative to that mean baseline, and scikit-learn's `DummyRegressor` exists precisely to make this comparison routine (scikit-learn documentation, 2024).

### 6. Challenges: negation, mixed opinions, sarcasm and domain differences

**Negation.** Bag-of-words representations treat `good` and `not good` as nearly identical inputs, although their polarity is opposite. Negation is a *scope* phenomenon: only part of the sentence is affected, and the cue may be a word (`not`, `never`, `hardly`), an affix (`un-`, `-less`) or a verb with negative content (`avoid`, `lack`, `deny`) (Wiegand et al., 2010).

**Mixed opinions.** Real reviews rarely have one polarity. "Beautiful room, shame about the building site outside" contains two opposite evaluations, and the overall rating depends on how the writer weighs them, not on a vote count. Document-level labels blur this, which motivates sentence- and aspect-level analysis (Liu, 2012).

**Sarcasm and irony.** Sarcastic text often uses positive words to convey a negative evaluation ("Great, another hour waiting for the shuttle"), so surface lexical cues point the wrong way. Detection generally needs incongruity between the literal sentiment and the context, knowledge of the situation, or author/community conventions, and sarcasm corpora remain small and noisy (Riloff et al., 2013; Joshi et al., 2017).

**Domain differences.** Polarity is not a fixed property of a word. `small` is praise for a phone and criticism for a hotel room; `predictable` is damning for a film plot and reassuring for accounting software; `long` is negative for a queue and positive for battery life. Models trained on one domain can lose a large amount of accuracy on another, which motivated work on domain adaptation for sentiment classification (Blitzer et al., 2007) and on the topic-dependence of sentiment (Engström, 2004). Even within one domain, authors calibrate rating scales differently: Pang and Lee (2005) trained per-author corpora partly for this reason.

**One method for negation, and its limitation.** A widely used, cheap technique is **negation marking with a scope heuristic**: scan for negation cues (`not`, `no`, `never`, `n't`, `without`, `hardly`), and rewrite every token from the cue up to the next punctuation mark (or for a fixed window of tokens) with a suffix, so that `not good` becomes `not NEG_good` and the vectoriser learns separate weights for `good` and `NEG_good` (Das & Chen, 2001; Pang et al., 2002; Wiegand et al., 2010). It can be implemented as a preprocessing function in front of the same TF-IDF pipeline, and it directly repairs the "complaint looks like praise" failure.

Its limitation is that the heuristic scope is often wrong. It stops at punctuation even when the negation governs the next clause ("I did not think the room, the bathroom or the breakfast were acceptable" is fine, but "The room was not dirty, just small" gets `small` negated too), it misses long or discontinuous scopes, and it says nothing about implicit negation (`avoid`, `too small`, `hardly`), double negation ("not uncommon") or constructions such as "not only ... but also", where polarity is not simply reversed. Dependency-parsed negation scopes reduce these errors but add parser complexity and propagate parser mistakes (Councill et al., 2010). In short: marking helps exactly the easy cases and can silently corrupt the hard ones, so it must be evaluated rather than assumed to help.

### 7. Case study: predicting ratings from review text (Pang & Lee, 2005)

**Paper:** Pang, B. & Lee, L. (2005). *Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales.* Proceedings of ACL 2005, 115–124. https://aclanthology.org/P05-1015/

**Data.** Four single-author corpora of English Internet movie reviews (1,770, 902, 1,307 and 1,027 documents) in which explicit rating indicators were automatically removed, together with objective sentences. Reviews were mapped onto a coarse **three-class** scale (negative / middling / positive) and a finer **four-class** scale, after merging extreme classes that held only about 5% of an author's documents. The authors also ran a small human study showing that people can distinguish ratings only one "notch" apart at well above chance, and built an auxiliary 10,662-snippet sentence-polarity dataset from Rotten Tomatoes. A supplementary mixed-author set of 5,394 reviews by 496 authors tested generalisation.

**Features.** Bag-of-words document vectors for the SVM learners, plus a task-specific similarity signal: the **positive-sentence percentage (PSP)**, estimated by applying a Naive Bayes sentence-polarity classifier to each review. The motivation is empirical — the paper shows that between-class vocabulary overlap barely decreases as ratings get further apart (roughly 34%, 31%, 30% overlap for label differences of 1, 2 and 3), so plain term overlap is a poor proxy for rating similarity, while PSP rises monotonically with the rating.

**Models compared.** (1) one-vs-all multi-class SVM; (2) linear ε-insensitive **SVM regression** on the numeric rating, discretised with fixed thresholds; (3) a **metric-labelling** meta-algorithm on top of either base learner, which uses nearest neighbours under a PSP-based cosine similarity to push similar reviews towards similar ratings. All were evaluated with ten-fold cross-validation and compared against a majority-class baseline; L1-error results are reported as qualitatively similar to accuracy.

**Results.** Every method beat the majority-class baseline. Regression was better than one-vs-all on the four-class scale (significantly for two authors), but one-vs-all was significantly better on the three-class scale — evidence that the classification/regression choice interacts with the rating granularity. Adding PSP-based metric labelling improved results in both settings, often significantly, and gave the best overall accuracies; replacing PSP with term-overlap cosine removed the benefit, and thresholding PSP alone was worse than using it inside the meta-algorithm. On the mixed-author set the pattern held: for example, on the three-class task the baseline scored 52.4%, regression 61.4% and one-vs-all 65.4%, rising to 66.3% with PSP-based metric labelling.

**Why it matters for this assignment.** The study is a direct warning against assuming that "regression is for ratings" is the whole story: exploiting the *order* of the labels is what pays, the text features decide how much signal is available, and even the best system stays far from human-level rating agreement because text and rating do not always agree — a phenomenon I also observe in my own hotel-review error analysis.

## Part B – Practical

**Setup.** `data_processing_practice.py` explores and cleans `dataset/hotel_reviews.csv` into
`dataset/clean_hotel_reviews_practice.csv`; `regression_practice.py` loads that file and runs every
model. The split is `test_size=0.2, random_state=7`, and every pipeline uses
`TfidfVectorizer(ngram_range=(1, 2), min_df=2)` (61,286 terms), except model 5, which adds
`stop_words="english"` (41,349 terms). Everything below is copied from my own `output.txt`.

### Comparison table (task 5)

| Model | Train MAE | Test MAE | Test RMSE | Test R² | Gap (test − train) |
|---|---:|---:|---:|---:|---:|
| 1. TF-IDF + `LinearRegression()` | 0.0298 | 2.0025 | 2.5999 | −1.4995 | 1.9727 |
| 2. TF-IDF + `Ridge(alpha=0.1)` | 0.2643 | 1.0075 | 1.3048 | 0.3704 | 0.7431 |
| 3. TF-IDF + `Ridge(alpha=1)` | 0.6004 | **0.8971** | **1.1765** | **0.4881** | 0.2966 |
| 4. TF-IDF + `Ridge(alpha=10)` | 0.8902 | 0.9430 | 1.2319 | 0.4388 | 0.0528 |
| 5. TF-IDF (stopwords removed) + `Ridge(alpha=1)` | 0.6334 | 0.9304 | 1.2195 | 0.4501 | 0.2970 |
| *Baseline: training mean (8.3683)* | – | 1.3149 | 1.6445 | −0.0001 | – |
| *Baseline: training median (8.8)* | – | 1.2569 | 1.6968 | −0.0646 | – |

Model 3 after clipping to 2.5–10: **MAE 0.8835, RMSE 1.1703, R² 0.4936**, with **65.11%** of test
predictions within 1 point of the true score.

### Hand calculation (task 6, first five test reviews, model 3)

| # | True | Predicted | Error (pred − true) | \|Error\| | Error² |
|---|---:|---:|---:|---:|---:|
| 1 | 8.8 | 8.4593 | −0.3407 | 0.3407 | 0.1161 |
| 2 | 9.6 | 8.8064 | −0.7936 | 0.7936 | 0.6298 |
| 3 | 2.9 | 5.7191 | +2.8191 | 2.8191 | 7.9471 |
| 4 | 9.6 | 9.2434 | −0.3566 | 0.3566 | 0.1272 |
| 5 | 7.1 | 9.5496 | +2.4496 | 2.4496 | 6.0007 |

Sum of absolute errors = 0.3407 + 0.7936 + 2.8191 + 0.3566 + 2.4496 = **6.7596**

$$\text{MAE} = \frac{6.7596}{5} = \mathbf{1.3519}$$

Sum of squared errors = 0.1161 + 0.6298 + 7.9471 + 0.1272 + 6.0007 = **14.8209**

$$\text{RMSE} = \sqrt{\frac{14.8209}{5}} = \sqrt{2.9642} = \mathbf{1.7217}$$

`mean_absolute_error` = 1.3519 and `root_mean_squared_error` = 1.7217 on the same five reviews, so
both hand results match scikit-learn exactly (`np.isclose` → `True` for both). RMSE is much larger
than MAE here because the two big misses (2.8191 and 2.4496) contribute 13.9478 of the 14.8209 total
squared error — about 94% of it.

### Answers to the tasks

**1. Exploration.** The raw file has **30,000 rows** and three columns, with **no missing values** in any
column. There are **2,262 `No Positive`** and **7,914 `No Negative`** placeholders (10,168 rows contain at
least one), which are website-generated text rather than guest writing. `Reviewer_Score` has **36 different
values** between 2.5 and 10.0, with **mean 8.3817**, median 8.8, standard deviation 1.650 and quartiles
7.5 / 8.8 / 9.6. The most common score is a perfect 10.0 (6,754 rows), so the data is strongly skewed
towards happy guests — a fact that dominates every later result.

**2. Cleaning and splitting.** Removing placeholders deleted no rows, joining and normalising whitespace
changed 10,220 texts, dropping empty reviews removed 17 rows (30,000 → 29,983) and removing duplicate
texts removed 604 more, leaving **29,379 cleaned reviews** (mean score 8.3711, median 21 words). The split
gives **23,503 training reviews** (mean 8.3683) and **5,876 test reviews** (mean 8.3821). I did not use
`stratify` because the target is a continuous number, not a class label: there are no class proportions to
preserve, and `train_test_split` expects discrete labels for stratification. If I wanted balanced score
coverage I would first have to bin the scores into bands and stratify on those artificial classes, which is
unnecessary here because the two means already agree to 0.014 points.

**3. Baselines.** The mean baseline gives **MAE 1.3149 / RMSE 1.6445**, and the median baseline gives
**MAE 1.2569 / RMSE 1.6968**. The **median baseline has the lower MAE**, which is exactly what theory
predicts: the median is the constant that minimises average absolute deviation, while the mean minimises
average squared deviation, so the mean baseline wins on RMSE instead. Both have R² at or below zero on the
test set because they predict a constant learned from the training data. Any model that cannot beat MAE
1.2569 is learning nothing useful, and model 1 indeed fails that test.

**4–5. Five pipelines and the comparison.** Plain `LinearRegression` overfits the most: training MAE 0.0298
against test MAE 2.0025, a gap of 1.9727, R² of **−1.4995** and raw predictions from **−7.30 to 24.99**,
which is far outside the legal score range and far worse than doing nothing. As `alpha` grows the train/test
gap collapses (0.7431 → 0.2966 → 0.0528) while training MAE rises (0.2643 → 0.6004 → 0.8902): the penalty
is trading memorisation for generalisation. Test MAE is best at `alpha=1` (0.8971) and slightly worse at
`alpha=10` (0.9430), the first sign of underfitting as predictions shrink towards the mean. Picking
`alpha=1` **because it looked best on the test set is a methodological error**: the test set has now been used
for model selection, so its score is optimistically biased and no longer estimates performance on unseen
data. The correct procedure is K-fold cross-validation **inside the training set only** (for example
`RidgeCV(alphas=[0.01, 0.1, 1, 10, 100])` or `GridSearchCV`), refit on all training data with the winning
`alpha`, and touch the test set once at the end — or use nested cross-validation if an unbiased estimate of
the whole tuning procedure is needed.

**6. Metrics by hand.** The five errors are −0.3407, −0.7936, +2.8191, −0.3566 and +2.4496, giving
MAE = 6.7596 / 5 = **1.3519** and RMSE = √(14.8209 / 5) = **1.7217**, identical to scikit-learn. Note
that two of the five reviews have errors above 2.4 points, and both are reviews whose text and score
disagree, which is why the small-sample RMSE is so much worse than the full-test RMSE of 1.1765.

**7. Clipping to the score scale.** Model 3's raw test predictions run from **1.7472 to 11.6000**, with 302
predictions above 10 and one below 2.5. Clipping to 2.5–10 improves every metric: MAE 0.8971 → **0.8835**,
RMSE 1.1765 → **1.1703**, R² 0.4881 → **0.4936**, and 65.11% of predictions land within 1 point of the
truth. Clipping can only help here, and the reason is mathematical rather than empirical: every true score
lies inside [2.5, 10], so any prediction outside that interval moves strictly closer to the truth when it is
pulled back to the boundary. The gain is small because only about 5% of predictions leave the range, but it
is free and it also makes the output a valid Booking.com score.

**8. Negation.** For "the breakfast was not good", model 3 predicts **7.04** and model 5 predicts **8.70**
(+1.66); for "the room was not clean and the bathroom was not nice", **5.07 vs 8.52** (+3.44); for "the staff
were not helpful and the wifi did not work", **5.47 vs 7.50** (+2.03). scikit-learn's English stopword list
contains `not`, `no`, `did` and `was`, so model 5 deletes the very tokens that reverse polarity and, because
bigrams are built *after* stopword removal, it can never see `not good`, `not clean` or `not helpful` as
features either. What remains is `breakfast ... good`, `room ... clean ... bathroom ... nice`, which is
literally praise. This is not just a toy effect: model 5 is also worse on the real test set (MAE 0.9304 vs
0.8971), and model 3 assigns `not` itself a weight of −5.1484, the third most negative single-word weight.

**9. What the model learned.** The most negative single-word weights are `rude` (−5.90), `dirty` (−5.58),
`not` (−5.15), `terrible` (−5.03), `worst` (−4.78), `poor`, `bad`, `broken`, `horrible` and `unhelpful`; the
largest positive ones are `excellent` (+3.17), `amazing` (+3.13), `perfect` (+2.72), `beautiful` (+2.69),
`great` (+2.67), `fantastic` (+2.65), `best` (+2.52), **`fault` (+2.43)**, `wonderful` (+2.40) and `home`
(+2.34). These mostly make sense, and the bigrams add the expected negation patterns (`not helpful` −3.00,
`not friendly` −2.83) alongside phrases such as `not far` (+2.47) that are really about location. The
surprising word is **`fault`**, which sounds like a complaint but is strongly positive: it appears in 229
training reviews whose mean score is **9.1585**, well above the training mean of 8.3683, in contexts such as
"Can t fault the hotel everything was clean…" (7.9) and "Couldn t fault it for the price" (8.8). The model has
therefore learned the idiom "can't/couldn't fault …", not the dictionary meaning — a bag-of-words weight is a
description of usage in this corpus, and it would misfire on a literal use such as "the fault was never fixed".

**10. Error analysis.** The score-band table shows strong regression towards the mean: for true scores around
2.5 the average prediction is **6.53** (mean error +4.03), around 3.2 it is 5.99 (+2.83), around 5.0 it is
6.69 (+1.65), while for the highest band (true mean 9.84) the average prediction is **9.09** (−0.75).
Consequently the MAE for reviews scoring ≤5 is **2.3082**, against **0.7756** for reviews scoring ≥9 — the
model is roughly three times worse precisely on unhappy guests. The five biggest **overestimates** (up to
+5.96) are dominated by text–score disagreement and by uninformative text: "Nothing Every thing" scored 3.3,
"Wifi very good All staff in the slow everything" scored 3.8, and long narrative or non-sentiment text (a
payment-terminal story, a complaint comparing Hilton Wi-Fi prices across cities) contains many positive words
and almost no learnable negative signal. The five biggest **underestimates** are mostly *short complaints
attached to very high scores*: "No regrigerator" (true 9.6, predicted 4.96), "bed sheaths were not clean"
(9.2 → 4.68), "There were dirty food trays outside a lot of rooms" (9.2 → 5.42). **No, text and score do not
always agree**: the Booking.com score is computed from separate aspect ratings, so a guest can mention only a
minor annoyance and still award 9.6, or write a glowing sentence and award 3.8, and no text-only model can
recover information that is simply not in the words.

**11. New reviews.** My two positive reviews scored **9.49** ("spacious and quiet … extremely comfortable")
and **9.61** ("Excellent location … delicious breakfast … spotless rooms"); the two negative ones scored
**5.29** ("filthy bathroom, broken air conditioning, noise all night") and **4.78** ("stained carpet,
terrible smell, wifi never worked, cold breakfast"); the mixed one scored **7.59** ("friendly staff, perfect
location, but small room and street noise"). The ordering is sensible and the mixed review lands between the
two groups, which is what I would hope for. The mildly surprising part is how *high* the clearly negative
reviews still are — even a review with nothing but complaints stays near 4.8–5.3 rather than dropping towards
2.5 — which is the same pull towards the training mean (8.37) and the scarcity of low-score training examples
that the band analysis exposed.

### Would I use model 3 to find unhappy guests, and is an MAE of about 0.9 good enough?

Only as a triage aid, never as the decision maker. On the surface the numbers look respectable: model 3
(clipped) reaches MAE 0.8835, RMSE 1.1703 and R² 0.4936 against a median-baseline MAE of 1.2569, and 65.11%
of its predictions are within one point. But that average is earned on the majority of happy reviews, and it
hides the failure mode that matters for this use case: for reviews with true scores ≤5 the MAE is **2.3082**,
and a guest who actually gave **2.5** is predicted at **6.53 on average** — the model reads an angry review as
roughly acceptable. Since the whole point is to surface unhappy guests, **overestimating is the worse error**:
it silently removes exactly the people the hotel wants to contact (a missed complaint, no recovery call, and a
guest who may leave a public review elsewhere), whereas underestimating a happy guest only costs a few minutes
of unnecessary manual checking or an over-eager apology. Model 3's bias is systematically in the dangerous
direction, and my own new negative reviews illustrate it (nothing but complaints still scores 4.78–5.29). I
would therefore deploy it, if at all, as a *ranking and filtering* layer: sort all reviews by predicted score,
send the lowest band plus every review containing strong negative cues such as `rude`, `dirty` or `not …` to a
human, and never auto-close a case on a high prediction. To make it genuinely suitable I would first tune
`alpha` by cross-validation rather than on this test set, then address the class imbalance directly — for
example by oversampling or up-weighting low-score reviews, evaluating recall specifically on the score ≤5 band,
or replacing the single regressor with a two-stage setup (an "unhappy vs not" classifier with a low decision
threshold, followed by the regressor for prioritisation). An overall MAE of 0.9 is a good general-purpose
summary, but for finding unhappy guests the metric that matters is recall on low scores, and on that evidence
this model is not yet good enough on its own.


## References

Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.

Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. *Proceedings of ACL 2007*, 440–447. https://aclanthology.org/P07-1056/

Chai, T., & Draxler, R. R. (2014). Root mean square error (RMSE) or mean absolute error (MAE)? – Arguments against avoiding RMSE in the literature. *Geoscientific Model Development, 7*(3), 1247–1250. https://doi.org/10.5194/gmd-7-1247-2014

Councill, I. G., McDonald, R., & Velikovich, L. (2010). What's great and what's not: Learning to classify the scope of negation for improved sentiment analysis. *Proceedings of the Workshop on Negation and Speculation in Natural Language Processing (NeSp-NLP 2010)*, 51–59.

Das, S. R., & Chen, M. Y. (2001). Yahoo! for Amazon: Extracting market sentiment from stock message boards. *Proceedings of the Asia Pacific Finance Association Annual Conference (APFA 2001)*.

Engström, C. (2004). *Topic dependence in sentiment classification*. MPhil thesis, University of Cambridge.

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. https://hastie.su.domains/ElemStatLearn/

Herbrich, R., Graepel, T., & Obermayer, K. (2000). Large margin rank boundaries for ordinal regression. In A. Smola, P. Bartlett, B. Schölkopf & D. Schuurmans (Eds.), *Advances in Large Margin Classifiers* (pp. 115–132). MIT Press.

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634

James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning*. Springer. https://www.statlearning.com/

Joshi, A., Bhattacharyya, P., & Carman, M. J. (2017). Automatic sarcasm detection: A survey. *ACM Computing Surveys, 50*(5), Article 73. https://doi.org/10.1145/3124420

Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Morgan & Claypool. https://doi.org/10.2200/S00416ED1V01Y201204HLT016

Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. https://nlp.stanford.edu/IR-book/

McCullagh, P. (1980). Regression models for ordinal data. *Journal of the Royal Statistical Society: Series B, 42*(2), 109–142. https://doi.org/10.1111/j.2517-6161.1980.tb01109.x

Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales. *Proceedings of ACL 2005*, 115–124. https://aclanthology.org/P05-1015/

Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135. https://doi.org/10.1561/1500000011

Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *Proceedings of EMNLP 2002*, 79–86. https://aclanthology.org/W02-1011/

Pontiki, M., Galanis, D., Pavlopoulos, J., Papageorgiou, H., Androutsopoulos, I., & Manandhar, S. (2014). SemEval-2014 Task 4: Aspect based sentiment analysis. *Proceedings of SemEval 2014*, 27–35. https://aclanthology.org/S14-2004/

Riloff, E., Qadir, A., Surve, P., De Silva, L., Gilbert, N., & Huang, R. (2013). Sarcasm as contrast between a positive sentiment and negative situation. *Proceedings of EMNLP 2013*, 704–714. https://aclanthology.org/D13-1066/

Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523. https://doi.org/10.1016/0306-4573(88)90021-0

scikit-learn developers. (2024). *Scikit-learn user guide*: ridge regression, regression metrics, `TfidfVectorizer`, `DummyRegressor`. https://scikit-learn.org/stable/user_guide.html

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B, 58*(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

Wiegand, M., Balahur, A., Roth, B., Klakow, D., & Montoyo, A. (2010). A survey on the role of negation in sentiment analysis. *Proceedings of the Workshop on Negation and Speculation in Natural Language Processing (NeSp-NLP 2010)*, 60–68.

Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. *Climate Research, 30*(1), 79–82. https://doi.org/10.3354/cr030079

Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society: Series B, 67*(2), 301–320. https://doi.org/10.1111/j.1467-9868.2005.00503.x
