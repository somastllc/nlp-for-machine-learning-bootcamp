# Assignment 6 – Sentiment Analysis as Regression

> **Notes for Ayub (delete this box before submitting).** Part A is a research draft: rewrite it in your own words and open the papers you cite. Part B is now filled from your own output. One placeholder is left in Task 9: set `SURPRISING_WORD = "fault"`, re-run, and paste the three reviews (also regenerate `output.txt` so it matches).

---

## Part A – Research

### A1. What is sentiment analysis?

Sentiment analysis, also called opinion mining, is the computational study of the opinions, evaluations and emotions people express in text (Liu, 2012; Pang & Lee, 2008). An opinion has a **target** (what is being judged), a **polarity or strength** (how positive or negative it is) and a **holder** (who holds the opinion). The output can be a label (positive, neutral, negative) or a number on a scale (such as 1–5 stars or a 2.5–10 hotel score).

Liu (2012) describes three levels of granularity. They differ in *how much text* receives a single sentiment value.

| Level | Unit analysed | Question answered | Real-life example |
|---|---|---|---|
| Document-level | A whole review or post | Is this review, overall, positive or negative (or how many stars)? | A booking site estimating a guest's overall score from their full written review, which is exactly what Part B does. |
| Sentence-level | One sentence | Is this sentence subjective, and if so, positive or negative? | A customer-service tool that scans a long complaint email and highlights only the sentences that express frustration, so an agent can read those first. |
| Aspect-based (ABSA) | One aspect/feature of an entity | What does the writer think about *each* aspect, e.g. food, service, price? | A restaurant review "the pasta was superb but the waiter ignored us" is positive on *food* and negative on *service*. SemEval-2014 Task 4 built benchmark datasets of restaurant and laptop reviews for exactly this (Pontiki et al., 2014). |

Document-level analysis assumes the whole text has one opinion holder and one main target. That assumption is reasonable for a hotel review, but it hides mixed opinions. Aspect-based analysis is the most informative and also the hardest, because the system must find the aspect terms and link each opinion word to the right aspect.

### A2. Classification vs regression

Both are **supervised learning**: the model learns a mapping from inputs (text features) to a known output. The difference is the kind of output (James et al., 2021):

- **Classification** predicts a *category* from a fixed set (e.g. positive/negative/neutral). Errors are usually "right or wrong", measured by accuracy, precision, recall or F1.
- **Regression** predicts a *quantity* on a continuous scale (e.g. 7.9). Errors have a *size*: predicting 8.0 for a true 9.0 is better than predicting 3.0. Typical metrics are MAE, RMSE and R².

**When to predict a class:** when the decision downstream is categorical (flag / do not flag, route to team A or B), when the labels have no natural order (e.g. *anger* vs *fear*), or when labels are coarse and noisy.

**When to predict a number:** when the target is genuinely numeric, when the size of the error matters, or when you want to rank items (e.g. sort guests from least to most satisfied).

**Ordinal targets** such as 1–5 stars sit in between. The values are ordered (4 > 3) but the steps are not guaranteed to be equal in meaning: the jump from 1 to 2 stars may not "feel" the same as 4 to 5.
- Treated as **classification**, the model ignores the order, so confusing 1 with 5 costs the same as confusing 4 with 5.
- Treated as **regression**, the model uses the order and penalises big mistakes more, but it assumes equal spacing and can output impossible values (e.g. 10.6). These need rounding or clipping.

Pang and Lee (2005) studied this exact choice for movie-review ratings. Regression beat one-vs-all classification in their four-class setting, but classification won in the three-class setting. They then added a "metric labeling" step that forces similar reviews to get similar labels, and it improved both. The lesson is that neither framing always wins, and that methods which respect the order of the labels help. The hotel `Reviewer_Score` has many distinct values (it is an average of sub-ratings), so treating it as a number is natural here.

### A3. Linear Regression on TF-IDF features

**TF-IDF** turns each review into a long vector with one column per word or word pair (n-gram) in the vocabulary. The value is high when a term is frequent in *this* review (term frequency) but rare across all reviews (inverse document frequency). Most entries are zero, so the matrix is **sparse**.

**Linear Regression** then predicts the score as a weighted sum:

$$\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_p x_p$$

where $x_j$ is the TF-IDF value of term $j$ and $w_j$ is its learned weight. Ordinary least squares chooses the weights that minimise the sum of squared errors on the training data, $\sum_i (y_i - \hat{y}_i)^2$. A term like "dirty" ends up with a negative weight because reviews containing it tend to have below-average scores. "Excellent" gets a positive weight. The intercept $w_0$ is close to the average score.

**Why it overfits when features outnumber examples ($p > n$).** With bigrams and `min_df=2`, the vocabulary can easily be larger than the number of reviews. When there are more unknowns (weights) than equations (training reviews), there are infinitely many weight vectors that fit the training data *perfectly* (James et al., 2021, ch. 6). The solver picks one of them, and nothing stops it from giving huge weights to rare, accidental terms, for example a hotel name that appeared once in a low-scoring review. Training error becomes very small, but those weights describe noise, not sentiment, so the test error is much larger. This gap between training and test performance is the definition of overfitting. Even when $p$ is slightly below $n$, many words are highly correlated ("front" and "desk"), which makes the least-squares weights unstable, with high variance (Hoerl & Kennard, 1970).

### A4. Regularization: Ridge and Lasso

**Regularization** adds a penalty on the *size* of the weights to the training objective. The model must now balance two goals: fit the data, and keep weights small. This deliberately introduces a little bias in exchange for a large reduction in variance, which usually lowers test error (Hastie et al., 2009).

**Ridge regression (L2)** was proposed by Hoerl and Kennard (1970) for exactly the unstable, correlated-feature problem above. It minimises:

$$\sum_{i=1}^{n}(y_i-\hat{y}_i)^2 \;+\; \alpha\sum_{j=1}^{p} w_j^2$$

- `alpha` ($\alpha \ge 0$) controls the strength of the penalty.
  - $\alpha = 0$ gives ordinary Linear Regression.
  - A small $\alpha$ applies light shrinkage, so the model is still flexible and may overfit.
  - A large $\alpha$ shrinks all weights strongly towards zero. The model becomes simpler and may **underfit**, with predictions drifting towards the mean.
- Ridge has a unique solution even when $p > n$, and it spreads weight across correlated words instead of choosing one arbitrarily.
- Ridge weights become small but almost never exactly zero, so every word stays in the model.

**Lasso (L1)** (Tibshirani, 1996) replaces the squared penalty with absolute values: $\alpha\sum_j |w_j|$. This geometry pushes many weights to *exactly zero*, so Lasso performs **feature selection**.

| | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | $\alpha \sum w_j^2$ | $\alpha \sum \lvert w_j \rvert$ |
| Effect on weights | Shrinks all, rarely to zero | Sets many to exactly zero |
| Correlated features | Shares weight among them | Tends to keep one, drop others |
| Interpretability | All terms kept | Sparse, shorter word list |
| Typical use with text | Good default for many correlated n-grams | When you want a compact list of key words |
| Solution | Closed form, fast | Iterative, no closed form |

A combination of both penalties, the *elastic net*, is also common (Hastie et al., 2009).

### A5. Error metrics and baselines

Let $y_i$ be the true score, $\hat y_i$ the prediction, $\bar y$ the mean true score, and $n$ the number of test examples.

| Metric | Formula | Meaning |
|---|---|---|
| **MAE** (Mean Absolute Error) | $\displaystyle \frac{1}{n}\sum_{i=1}^{n}\lvert y_i-\hat y_i\rvert$ | Average size of the error, in score points. |
| **RMSE** (Root Mean Squared Error) | $\displaystyle \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}$ | Like MAE, but squaring makes large errors count much more. Same unit as the score. |
| **R²** (coefficient of determination) | $\displaystyle 1-\frac{\sum_i (y_i-\hat y_i)^2}{\sum_i (y_i-\bar y)^2}$ | Share of the variance in the scores that the model explains, compared with always predicting the mean. |

**RMSE vs MAE.** Always RMSE ≥ MAE. The bigger the gap, the more the errors include a few very large misses. Willmott and Matsuura (2005) argue that MAE is the more natural "average error" because it is easy to interpret. Chai and Draxler (2014) reply that RMSE is the better choice when errors are roughly normally distributed and when **large errors are especially costly**. For a hotel, missing a furious 3/10 guest by 5 points is far worse than five small misses of 1 point, and RMSE reflects that while MAE does not.

**Negative R².** R² = 0 means the model is exactly as good as predicting the mean for everyone. R² < 0 means the model is **worse than that constant guess**. Its squared errors are larger than the natural spread of the data. This usually signals heavy overfitting, a bug, or a distribution shift between training and test sets. The scikit-learn documentation notes explicitly that R² "can be negative because the model can be arbitrarily worse" (scikit-learn developers, n.d.).

**Why always use a baseline.** An MAE of 0.9 means nothing on its own. If predicting the median for everyone already gives 1.0, the model has only improved slightly. A **baseline** (a constant mean or median prediction) is the cheapest possible model, and it shows what you get "for free" from the distribution of the scores alone. Hyndman and Koehler (2006) make the same point for forecasting. They recommend *scaled* errors, which divide a model's error by a naive benchmark's error, so that "better than naive" is visible at once. The mean baseline is the natural reference for RMSE and R², and the median baseline is the natural reference for MAE (the median minimises absolute error).

### A6. Challenges of sentiment analysis

| Challenge | What goes wrong | Example |
|---|---|---|
| **Negation** | A negator flips or weakens the polarity of words in its *scope*, but a bag-of-words model sees the positive word on its own. | "The room was **not** clean." contains "clean". |
| **Mixed opinions** | One review praises some aspects and criticises others. One document-level number averages them away. | "Amazing location, but the worst bed I've slept in." |
| **Sarcasm / irony** | The literal words are positive while the intended meaning is negative. Riloff et al. (2013) describe a common pattern: a positive sentiment phrase next to a negative situation. | "Great, the lift broke again. Just what I needed." |
| **Domain differences** | The same word carries different sentiment in different domains, so a model trained on one domain drops in accuracy on another. Blitzer et al. (2007) measured this loss across Amazon product categories and proposed ways to adapt. | "Unpredictable" is good for a film plot and bad for a car's steering. "Small" is negative for a hotel room and positive for a phone. |

Other difficulties include intensifiers ("very", "slightly"), comparisons ("better than the Hilton"), spelling errors, and implicit opinions with no sentiment word at all ("we found hair in the bath").

**A method for negation: marking the negation scope.** A simple and widely used method is to add a marker, such as the prefix `NOT_`, to every word between a negation word ("not", "no", "never", "n't") and the next punctuation mark. Pang et al. (2002) used this in their movie-review experiments, following Das and Chen (2001). "The room was not clean, but quiet" becomes `the room was not NOT_clean , but quiet`. The model now learns a separate weight for `NOT_clean`, which can be negative even though `clean` is positive. Using **bigrams** (as in Part B, `ngram_range=(1, 2)`) is a lighter version of the same idea: "not clean" becomes its own feature.

**Limitation.** The scope rule is a crude heuristic. Negation does not always end at punctuation ("not only clean but also cheap" is positive). It can be expressed without a negation word ("lacked", "failed to", "hardly"). And negation often *weakens* rather than flips ("not great" ≠ "terrible"). Wiegand et al. (2010) survey these problems and conclude that more accurate scope detection needs syntactic or learned models. A second, practical limitation appears in Part B: **many stop-word lists contain negation words**. Scikit-learn's built-in English list removes "not", "no", "never", "nothing" and "without", so `stop_words="english"` throws away the very signal that negation handling needs. Nothman et al. (2018) document this kind of surprising content in open-source stop-word lists.

### A7. Case study: predicting Yelp star ratings from review text

**Source:** Asghar, N. (2016). *Yelp Dataset Challenge: Review Rating Prediction*. arXiv:1605.05362.

| Item | Details |
|---|---|
| **Goal** | Predict a review's 1–5 star rating from its text alone. |
| **Data** | Yelp Dataset Challenge (2014). The author used only **restaurant** reviews (68% of the full data): **706,646 reviews** of 14,403 restaurants. 80% training, 20% test. Model selection used 3-fold cross-validation on the training set only. |
| **Features** | Four ways to turn text into numbers: (1) TF-IDF unigrams (~172k features); (2) unigrams + bigrams (~7.6 million); (3) unigrams + bigrams + trigrams (~31.7 million); (4) Latent Semantic Indexing (LSI) topics from an SVD of the unigram matrix. Because there were so many n-grams, only the top features were kept (e.g. the top 10,000). |
| **Models** | Logistic Regression, Multinomial Naive Bayes, Perceptron and Linear SVC. That gives 4 × 4 = 16 combinations. Note that the ratings were treated as **five classes** (classification), not as a number. |
| **Metrics** | Accuracy, plus **RMSE** computed on the predicted star values. |
| **Results** | Best: **Logistic Regression on the top 10,000 unigram+bigram features**, with validation RMSE ≈ 0.78 and accuracy ≈ 64%. On the test set it scored RMSE ≈ 0.92 and accuracy ≈ 54%. Linear SVC was close (test accuracy ≈ 56%, RMSE ≈ 1.05). Perceptrons were worst (best RMSE ≈ 1.25, accuracy ≈ 43%). A random guess over five classes would get about 20% accuracy. |

**Why it is relevant to this assignment.**
1. Bigrams helped, the same reason Part B uses `ngram_range=(1, 2)`: phrases like "not good" carry information that single words lose.
2. Linear models on sparse TF-IDF features were competitive, which supports using Ridge here.
3. Validation results were noticeably better than test results, and the author suggests overfitting as a cause. This links directly to A3/A4.
4. The paper scores a *classification* model with RMSE, a regression metric, because star ratings are ordinal (A2). An error of 1 star and an error of 4 stars clearly are not equally bad.

A useful contrast is Pang and Lee (2005), who compared one-vs-all classification with SVM regression on four authors' movie reviews (see A2). Together the two studies show that the "class or number?" question has no universal answer and should be tested empirically.

---

## Part B – Practical

All numbers below come from my own run of `data_processing_practice.py` and `regression_practice.py` (split: `test_size=0.2`, `random_state=7`). The full printed output is in `output.txt`.

### Task 1 – Explore

| Item | Value |
|---|---|
| Rows | 30,000 (3 columns: `Positive_Review`, `Negative_Review`, `Reviewer_Score`) |
| Missing values | none |
| "No Negative" placeholders | 7,914 (26.4%) |
| "No Positive" placeholders | 2,262 (7.5%) |
| Rows with both placeholders | 8 |
| Distinct score values | 36 |
| Mean / median score | 8.382 / 8.800 (std 1.650, min 2.5, max 10) |

The data has 36 different score values, and the mean score is 8.38. Most guests are happy. The median (8.8) is above the mean, and 10.0 is the most common score (6,754 reviews). So the scores are skewed: a long tail of a few very unhappy guests pulls the mean down. "No Negative" is more than three times as common as "No Positive", which fits the high scores, since many guests had nothing to complain about.

### Task 2 – Clean and split

| Step | Rows |
|---|---|
| Raw | 30,000 |
| After removing placeholders, joining text, normalizing whitespace | 30,000 |
| After removing empty reviews | 29,983 |
| After removing duplicates | 29,631 |

| Set | Reviews | Mean score |
|---|---|---|
| Training | 23,704 | 8.364 |
| Test | 5,927 | 8.401 |

Replacing placeholders, joining and fixing whitespace change the text but drop no rows. Removing empty reviews dropped 17 rows (reviews where both boxes held placeholders or nothing). Removing duplicates dropped another 352, so 369 rows (1.2%) were removed in total. We do not use `stratify` because it needs class labels and keeps each class's share equal in train and test. Our target is a number with 36 values, not a class. With almost 30,000 rows a random split is already balanced: the two means differ by only 0.037.

### Task 3 – Baselines

| Baseline | Predicts | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Always mean | 8.364 | 1.323 | 1.651 | −0.001 |
| Always median | 8.800 | **1.260** | 1.698 | −0.059 |

The median baseline has the lower MAE (1.260 vs 1.323), but the mean baseline has the lower RMSE. This is expected. The median is the single value that minimises absolute errors, and the mean is the value that minimises squared errors. Because most scores are high and only a few are very low, the median (8.8) sits closer to the big group of happy guests. That lowers the typical absolute error, but it makes the misses on the rare low scores larger, and RMSE punishes those.

### Task 4 & 5 – Five pipelines and comparison table

| Model | Features | Train MAE | Test MAE | Gap | Test RMSE | Test R² |
|---|---|---|---|---|---|---|
| 1 TF-IDF + LinearRegression | 61,300 | 0.039 | 1.772 | 1.734 | 2.260 | −0.874 |
| 2 TF-IDF + Ridge(α=0.1) | 61,300 | 0.268 | 1.008 | 0.740 | 1.311 | 0.369 |
| 3 TF-IDF + Ridge(α=1) | 61,300 | 0.604 | **0.910** | 0.306 | **1.191** | **0.480** |
| 4 TF-IDF + Ridge(α=10) | 61,300 | 0.891 | 0.962 | 0.070 | 1.252 | 0.425 |
| 5 TF-IDF(stop words) + Ridge(α=1) | 41,317 | 0.636 | 0.939 | 0.303 | 1.237 | 0.439 |
| *Median baseline (reference)* | – | – | 1.260 | – | 1.698 | −0.059 |

**Task 4.** All four Ridge models beat both baselines. Model 3 is best on every test metric (MAE 0.910, R² 0.480). Plain Linear Regression is far worse than even the baselines: its test MAE is 1.772 and its R² is negative. There are 61,300 features but only 23,704 training reviews, so it can fit the training data almost perfectly and learns noise.

**Task 5.** Linear Regression overfits most. Its training MAE is almost zero (0.039), but its test MAE is 1.772, a gap of 1.73. For Ridge, the gap shrinks as `alpha` grows: 0.740 at α=0.1, 0.306 at α=1 and 0.070 at α=10. But at α=10 the training MAE rises to 0.891 and the test MAE gets worse again, so the model starts to underfit, and α=1 is the best balance. The problem is that I picked α=1 by looking at the test set. The test set then helped choose the model, so its score is no longer an honest estimate of performance on new data. The proper way is to tune α only on the training data, for example with 5-fold cross-validation (`GridSearchCV` or `RidgeCV` over several α values), and then use the test set once at the very end.

### Task 6 – Metrics by hand (first five test reviews, model 3)

| # | True | Predicted | Error (pred − true) | \|Error\| | Error² |
|---|---|---|---|---|---|
| 1 | 7.90 | 8.733 | +0.833 | 0.833 | 0.6946 |
| 2 | 9.20 | 8.163 | −1.037 | 1.037 | 1.0748 |
| 3 | 7.10 | 6.207 | −0.893 | 0.893 | 0.7982 |
| 4 | 10.00 | 9.673 | −0.327 | 0.327 | 0.1072 |
| 5 | 10.00 | 8.251 | −1.749 | 1.749 | 3.0586 |

MAE = (0.833 + 1.037 + 0.893 + 0.327 + 1.749) / 5 = 4.840 / 5 = **0.968**

RMSE = √((0.6946 + 1.0748 + 0.7982 + 0.1072 + 3.0586) / 5) = √(5.7335 / 5) = √1.1467 = **1.071**

scikit-learn gives `mean_absolute_error` = 0.9680 and `root_mean_squared_error` = 1.0708, so my hand calculation matches. RMSE is higher than MAE because review 5 has a big error (1.749). Squared, it contributes 3.06 of the 5.73 total, more than half. Four of the five errors are negative, so the model under-predicts here, mostly on the two 10.0 reviews.

### Task 7 – Clipping

The lowest test prediction was **1.674** and the highest was **11.386**. One prediction was below 2.5 and 281 were above 10.

| | MAE | RMSE | R² | Within 1 point |
|---|---|---|---|---|
| Unclipped | 0.910 | 1.191 | 0.480 | 63.5% |
| Clipped to 2.5–10 | **0.896** | **1.185** | **0.485** | **63.9%** |

Clipping helped a little on every metric. A linear model has no upper or lower limit, so a review full of positive words can be pushed above 10. Since no real score can be above 10 or below 2.5, moving those predictions to the edge can only bring them closer to the truth. The gain is small because only 282 of 5,927 predictions (4.8%) were outside the range.

### Task 8 – Negation

| My review | Model 3 (keeps stop words) | Model 5 (removes stop words) |
|---|---|---|
| The breakfast was not good and the staff were not friendly. | 5.71 | 8.62 |
| The room was not clean and I would not recommend this hotel. | 5.40 | 8.77 |
| Nothing was comfortable, the bed was not soft and the wifi never worked. | 7.65 | 9.06 |

Model 5 rates all three negative reviews as happy (8.6–9.1), while model 3 gives them much lower scores. The reason is `stop_words="english"`. Scikit-learn's list removes "not", "no", "nothing", "never", "without" and even "but" and "too". For the first review, model 5 only sees `breakfast good staff friendly`, which sounds like praise. Model 3 keeps "not" and bigrams like "not friendly" (weight −2.60) and "not clean" (−2.11), so it understands the negation. Model 3 is still too high on the third review (7.65), probably because "comfortable" and "soft" are strong positive words, and "nothing" is often used positively in this data (see Task 10).

### Task 9 – What the model learned

| 10 most negative | Weight | 10 most positive | Weight |
|---|---|---|---|
| rude | −5.86 | not to | +3.27 |
| dirty | −5.55 | beautiful | +2.85 |
| terrible | −4.94 | amazing | +2.81 |
| worst | −4.87 | best | +2.60 |
| not | −4.84 | perfect | +2.58 |
| poor | −4.16 | fault | +2.52 |
| bad | −4.00 | great | +2.50 |
| nothing every | −3.99 | fantastic | +2.41 |
| horrible | −3.92 | wonderful | +2.39 |
| not helpful | −3.37 | lovely | +2.29 |

Mostly yes. The negative list is full of complaint words (rude, dirty, terrible, worst) and the positive list is full of praise (amazing, perfect, wonderful). The surprising ones are "fault" and "not to", which look negative but have strong positive weights. Guests write phrases like "could not fault anything" or "nothing to fault" and "not to be missed" or "hard not to love", so the word appears mostly in very happy reviews. The model only learns that a word goes along with high or low scores, not what it means. "Nothing every" is negative for a similar reason: when the positive box says "Nothing" and the negative box starts with "Every...", the guest liked nothing and disliked everything.

`[[Set SURPRISING_WORD = "fault" at the top of regression_practice.py, re-run, and paste the three printed training reviews here. The script currently printed examples for "rude" (206 reviews, mean score 5.79), which is not a surprising word.]]`

### Task 10 – Error analysis

| True band | Count | Mean true | Mean prediction | MAE |
|---|---|---|---|---|
| 2 | 26 | 2.50 | 6.31 | 3.81 |
| 3 | 62 | 3.11 | 6.24 | 3.14 |
| 4 | 103 | 4.03 | 6.35 | 2.32 |
| 5 | 278 | 5.07 | 6.76 | 1.74 |
| 6 | 316 | 6.05 | 7.07 | 1.11 |
| 7 | 484 | 6.94 | 7.55 | 0.90 |
| 8 | 1,269 | 7.93 | 8.15 | 0.71 |
| 9 | 1,220 | 9.02 | 8.60 | 0.71 |
| 10 | 2,169 | 9.85 | 9.10 | 0.80 |

The model pulls every prediction towards the average. Guests who gave 2.5 get an average prediction of 6.3 (MAE 3.8), and guests who gave 10 get 9.1. It is good for the large 8–10 bands and bad for unhappy guests, who are rare in the training data, so the model has seen few examples of them.

**Overestimates** (e.g. true 2.5, predicted 9.06: "Nice location friendly staff and clean rooms"; true 2.5, predicted 8.43: "Nothing Avrything"). The pattern is that the text has positive or "nothing" words but the score is very low. Joining the two boxes loses which box a word came from. "Nothing" usually appears in the *negative* box of happy guests ("nothing to complain about"), but here it was in the *positive* box. Some of these reviews also just do not match their score, for example the first one, which only contains praise.

**Underestimates** (e.g. true 10.0, predicted 5.82: "There was a bad smell in the bathroom"; true 10.0, predicted 6.19: "No aircon"). The pattern is short reviews where the guest only wrote their one small complaint but still gave 10. The model sees only negative words. So the text and the score do not always agree. Some guests write a complaint and give full marks, others write praise and give 2.5, and no text model can fully fix that.

### Task 11 – New reviews

| Type | My review | Predicted (clipped) |
|---|---|---|
| Positive | Lovely quiet room with a view of the canal, the bed was really comfortable and reception helped us book a tour. | 9.20 |
| Positive | Great value for the city centre. Fast check in, spotless bathroom and the breakfast buffet had lots of fresh fruit. | 9.23 |
| Negative | The air conditioning was broken for three nights, the carpet smelled and nobody came when we called reception. | 5.05 |
| Negative | Overpriced and tiny. Noise from the street all night and we were charged twice for parking. | 6.10 |
| Mixed | Perfect location and friendly staff, but the room was dated and the shower kept switching between hot and cold. | 7.51 |

The two positive reviews get about 9.2, and the mixed review lands in the middle at 7.5, which all look sensible. The negatives are ranked lower than the rest, but the second one (6.10) is higher than I expected for a guest who was overcharged and could not sleep. It uses less common words like "overpriced", "tiny" and "charged twice" instead of strong words from the Task 9 list like "dirty" or "rude", and the model is pulled towards the mean as Task 10 showed.

### Would you use model 3 to find unhappy guests?

I would use model 3 only as a rough first filter, not as a reliable detector. Its overall MAE of 0.91 (0.90 after clipping) beats the median baseline (1.26), and it explains about 48% of the variance. But that average is mostly made up of happy guests. In Task 10, guests who really gave 2–4 were predicted at 6.2–6.3 on average, with errors of 2.3–3.8 points. For this use, **overestimating is worse than underestimating**. If an angry guest is predicted at 7.5, the hotel never contacts them and loses the chance to fix the problem. If a happy guest is predicted too low, a staff member just reads one extra review. So an MAE of about 0.9 is not good enough on its own, because it hides big errors exactly where they matter. I would use clipped predictions with a generous cut-off (for example, flag everything below 7.5) to catch more unhappy guests, keep stop words so negation is not lost (Task 8), and consider training a classifier for "unhappy vs not" that is tuned for high recall.

---

## References

Asghar, N. (2016). *Yelp dataset challenge: Review rating prediction* (arXiv:1605.05362). arXiv. https://arxiv.org/abs/1605.05362

Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. In *Proceedings of the 45th Annual Meeting of the Association for Computational Linguistics* (pp. 440–447). https://aclanthology.org/P07-1056/

Chai, T., & Draxler, R. R. (2014). Root mean square error (RMSE) or mean absolute error (MAE)? – Arguments against avoiding RMSE in the literature. *Geoscientific Model Development, 7*(3), 1247–1250. https://doi.org/10.5194/gmd-7-1247-2014

Das, S., & Chen, M. (2001). Yahoo! for Amazon: Extracting market sentiment from stock message boards. In *Proceedings of the 8th Asia Pacific Finance Association Annual Conference*. (Cited via Pang et al., 2002.)

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-84858-7

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An introduction to statistical learning: With applications in R* (2nd ed.). Springer. https://doi.org/10.1007/978-1-0716-1418-1

Liu, B. (2012). *Sentiment analysis and opinion mining*. Morgan & Claypool (Synthesis Lectures on Human Language Technologies). https://doi.org/10.1007/978-3-031-02145-9

Nothman, J., Qin, H., & Yurchak, R. (2018). Stop word lists in free open-source software packages. In *Proceedings of Workshop for NLP Open Source Software (NLP-OSS)* (pp. 7–12). https://aclanthology.org/W18-2502/

Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales. In *Proceedings of the 43rd Annual Meeting of the Association for Computational Linguistics* (pp. 115–124). https://aclanthology.org/P05-1015/

Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135. https://doi.org/10.1561/1500000011

Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. In *Proceedings of the 2002 Conference on Empirical Methods in Natural Language Processing* (pp. 79–86). https://aclanthology.org/W02-1011/

Pontiki, M., Galanis, D., Pavlopoulos, J., Papageorgiou, H., Androutsopoulos, I., & Manandhar, S. (2014). SemEval-2014 Task 4: Aspect based sentiment analysis. In *Proceedings of the 8th International Workshop on Semantic Evaluation (SemEval 2014)* (pp. 27–35). https://aclanthology.org/S14-2004/

Riloff, E., Qadir, A., Surve, P., De Silva, L., Gilbert, N., & Huang, R. (2013). Sarcasm as contrast between a positive sentiment and negative situation. In *Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing* (pp. 704–714). https://aclanthology.org/D13-1066/

scikit-learn developers. (n.d.). *sklearn.metrics.r2_score* and *TfidfVectorizer* documentation. Retrieved December 10, 2026, from https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B (Methodological), 58*(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

Wiegand, M., Balahur, A., Roth, B., Klakow, D., & Montoyo, A. (2010). A survey on the role of negation in sentiment analysis. In *Proceedings of the Workshop on Negation and Speculation in Natural Language Processing* (pp. 60–68). https://aclanthology.org/W10-3111/

Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. *Climate Research, 30*(1), 79–82. https://doi.org/10.3354/cr030079
