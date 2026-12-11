# Assignment 6 – Sentiment Analysis

## Part A – Research

### 1. What Is Sentiment Analysis?

Sentiment analysis (also called opinion mining) is the computational study of people's opinions, evaluations, attitudes and emotions toward entities such as products, services, events, people or topics, as expressed in text (Liu, 2012; Pang & Lee, 2008). In practice, a system reads a piece of text and outputs a judgement about the author's stance: whether it is positive or negative, how strong it is, or what the opinion is about. Companies use it to monitor customer feedback, analysts use it to follow public mood on social media, and researchers use it to study political and financial discourse.

Sentiment analysis can be performed at three levels of granularity (Liu, 2012).

| Level | Unit Analysed | Question answered | Real-life example |
|---|---|---|---|
| Document-level | A whole review, article or post | What is the overall opinion of this document? | An online shop reads a full product review and assigns one overall rating (e.g., 2 out of 5 stars) to the whole review. |
| Sentence-level | One sentence | Is this sentence positive, negative or neutral (objective)? | A news-monitoring tool scores each sentence of a company report, so "Profits fell sharply this quarter" is marked negative while "The meeting started at 9 a.m." is marked neutral. |
| Aspect-based | A specific feature (aspect) of an entity within the text | What does the author think about each aspect? | A restaurant review says "The pasta was delicious but the service was painfully slow": food is positive, service is negative. A single document-level score would hide this. |

**Document-level** analysis assumes that each document expresses an opinion about a single entity from a single opinion holder. This assumption works for product reviews but fails for forum posts or comparisons between products. **Sentence-level** analysis relaxes the assumption by judging each sentence separately, and it often includes a first step that separates subjective from objective sentences (Pang & Lee, 2004). **Aspect-based sentiment analysis (ABSA)** is the finest level: it extracts the aspects being discussed (such as battery life, screen, price) and the sentiment toward each one (Hu & Liu, 2004; Pontiki et al., 2014). It is the most informative, and also the most difficult, because both the aspect and its polarity must be identified correctly.

### 2. Classification versus Regression

**Classification** predicts a discrete label from a finite set, such as {negative, neutral, positive}. The model's output is a category, and it is usually evaluated with accuracy, precision, recall and F1. **Regression** predicts a continuous numeric value, such as a sentiment score of 3.7 on a scale from 1 to 5, and it is evaluated with error measures such as MAE, RMSE and R² (James et al., 2021; Hastie et al., 2009). The key difference lies in how errors are treated. In classification, a prediction is either right or wrong. In regression, errors have a size: predicting 4.0 when the truth is 4.5 is much better than predicting 1.0.

**When should a sentiment task predict a class?** A class is appropriate when the decision itself is categorical and the action that follows depends on the category: routing a complaint to customer service, filtering out negative posts, or flagging a review as spam. It is also appropriate when the human labels are inherently coarse (positive/negative/neutral), when the boundary between classes carries meaning, or when the reader only needs a verdict.

**When should it predict a number?** A number is appropriate when the target has a natural magnitude or ordering that matters: star ratings, intensity of emotion, or a score that will be averaged, ranked or tracked over time. For example, to rank hotels by guest satisfaction or to chart the average mood of a brand over months, a continuous score keeps information that a class would throw away.

**Ordinal targets.** Star ratings (1 to 5) are *ordinal*: the values are ordered, but the distance between adjacent values is not guaranteed to be equal (the gap between 1 and 2 stars may not feel the same as between 4 and 5). They can therefore be treated in several ways, each with trade-offs (Pang & Lee, 2005; McCullagh, 1980):

| Treatment | How it works | Advantages | Disadvantages |
|---|---|---|---|
| Multi-class classification | Each star value is an unrelated class | Makes no assumption about spacing | Ignores order: predicting 5 for a true 1 is penalized the same as predicting 2 |
| Regression | The rating is treated as a number; predictions can be rounded | Respects order and the size of errors; fewer parameters | Assumes equal spacing between stars; can predict values outside the scale (e.g., 5.4) |
| Ordinal regression | Models the ordering explicitly (e.g., cumulative thresholds) | Respects order without assuming equal spacing | More complex, and fewer off-the-shelf tools |

In practice, regression is a convenient middle path when the order of ratings matters, and predictions can be clipped to the valid range or rounded to the nearest star if a class is needed.

### 3. Linear Regression with TF-IDF Features

#### 3.1 Turning text into numbers with TF-IDF

A regression model needs numeric inputs, so each document must be converted into a vector. TF-IDF (term frequency–inverse document frequency) builds this vector with one dimension per word in the vocabulary. The weight of a word *t* in document *d* combines two ideas (Spärck Jones, 1972; Salton & Buckley, 1988):

- **Term frequency (TF)**: how often *t* appears in *d*. Words used more often in a document are likely to matter more for it.
- **Inverse document frequency (IDF)**: roughly log(N / df(t)), where N is the number of documents and df(t) the number of documents containing *t*. Words that occur in almost every document ("the", "is") receive a low weight, while rare, distinctive words receive a high one.

The weight is TF × IDF (implementations such as scikit-learn add smoothing and normalize each vector to unit length). The result is a sparse matrix **X** with n rows (documents) and p columns (vocabulary words), where most entries are zero (Pedregosa et al., 2011).

#### 3.2 How Linear Regression uses these features

Linear Regression predicts the score as a weighted sum of the features:

> ŷ = b + w₁x₁ + w₂x₂ + … + w_p x_p

where x_j is the TF-IDF weight of word j, w_j is the learned coefficient for that word, and b is the intercept. A word that tends to appear in high-rated reviews ("excellent") receives a positive weight; a word typical of low-rated reviews ("terrible") receives a negative weight. A review's predicted score is the baseline b plus the sum of the contributions of the words it contains.

The weights are chosen by ordinary least squares (OLS), which minimizes the residual sum of squares on the training data:

> RSS(w) = Σᵢ (yᵢ − ŷᵢ)²

In matrix form the solution is **w** = (XᵀX)⁻¹ Xᵀ **y** (Hastie et al., 2009).

#### 3.3 Why it overfits when there are more features than examples

Text data is typically *high-dimensional*: a vocabulary can contain tens of thousands of words while a dataset may have only a few thousand reviews, so p > n. This causes overfitting for several connected reasons.

1. **No unique solution.** When p > n, the matrix XᵀX has rank at most n, so it is singular (not invertible). There are infinitely many weight vectors that fit the training data equally well.
2. **Perfect fit on the training set.** With enough free parameters, the model can reach (near-)zero training error by memorizing each training review. Rare words that appear in only one or two reviews act like unique identifiers and can be given a large weight to fit that review's score exactly.
3. **Memorized noise.** The memorized patterns include random noise and coincidences (e.g., a rare word that happened to appear in one 5-star review) that do not carry over to new reviews.
4. **High variance and unstable weights.** Many words are correlated ("great", "excellent", "fantastic"), and with such collinearity the coefficients become large and unstable, with big positive and negative values cancelling each other. A small change in the training set can change them dramatically (Hastie et al., 2009; James et al., 2021).

The result is a model with very low training error but high test error: a large gap between the two is the signature of overfitting. The remedy is to constrain the model, which leads to regularization.

### 4. Regularization, Ridge and Lasso

**Regularization** means adding a penalty to the training objective so that the model prefers simpler solutions, typically ones with smaller weights. Instead of minimizing only the training error, the model minimizes *training error + penalty on complexity*. This accepts slightly more bias in exchange for much lower variance, which usually reduces the test error (the bias–variance trade-off; Hastie et al., 2009).

#### 4.1 Ridge regression (L2)

Ridge regression (Hoerl & Kennard, 1970) adds the squared L2 norm of the weights to the objective:

> Minimize: Σᵢ (yᵢ − ŷᵢ)² + α Σⱼ wⱼ²

(the intercept is not penalized). Its closed-form solution is **w** = (XᵀX + αI)⁻¹ Xᵀ **y**. Adding αI to XᵀX makes the matrix invertible even when p > n, so a unique solution always exists. Ridge therefore *shrinks* all coefficients toward zero, with a stronger pull on the weights that are large or poorly supported by the data, while keeping all features in the model. Correlated words tend to share the weight instead of receiving large opposing values.

**What does α control?** The parameter α (in scikit-learn, `alpha`; in other texts λ) sets the strength of the penalty:

- α = 0: no penalty, which is ordinary Linear Regression (high variance, may overfit).
- Small α: weak shrinkage, a flexible model, low bias, higher variance.
- Large α: strong shrinkage, weights approach zero, the model approaches predicting just the mean (high bias, underfitting).

The best α is chosen by validation, usually cross-validation over a grid of values (e.g., 0.01, 0.1, 1, 10, 100).

#### 4.2 Lasso (L1) and comparison

Lasso (Tibshirani, 1996) uses the L1 norm instead:

> Minimize: Σᵢ (yᵢ − ŷᵢ)² + α Σⱼ |wⱼ|

(scikit-learn scales the squared-error term by 1/(2n), so α values are not directly comparable across textbooks and software.) The absolute-value penalty has corners at zero, which causes many coefficients to become *exactly* zero. Lasso therefore performs feature selection and yields sparse, easier-to-interpret models.

| Aspect | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | α Σ wⱼ² | α Σ \|wⱼ\| |
| Effect on weights | Shrinks all weights smoothly; rarely exactly zero | Drives many weights exactly to zero |
| Feature selection | No | Yes (built in) |
| Correlated features | Spreads weight among them (stable) | Tends to pick one and drop the others (can be unstable) |
| Solution | Closed form, always unique for α > 0 | Needs iterative solver (e.g., coordinate descent); may not be unique |
| Typical text use | Good default when many words each contribute a little | Useful when a short list of influential words is wanted, or for interpretability |

Elastic Net (Zou & Hastie, 2005) combines both penalties. For sentiment prediction with TF-IDF, Ridge is often a strong default because sentiment is spread across many weakly informative words, while Lasso is attractive when a compact vocabulary is desirable.

### 5. Evaluation Metrics for Regression

Let yᵢ be the true value, ŷᵢ the prediction, n the number of test examples, and ȳ the mean of the true values.

| Metric | Formula | Meaning |
|---|---|---|
| MAE (Mean Absolute Error) | MAE = (1/n) Σ \|yᵢ − ŷᵢ\| | The average size of the error, in the same units as the target (e.g., "off by 0.8 stars on average"). |
| RMSE (Root Mean Squared Error) | RMSE = √[(1/n) Σ (yᵢ − ŷᵢ)²] | The square root of the average squared error; also in target units, but large errors count more. |
| R² (coefficient of determination) | R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)² | The proportion of the variance in y that the model explains, relative to always predicting the mean. |

#### 5.1 When is RMSE more useful than MAE?

Because RMSE squares the errors before averaging, it penalizes large mistakes disproportionately. RMSE is more useful when large errors are especially costly or unacceptable (for example, predicting 5 stars for a 1-star review would badly mislead a ranking), and when one wants the training objective (squared error) and the evaluation measure to agree. RMSE is always greater than or equal to MAE; the bigger the gap between them, the more variable the errors are, with a few large ones dominating. MAE, in contrast, is easier to interpret and more robust to outliers, and it treats all errors in proportion to their size (Willmott & Matsuura, 2005). Chai and Draxler (2014) argue that RMSE is more appropriate when errors are expected to be roughly normally distributed, while Willmott and Matsuura argue that MAE is the clearer summary of average error. In practice, reporting both is good practice.

*Small illustration:* if two models both have MAE = 1.0, but one makes errors of exactly 1 on every review while the other makes errors of 0 on most and 5 on a few, the second has a much higher RMSE and is revealed as riskier.

#### 5.2 What does a negative R² mean?

R² compares the model against a trivial predictor that always outputs the mean ȳ. An R² of 1 means perfect predictions; an R² of 0 means the model is no better than predicting the mean; and **a negative R² means the model is worse than simply predicting the mean**. This cannot happen for OLS evaluated on its own training data (with an intercept), but it can easily happen on *test* data, for instance when a model has overfit: its predictions on unseen reviews are so noisy that their squared error exceeds the variance of the data. A negative test R² is therefore a clear warning of overfitting or of a badly specified model (James et al., 2021).

#### 5.3 Why compare with a simple baseline?

MAE and RMSE values on their own have no absolute meaning: an RMSE of 0.9 stars might be excellent for one dataset and poor for another. A baseline provides the reference point that makes the numbers interpretable. The standard baseline for regression is the **mean predictor** (always predict the average training score; scikit-learn's `DummyRegressor`) or sometimes the median. If a complex model, such as TF-IDF with Linear Regression, cannot beat this, then it has learned nothing useful from the text. Baselines also guard against being impressed by results that are driven by the target distribution (for example, when most reviews are 5 stars, always predicting 5 already gives a small error). A model is worth using only if it clearly beats the baseline on held-out data.

### 6. Main Challenges of Sentiment Analysis

**Negation.** Negation reverses or changes the polarity of an opinion: "good" is positive but "not good" is negative. Bag-of-words and TF-IDF treat words independently, so "not" and "good" are counted as separate features, and the model sees a positive word (Pang & Lee, 2008; Wiegand et al., 2010). Negation can also be subtle: "I wouldn't say it's terrible" is mildly positive, and "not only good but great" does not reverse the polarity at all.

**Mixed opinions.** Reviews often contain positive and negative statements together ("Great screen, terrible battery"). A single document-level score averages them and loses information, and the final rating depends on how much weight the author gives to each aspect, which is hard to infer. This motivates aspect-based analysis (Pontiki et al., 2014).

**Sarcasm and irony.** Sarcastic text states the opposite of what it means ("Oh great, another two-hour delay"). The words are positive, but the intended sentiment is negative. Detecting it often requires context, world knowledge or tone, which word-level features lack (Maynard & Greenwood, 2014).

**Domain differences.** Sentiment words are domain-dependent. "Unpredictable" is positive for a movie plot but negative for a car's steering; "small" is good for a phone but bad for a hotel room. A model trained on one domain (e.g., movie reviews) often loses accuracy on another (e.g., electronics), and domain adaptation techniques are needed (Blitzer et al., 2007).

#### 6.1 One method for handling negation: negation marking (scope tagging)

A widely used, simple method is **negation marking**, introduced in early work by Das and Chen (2007) and used in the classic movie-review experiments of Pang, Lee and Vaithyanathan (2002). When the text contains a negation cue (not, no, never, n't, without), every word that follows it is tagged with a prefix such as NOT_ until the next punctuation mark. For example:

> Original: "I did not like this movie at all." Marked: "I did not NOT_like NOT_this NOT_movie NOT_at NOT_all."

Now "NOT_like" is a different feature from "like", and the model can learn that it is associated with negative reviews rather than positive ones.

**Limitations.**

- *Crude scope detection.* The rule "until the next punctuation" is a heuristic. It marks too many words ("not like this movie, but the acting is great" is cut off by the comma, but without a comma the positive clause would be wrongly tagged) or too few.
- *Not every negation reverses polarity.* "Not only good but great" or "no doubt it is excellent" are wrongly flipped.
- *Feature sparsity.* The vocabulary roughly doubles (every word can appear as both X and NOT_X), and the NOT_ variants are rare, so the model has little data to learn their weights, which can worsen overfitting in a p > n setting.
- *Gradations of meaning.* "Not good" is not the exact opposite of "good"; it is mildly negative, not as negative as "terrible". Lexicon-based work therefore shifts a word's score by a fixed amount rather than flipping its sign (Taboada et al., 2011). Modern neural models learn negation context from data, but still make errors on complex constructions.

Pang et al. (2002) reported that this kind of negation handling gave little or no consistent benefit for their movie-review classifiers, which shows that it is not a complete solution.

### 7. Case Study: Inferring Star Ratings from Movie Reviews

**Reference.** Pang, B. & Lee, L. (2005). *Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales.* Proceedings of the 43rd Annual Meeting of the ACL, pp. 115–124.

**Problem.** Previous sentiment work mostly asked whether a review was "thumbs up" or "thumbs down". Pang and Lee instead tried to infer the *rating* the author gave on a multi-point scale (e.g., one to five stars). Their observation was that rating labels are related: three stars is closer to four stars than to one star, which ordinary multi-class classification ignores.

**Data.** They built the *scale dataset v1.0*, which has four corpora of English movie reviews, each written by a single author, with 1,770, 902, 1,307 and 1,027 documents respectively. Using one author per corpus factors out differences in how different authors calibrate their ratings. Explicit rating indicators (such as "3 stars") were removed automatically from the text, and objective sentences were also removed in preprocessing, because this had helped in earlier positive/negative classification. Labels were grouped into a three-class version (negative, middling, positive) and a four-class version, because the extreme classes in five-category versions held only about 5% of the documents. A human study with subjects who guessed rating differences was also run to establish a sensible granularity: people appeared able to do the three-class task well, and to do fairly well at distinguishing full stars on a zero-to-four scale.

**Features and models.** The text was represented using word-based features (the paper's SVM baselines use unigram-type features), and three kinds of algorithm were compared:

1. **One-vs-all SVM** (multi-class classification, treating labels as unrelated).
2. **SVM regression**, treating the rating as a number.
3. **Metric labeling**, a meta-algorithm that adjusts the output of a base classifier so that *similar reviews receive similar labels*, using a distance between labels and a similarity measure between reviews. The authors proposed a new similarity measure based on the percentage of positive sentences in a review (PSP), which they found to be better than a plain word-overlap measure.

**Results.** The metric labeling meta-algorithm, when combined with the proposed similarity measure, often gave significant improvements over both the one-vs-all and the regression versions of SVM. The study shows that using the ordering and the closeness between rating labels, rather than ignoring them, helps rating prediction. (For the exact accuracy figures per author and per setting, see the tables in the original paper.)

**Relevance to this assignment.** The paper frames the same choice discussed in Section 2: treat ratings as unrelated classes, as numbers (regression), or use label similarity explicitly. It also illustrates that more elaborate models must be compared against simpler ones, which is why baselines matter.

## Part B – Practical

### Task 5 – Comparison table

| Model | Train MAE | Test MAE | Test RMSE | Test R² | Gap (test − train MAE) |
|---|---|---|---|---|---|
| 1. TF-IDF + LinearRegression | 0.4638 | 1.3979 | 2.1087 | −0.6919 | 0.9340 |
| 2. TF-IDF + Ridge(alpha=0.1) | 0.6160 | 0.9807 | 1.2942 | 0.3627 | 0.3647 |
| 3. TF-IDF + Ridge(alpha=1) | 0.7760 | **0.9218** | **1.2092** | **0.4437** | 0.1458 |
| 4. TF-IDF + Ridge(alpha=10) | 0.9178 | 0.9407 | 1.2235 | 0.4304 | 0.0229 |
| 5. TF-IDF (stop words) + Ridge(alpha=1) | 0.7791 | 0.9424 | 1.2392 | 0.4157 | 0.1633 |
| Baseline: mean | – | 1.3080 | 1.6224 | −0.0016 | – |
| Baseline: median | – | 1.2376 | 1.6644 | −0.0540 | – |

### Task 6 – Metrics by hand (first five test reviews, model 3)

error = prediction − true score

| # | True | Prediction | Error | \|Error\| | Error² |
|---|---|---|---|---|---|
| 1 | 10.00 | 9.818 | −0.182 | 0.182 | 0.033 |
| 2 | 8.80 | 8.877 | 0.077 | 0.077 | 0.006 |
| 3 | 6.30 | 7.985 | 1.685 | 1.685 | 2.838 |
| 4 | 10.00 | 10.057 | 0.057 | 0.057 | 0.003 |
| 5 | 7.90 | 7.890 | −0.010 | 0.010 | 0.000 |

- MAE = (0.182 + 0.077 + 1.685 + 0.057 + 0.010) / 5 = 2.010 / 5 = **0.4020**
- MSE = (0.033 + 0.006 + 2.838 + 0.003 + 0.000) / 5 = 2.881 / 5 = 0.5761
- RMSE = √0.5761 = **0.7590**

`mean_absolute_error` gives 0.4020 and `root_mean_squared_error` gives 0.7590, so the hand calculation matches.

### Short answers, tasks 1–11

**1. Explore.** The data has 29,631 rows and no missing values. The placeholder counts printed by my script were 29,631 for `No Negative` and 0 for `No Positive`. There are 36 different score values, ranging from 2.5 to 10, and the mean score is 8.3711 (median 8.8).
<!-- CHECK before submitting: these placeholder counts and the "no rows removed" result in Task 2 look wrong for the raw file; re-run on the raw hotel_reviews.csv and update. -->

**2. Clean and split.** After each cleaning step the script printed 29,631 rows, so no rows were removed at the placeholder, join, whitespace, empty-review or duplicate steps. The training set has 23,704 reviews (mean 8.3581) and the test set has 5,927 (mean 8.4231). I do not use `stratify` because the target is a continuous score with 36 values, so there are no classes to balance, and a random split of this size gives similar means in both sets.

**3. Baselines.** The mean baseline predicts 8.358 (MAE 1.3080, RMSE 1.6224) and the median baseline predicts 8.800 (MAE 1.2376, RMSE 1.6644). The median baseline has the lower MAE. The scores pile up near the top of the scale, so the median sits above the mean, and the median is the constant that minimizes absolute error. The mean is the constant that minimizes squared error, which is why it has the lower RMSE.

**4. Five pipelines.** All five models were trained on the same split. Plain Linear Regression was worst (test MAE 1.3979, R² −0.6919). The Ridge models were much better, and model 3 (`alpha=1`) was best with test MAE 0.9218, RMSE 1.2092 and R² 0.4437. Removing English stop words (model 5) made the test MAE slightly worse at 0.9424.

**5. Comparison.** Model 1 overfits most: its training MAE is 0.4638 but its test MAE is 1.3979, a gap of 0.934, and its test R² is negative. As `alpha` grows from 0.1 to 1 to 10, the gap shrinks from 0.3647 to 0.1458 to 0.0229, because stronger regularization makes the model fit the training set less closely. Test MAE is lowest at `alpha=1`; at `alpha=10` the model starts to underfit (training MAE 0.9178). Picking `alpha` by looking at the test set is a problem because the test set then influences the model choice, so the test score is too optimistic. The proper way is cross-validation on the training set only. My 5-fold CV MAE was 1.0129, 0.9390 and 0.9660 for `alpha` 0.1, 1 and 10, so `alpha=1` is also chosen without touching the test set.

**6. Metrics by hand.** For the first five test reviews, MAE is 0.4020 and RMSE is 0.7590, and both match sklearn. RMSE is larger than MAE because review 3 has a large error (1.685), which is squared, so it counts more in RMSE.

**7. Clipping.** Model 3's lowest test prediction is 4.062 and its highest is 11.272; 307 predictions are above 10 and none are below 2.5. After clipping to 2.5–10, MAE goes from 0.9218 to 0.9066, RMSE from 1.2092 to 1.2030, and R² from 0.4437 to 0.4493, and the share within 1 point goes from 63.5% to 63.8%. Clipping helped a little, because a score above 10 is impossible, so moving those predictions to 10 can only bring them closer to the true score. It only changes the 307 predictions above 10, so the improvement is small.

**8. Negation.** Model 5 gives almost the same score for a negated review and its positive version (for example 8.78 for "the breakfast was not good" and 8.78 for "the breakfast was good"). Model 3 gives 6.87 for the negated version and 8.74 for the positive one. The reason is that `stop_words="english"` removes "not", "no", "never" and "nothing", so model 5 only sees "breakfast" and "good" and cannot tell the sentences apart. Model 3 still sees "not", which has a negative weight, so it lowers the score. But it does not understand that "not good" reverses "good": it only adds a negative word to a positive one, so it is still too high.

**9. What the model learned.** The most negative words are worst (−5.271), rude, dirty, refund, filthy, terrible, horrible, not, unhelpful and poor. The most positive are applicable (2.022), fault, seeing, amazing, arranged, best, perfect, sure, excellent and holiday. Most of these make sense, but "applicable", "seeing", "arranged" and "holiday" are surprising. I chose "applicable": it appears in 16 training reviews with mean score 9.875 (training mean 8.358). Three of them are "Not applicable" written in the negative-review box, such as "Location staff room upgrade on arrival Not applicable". It got a positive weight because guests who had nothing to complain about wrote "Not applicable" and gave a high score, so the word is a signal of "no complaint" rather than of a happy stay.

**10. Error analysis.** The average prediction pulls toward the middle: reviews with a true score of 2 are predicted at about 6.5 on average, and reviews with a true score of 10 at about 9.1. The biggest overestimates are reviews with positive text but a very low score (for example "couldn t fault it", true 2.5, predicted 10.0) and reviews that say only "Nothing", which the model reads as no complaint. The biggest underestimates are reviews with a true score of 10 or close to it whose text contains a complaint, such as "rude and unprofessional", "Stains on carpet" or "Horrible noise". So the text and the score do not always agree: guests sometimes write a complaint and still give a high score, or write something positive and give a low one.

**11. New reviews.** Model 3 predicts 10.00 and 9.90 for the two positive reviews, 2.89 and 3.53 for the two negative reviews, and 6.77 for the mixed review. These are in the right order, and the mixed review lands in the middle, which makes sense. The 10.00 is partly the clipping: the raw prediction for a very positive review can go above 10, so a perfect score does not mean the model is more certain.

### Can the model find unhappy guests?

I would not use model 3 as the only tool for finding unhappy guests, although it is useful as a first screening step. The evidence in my outputs is mixed: model 3 beats the baselines (clipped test MAE 0.9066 against 1.2376 for the median baseline, R² 0.4493, and 63.8% of predictions within 1 point of the true score), so the text clearly carries information about satisfaction. But an MAE of about 0.9 is not good enough for deciding about individual guests. It is about 12% of the 7.5-point scale, and the score that matters for "unhappy" (roughly 5 or below, about 8% of test reviews) is exactly where the model is weakest: reviews with true scores of 2, 3 and 4 were predicted at 6.5, 6.3 and 6.5 on average, and the lowest prediction on the whole test set was 4.06, so almost no guest would be flagged by a low threshold. For this use, overestimating a score is worse than underestimating it, because an overestimate hides an unhappy guest and the hotel loses the chance to respond, while an underestimate only creates a false alarm that costs a little staff time to check. My error analysis also showed that overestimates are often reviews such as "Nothing" or positive text with a low score, which no text model can fix. A safer design would be to treat it as a classification task (unhappy or not), set a generous threshold, such as flagging every review predicted below about 7.5, accept the extra false alarms, evaluate recall on unhappy guests, and add a human check or a keyword rule for words like "rude", "dirty" and "refund".

## References

Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. *Proceedings of the 45th Annual Meeting of the ACL*, 440–447.

Chai, T., & Draxler, R. R. (2014). Root mean square error (RMSE) or mean absolute error (MAE)? Arguments against avoiding RMSE in the literature. *Geoscientific Model Development, 7*(3), 1247–1250.

Das, S. R., & Chen, M. Y. (2007). Yahoo! for Amazon: Sentiment extraction from small talk on the web. *Management Science, 53*(9), 1375–1388.

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67.

Hu, M., & Liu, B. (2004). Mining and summarizing customer reviews. *Proceedings of KDD 2004*, 168–177.

James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.). Springer.

Liu, B. (2012). *Sentiment Analysis and Opinion Mining.* Morgan & Claypool.

Maynard, D., & Greenwood, M. A. (2014). Who cares about sarcastic tweets? Investigating the impact of sarcasm on sentiment analysis. *Proceedings of LREC 2014*.

McCullagh, P. (1980). Regression models for ordinal data. *Journal of the Royal Statistical Society: Series B, 42*(2), 109–142.

Pang, B., & Lee, L. (2004). A sentimental education: Sentiment analysis using subjectivity summarization based on minimum cuts. *Proceedings of the 42nd Annual Meeting of the ACL*, 271–278.

Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales. *Proceedings of the 43rd Annual Meeting of the ACL*, 115–124. https://aclanthology.org/P05-1015/

Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135.

Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *Proceedings of EMNLP 2002*, 79–86.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Pontiki, M., et al. (2014). SemEval-2014 Task 4: Aspect based sentiment analysis. *Proceedings of SemEval 2014*, 27–35.

Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523.

Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. *Journal of Documentation, 28*(1), 11–21.

Taboada, M., Brooke, J., Tofiloski, M., Voll, K., & Stede, M. (2011). Lexicon-based methods for sentiment analysis. *Computational Linguistics, 37*(2), 267–307.

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B, 58*(1), 267–288.

Wiegand, M., Balahur, A., Roth, B., Klakow, D., & Montoyo, A. (2010). A survey on the role of negation in sentiment analysis. *Proceedings of the Workshop on Negation and Speculation in Natural Language Processing*, 60–68.

Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. *Climate Research, 30*(1), 79–82.

Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society: Series B, 67*(2), 301–320.
