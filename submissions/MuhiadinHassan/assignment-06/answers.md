# Assignment 6 – Sentiment Analysis

## Part A – Research

### 1. Sentiment analysis

Sentiment analysis uses computational methods to identify opinions, attitudes, or emotional polarity expressed in language. **Document-level** analysis gives a whole review one sentiment result: a hotel might classify “The room was clean and the staff were kind” as positive. **Sentence-level** analysis assigns a result to each sentence, so in “The location was excellent, but the room was noisy,” the first can be positive and the second negative. **Aspect-based** analysis identifies the subject being evaluated and its sentiment, such as *location: positive*, *room: negative*, and *staff: positive*. The aspect view is more useful when a business needs to know what to improve rather than only whether a review is overall good or bad.

### 2. Classification and regression

Classification predicts a member of a set of categories, for example positive, neutral, or negative. Regression predicts a numerical quantity, such as a review score of 8.4. Star ratings are ordinal: the order matters, but the distance between neighboring scores may not represent equal differences in satisfaction. A system can treat them as classes when exact rating categories are the goal, or as regression targets when the magnitude of an error matters and fractional predictions are useful; ordinal classification is another option that explicitly preserves ordered categories.

### 3. Linear Regression with TF-IDF

TF-IDF maps a review to a sparse numerical vector whose coordinates represent words or n-grams; frequent terms within one review receive weight, while terms common across many reviews are downweighted. Linear Regression computes a score as an intercept plus the weighted sum of those feature values. When the vocabulary has more dimensions than there are training examples, many different coefficient vectors can fit the training data similarly; rare words may receive extreme weights and memorize noise. This is a high-dimensional setting in which unregularized least squares can fit training data closely but generalize poorly.

### 4. Regularization: Ridge and Lasso

Regularization adds a penalty to the training objective so that large or complex coefficients are discouraged. Ridge uses an L2 penalty, minimizing squared prediction error plus `alpha * sum(coefficient²)`; it shrinks coefficients toward zero, and larger `alpha` means stronger shrinkage. Lasso uses an L1 penalty, `alpha * sum(abs(coefficient))`, which can force some coefficients exactly to zero and therefore perform feature selection. Ridge usually spreads weight across correlated words; Lasso may choose only some of them. Either can underfit if its penalty is too strong, so `alpha` should be selected on validation data or by cross-validation within the training set.

### 5. Regression metrics and baselines

For true values (y_i), predictions (hat y_i), and (n) examples:

- **MAE:** \(\frac{1}{n}\sum_i |y_i-\hat y_i|\), the average absolute error in score points.
- **RMSE:** \(\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2}\), which penalizes large errors more strongly because errors are squared.
- **R²:** \(1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}\), comparing squared error with predicting the test-set mean. R² can be negative when the model is worse than that constant reference predictor.

RMSE is especially informative when a few large mistakes are costly. A baseline such as the training mean or median provides a simple reference: without it, an apparently low model error may still be no better than a prediction that ignores the text. The median minimizes absolute error on a dataset, while the mean minimizes squared error, so they provide natural comparisons for MAE and RMSE respectively.

### 6. Sentiment-analysis challenges

Negation changes polarity (“not clean”), and a bag of word features can treat *clean* as positive while missing the scope of *not*. Mixed reviews can praise the staff but criticize the room, so one overall label hides actionable differences. Sarcasm can reverse literal wording (“What a wonderful room—if you enjoy a broken heater”), requiring context and often world knowledge. Domain differences also matter: *unpredictable* may be negative for a hotel but positive for a novel. One simple way to handle negation is to attach a `NOT_` prefix to tokens within a short window after a negator, so `not good` becomes `NOT_good`. This can preserve some local scope, but it misses long-distance or complex scope, double negation, and cases where the same phrase has a different meaning by domain.

### 7. Case study: predicting hotel ratings from text

Kusunoki, Kamei, and Morimoto (2024) studied overall-rating prediction using Japanese hotel reviews from Rakuten Travel (2014–2019). Their older-period training corpus included 313,891 reviews, with text and overall/category ratings; their newer-period test set contained 10,000 reviews. They represented review text with averaged 1,024-dimensional Japanese BERT vectors and added category sentiment-polarity features derived from a category-specific lexicon, or predicted category-rating features. They compared BERT-only inputs with sentiment and category-rating combinations using multinomial logistic regression to predict one of five discrete ratings. In their first experiment, the best combination, BERT plus predictions for the six category reviews, achieved 0.5888 accuracy and 0.7420 RMSE, compared with 0.5837 accuracy and 0.7436 RMSE for BERT alone; after balancing the training ratings, the combination reached 0.5472 accuracy and 0.8022 RMSE versus 0.5382 and 0.8170 for BERT alone. The task is **review-level rating prediction**, framed as ordinal-like multiclass classification rather than continuous regression. Their results also show that score imbalance and text-rating disagreement matter when interpreting model performance.

## Part B – Practical

The cleaning values below were generated from the 515K European Hotel Reviews dataset. The regression script uses `test_size=0.2` and `random_state=7`, but training its five models on all 503,218 cleaned reviews did not finish in this environment. The metric cells and model-specific observations must be filled from a completed run; `output.txt` records the cleaning output and this limitation rather than inventing regression results.

### Task 5: Model comparison

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| TF-IDF + LinearRegression | Run regression script | Run regression script | Run regression script | Run regression script |
| TF-IDF + Ridge (alpha=0.1) | Run regression script | Run regression script | Run regression script | Run regression script |
| TF-IDF + Ridge (alpha=1) | Run regression script | Run regression script | Run regression script | Run regression script |
| TF-IDF + Ridge (alpha=10) | Run regression script | Run regression script | Run regression script | Run regression script |
| TF-IDF + English stop words + Ridge (alpha=1) | Run regression script | Run regression script | Run regression script | Run regression script |

### Task 6: Hand calculation

The script prints the first five model-3 test reviews, predictions, errors, squared errors, and the hand-computed MAE/RMSE followed by the scikit-learn check after it completes. These must be inserted here from the resulting `output.txt`.

### Tasks 1–11: Findings

1. **Explore.** The input contains 515,738 rows and has missing entries in some text/nationality fields; the script reports per-column missing counts. There are 127,890 `No Negative` and 35,946 `No Positive` placeholders. Reviewer scores have 37 distinct values, a mean of 8.3951, and a range from 2.5 to 10.

2. **Clean and split.** The script removes rows where both review fields are placeholders, converts each remaining placeholder to blank before joining the two text fields, normalizes whitespace, drops empty reviews, and removes duplicate review/score pairs; the row counts after each operation are printed. The regression script uses a random 80/20 split with seed 7 and prints both set sizes and means. Stratification is intended for discrete classes; a continuous score is not directly stratifiable without arbitrary bins.

3. **Baselines.** The script reports test MAE/RMSE for the training-mean and training-median predictions, but those results were not computed here. The median minimizes the sum of absolute deviations on the training data; test-set rankings depend on how the test scores are distributed.

4. **Five pipelines.** Each model uses the same split and `(1, 2)` TF-IDF n-grams with `min_df=2`; the fifth also removes English stop words. The script prints training MAE, test MAE, RMSE, and R²; fill the comparison table from a completed run.

5. **Comparison and tuning.** The most overfit model and the observed gap changes require the metrics from the completed run. Increasing Ridge `alpha` generally shrinks coefficients and may narrow the gap, although overly large values may worsen both training and test fit. Selecting alpha after repeatedly checking the test set leaks information from the final evaluation; instead, use cross-validation or a separate validation set within training data, then evaluate the selected model on the test set once.

6. **Metrics by hand.** The script prints five signed errors, their absolute and squared values, and manually computes MAE and RMSE. It then checks those values against `mean_absolute_error` and `root_mean_squared_error`; copy the matching figures from the completed output.

7. **Clipping.** Raw minimum and maximum predictions and clipped metrics are printed when the script completes. Since valid labels are between 2.5 and 10, clipping removes impossible values and may improve metrics for out-of-range predictions, but it can also leave predictions unchanged or increase error when an out-of-range value was closer to the actual score; compare the printed metrics to decide what happened here.

8. **Negation.** The script compares Ridge(alpha=1) with and without English stop-word filtering on three original negated examples. English stop words include `not`; removing it can erase a crucial polarity reversal, though model predictions also depend on the remaining words and learned feature weights. Interpret the actual prediction differences after running it.

9. **Learned weights.** The script prints the ten most negative and positive coefficients and examples from training that contain a selected feature. A coefficient indicates an association conditional on the other features in this linear model, not a causal effect; explain the selected word using the three printed reviews, since no coefficient results were generated here.

10. **Error analysis.** The script groups clipped predictions by rounded true score and prints five largest overestimates and underestimates. Use the completed output to describe whether predictions tend toward the middle and the patterns in the extreme errors. Text and score do not always agree: a reviewer may mention a good location but give a low score because of another issue, or leave a positive score with little text.

11. **New reviews.** Five new positive, negative, and mixed hotel reviews and their clipped model-3 predictions are printed at the end of the completed run. Interpret any surprising estimate as a limitation of lexical TF-IDF: it does not fully represent negation scope, contrast, sarcasm, or the relative importance of each complaint.

### Operational question

Model 3 may be a useful first-pass triage tool, but I cannot conclude from this incomplete run whether it reaches an MAE near 0.9 or whether that is adequate. Even at 0.9, an average error of less than one point on a 2.5–10 scale could hide missed unhappy guests, so the hotel should also measure low-score recall and precision on validation data. For finding unhappy guests, underestimating scores is safer for recall because it flags potential dissatisfaction, while excessive false alarms cost staff time; use the model to support staff review rather than making consequential decisions automatically.

## References

1. Kusunoki, Z., Kamei, S., & Morimoto, Y. (2024). “Overall Rating Prediction from Review Texts using Category-oriented Japanese Sentiment Polarity Dictionary.” *International Journal of Networking and Computing*, 14(1), 93–104. [https://doi.org/10.15803/ijnc.14.1_93](https://doi.org/10.15803/ijnc.14.1_93)
2. Liu, J. (2017). “515K Hotel Reviews Data in Europe.” Kaggle dataset; mirrored on Hugging Face at [Dricz/515k-Hotel-Reviews-In-Europe](https://huggingface.co/datasets/Dricz/515k-Hotel-Reviews-In-Europe).
3. scikit-learn developers. “Ridge.” [https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
4. scikit-learn developers. “Linear Models: Ridge and Lasso.” [https://scikit-learn.org/stable/modules/linear_model.html](https://scikit-learn.org/stable/modules/linear_model.html)
5. scikit-learn developers. “Regression Metrics.” [https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics)
