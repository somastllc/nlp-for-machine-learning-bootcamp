# Assignment 6 – Sentiment Analysis

**Student:** Eng-Saacid  
**Project:** Hotel Review Score Prediction

# Part A – Research

## 1. Definition and levels of sentiment analysis

Sentiment analysis is a Natural Language Processing (NLP) task that identifies and analyzes opinions, attitudes, and emotional evaluations expressed in text. A system may determine whether a review is positive, negative, or neutral, or estimate a more detailed opinion score. It is used in customer feedback analysis, product monitoring, service improvement, and social-media analysis (Pang & Lee, 2008; Liu, 2012).

| Level | Meaning | Real-life example |
|---|---|---|
| Document-level | Assigns an overall sentiment to an entire document, such as a complete review. | A hotel receives the review “The room was clean, the staff were kind, and I enjoyed my stay.” The system labels the whole review positive. |
| Sentence-level | Determines the sentiment expressed by each sentence separately. | In “The room was comfortable. However, breakfast was disappointing,” the first sentence is positive and the second is negative. |
| Aspect-based | Identifies specific subjects or aspects and the sentiment attached to each one. | “The location was excellent, but the bathroom was dirty.” The system identifies location: positive; bathroom: negative. |

Document-level analysis gives a broad summary, while sentence-level and aspect-based analysis preserve more detail. Aspect-based analysis is particularly useful when one review evaluates several parts of a service differently (Hua et al., 2024).

## 2. Classification and regression

Classification predicts a category or class. For example, a review may be classified as positive, neutral, or negative. Regression predicts a numerical quantity, such as a review score of 7.8 or an expected customer-satisfaction score.

The correct choice depends on the question being asked. If a business only needs to know whether a review is negative, classification is suitable. If it needs to estimate the score a reviewer is likely to give, regression is appropriate.

Star ratings are ordinal because their order matters: five stars indicate a more positive rating than four stars. However, the distance between adjacent stars is not guaranteed to represent exactly the same psychological difference. They can be treated as classification labels when predicting an exact star category, or as numerical regression targets when an approximate score and error distance are useful. The modelling choice should reflect the business objective and the assumptions made about the scale.

## 3. Linear Regression with TF-IDF and overfitting

TF-IDF converts review text into numerical features. A term receives a higher weight when it is important in a particular review but not common across all reviews. With unigrams and bigrams, the vocabulary can include individual words such as “clean” and two-word phrases such as “very clean.”

Linear Regression learns one coefficient for each feature. Its prediction can be represented as:

\[
\hat{y}=\beta_0+\beta_1x_1+\beta_2x_2+\cdots+\beta_px_p
\]

Here, \(x_j\) is a TF-IDF feature, \(\beta_j\) is its learned coefficient, and \(\hat y\) is the predicted review score. Positive coefficients push predictions upward, while negative coefficients push them downward.

Text data often has thousands of possible word and phrase features. When the number of features is larger than the number of training examples, many different coefficient combinations can fit the training data closely. Rare terms and accidental patterns can receive extreme coefficients, producing very low training error but worse performance on unseen reviews. This is overfitting: the model learns details specific to the training sample instead of general patterns (Hastie, Tibshirani, & Friedman, 2009).

## 4. Regularization, Ridge and Lasso

Regularization reduces model complexity by adding a penalty to the training objective. Instead of minimizing prediction error alone, the algorithm also discourages excessively large coefficients.

Ridge regression uses an L2 penalty:

\[
\text{Ridge objective} =
\sum_{i=1}^{n}(y_i-\hat y_i)^2
+\alpha\sum_{j=1}^{p}\beta_j^2
\]

Ridge shrinks coefficients toward zero but normally does not make them exactly zero. This is useful when many text features contribute small amounts of information. In scikit-learn, `alpha` controls the strength of the penalty: a larger value applies stronger shrinkage, while a smaller value behaves more like ordinary Linear Regression. If alpha is too large, the model may underfit.

Lasso uses an L1 penalty:

\[
\text{Lasso objective} =
\sum_{i=1}^{n}(y_i-\hat y_i)^2
+\alpha\sum_{j=1}^{p}|\beta_j|
\]

The main practical difference is that Lasso can force some coefficients to exactly zero, performing a form of feature selection. Ridge generally retains all features but reduces their magnitudes. Neither method guarantees better performance in every dataset; the regularization strength should be selected using validation data or cross-validation (Hastie et al., 2009; Friedman, Hastie, & Tibshirani, 2010).

## 5. Regression evaluation metrics and baselines

Let \(y_i\) be the true score, \(\hat y_i\) the predicted score, and \(n\) the number of observations.

**Mean Absolute Error (MAE)** is the average absolute difference between true and predicted values:

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]

MAE is easy to interpret because it uses the same units as the target. An MAE of 0.9 means that predictions are off by 0.9 score points on average.

**Root Mean Squared Error (RMSE)** is the square root of the average squared error:

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

RMSE penalizes large errors more strongly than MAE. It is especially useful when very inaccurate predictions are particularly costly, such as when a severely unhappy guest is predicted to be highly satisfied.

**Coefficient of determination (\(R^2\))** compares the model with a predictor that always predicts the mean of the true target values:

\[
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}
{\sum_{i=1}^{n}(y_i-\bar y)^2}
\]

An \(R^2\) of 1 represents perfect predictions. A value of 0 means the model performs like the mean-prediction reference under this metric. A negative value means it performs worse than that reference on the evaluated data (scikit-learn, R² documentation).

A baseline is necessary because a model's error has little meaning without a simple point of comparison. The training-mean and training-median baselines show whether using review text provides useful predictive information beyond predicting a constant score. The training-set statistic must be used for the test predictions to avoid using test targets to construct the baseline.

RMSE is more sensitive to outliers than MAE because errors are squared before averaging. MAE is usually easier to explain to non-technical users, while RMSE highlights occasional large mistakes.

## 6. Main challenges in sentiment analysis

**Negation:** Words such as “not,” “never,” and “hardly” can reverse the meaning of an opinion. “The room was clean” is positive, while “The room was not clean” is negative. A simple method is to preserve negation words and include bigrams, so phrases such as “not clean” can become separate features. Another method is to mark words within a short scope after a negation, for example `NOT_clean`. A limitation is that negation scope is not always short or straightforward; “I do not think the room was particularly clean” requires more context than a fixed window.

**Mixed opinions:** A review can praise the location while criticizing the staff. A single overall label or score may hide these differences. Aspect-based sentiment analysis can separate opinions by service component.

**Sarcasm:** Sarcasm uses words whose literal meaning may differ from the intended opinion. “Wonderful service—I waited two hours” contains a positive word but communicates dissatisfaction. Detecting sarcasm often requires context, background knowledge, or clues beyond individual words (Chen et al., 2024).

**Domain differences:** A word can have different meanings in different areas. “Cold” may be positive when describing a refreshing drink but negative when describing hotel staff. Models trained on one domain may not transfer reliably to another. A systematic review of aspect-based sentiment analysis also identifies domain and dataset mismatch as continuing research challenges (Hua et al., 2024).

## 7. Case study: predicting hotel review ratings from text

Nikolić, Stojanović, and Marjanović (2026) studied hotel rating prediction using Booking.com reviews. Their dataset initially contained 26,675 reviews from 819 hotels; 26,384 reviews remained after minimal cleaning. The target was an individual review rating on a 1–10 scale.

The study compared traditional TF-IDF Ridge regression with recurrent neural networks and transformer models, including LSTM/BiLSTM approaches and BERT-family models. The classical TF-IDF Ridge baseline with additional reliability and metadata features achieved MAE = 0.5913, RMSE = 0.8778, and \(R^2=0.7182\) on the chronological test set. DistilBERT achieved the strongest overall reported result, with MAE = 0.4370, RMSE = 0.6979, and \(R^2=0.8217\).

This case study demonstrates that review text can predict ratings, but model performance depends on the data and evaluation design. The authors also emphasize preventing data leakage by separating the data before fitting text transformations and constructing features. Its results should not be compared directly with this assignment's results because the dataset, split, features, and model setup are different.

# References

1. Chen, W., Lin, F., Li, G., & Liu, B. (2024). *A survey of automatic sarcasm detection: Fundamental theories, formulation, datasets, detection methods, and opportunities*. Neurocomputing. https://doi.org/10.1016/j.neucom.2024.127428
2. Friedman, J., Hastie, T., & Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software, 33*(1). https://doi.org/10.18637/jss.v033.i01
3. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-84858-7
4. Hua, Y. C., Denny, P., Wicker, J., et al. (2024). A systematic review of aspect-based sentiment analysis: Domains, methods, and trends. *Artificial Intelligence Review, 57*, 296. https://doi.org/10.1007/s10462-024-10906-z
5. Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Morgan & Claypool.
6. Nikolić, M., Stojanović, M., & Marjanović, M. (2026). Hotel rating prediction from online guest feedback using reliability modeling and neural text analysis. *Computers, 15*(6), 374. https://doi.org/10.3390/computers15060374
7. Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135. https://doi.org/10.1561/1500000011
8. scikit-learn developers. (n.d.). `r2_score` documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html

---

# Part B – Practical

## Files and execution

The practical scripts are:

- `data_processing_practice.py`
- `regression_practice.py`

Run them from the assignment folder:

```bash
python data_processing_practice.py > output.txt
python regression_practice.py >> output.txt
```

The dataset used is `dataset/hotel_reviews.csv`, with the columns `Positive_Review`, `Negative_Review`, and `Reviewer_Score`. The experiment uses `test_size=0.2` and `random_state=7`.

## Task 1 – Explore the dataset

The original dataset contains **30,000 rows** and three columns. There are no missing values in the three columns. The text contains 2,262 `No Positive` placeholders and 7,914 `No Negative` placeholders.

The reviewer score has 36 distinct values. Its mean is **8.3817**, median is **8.8**, standard deviation is **1.6496**, minimum is **2.5**, and maximum is **10.0**. The scores are concentrated toward the high end, so the dataset is positively skewed.

## Task 2 – Clean and split

The two placeholder phrases were replaced with empty strings, and positive and negative review text was combined into one `Review` column. After removing empty reviews, 29,983 rows remained. Removing duplicate review/score pairs left **29,631 rows**.

The split produced:

- Training set: **23,704** reviews; mean score **8.3637**
- Test set: **5,927** reviews; mean score **8.4007**

`stratify` was not used because the target is a continuous numerical score rather than a set of class labels.

## Task 3 – Baseline models

| Baseline | Test MAE | Test RMSE |
|---|---:|---:|
| Training mean | 1.3229 | 1.6510 |
| Training median | 1.2600 | 1.6982 |

The median baseline has the lower MAE, while the mean baseline has the lower RMSE. This is reasonable because the median minimizes absolute error for a constant prediction, whereas the mean minimizes squared error. Both baselines are weaker than the best TF-IDF Ridge model, showing that review text provides useful predictive information.

## Tasks 4–5 – Five pipelines and model comparison

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| TF-IDF + Linear Regression | 0.0387 | 1.7724 | 2.2599 | -0.8744 |
| TF-IDF + Ridge (α=0.1) | 0.2681 | 1.0080 | 1.3113 | 0.3689 |
| **TF-IDF + Ridge (α=1)** | **0.6037** | **0.9097** | **1.1908** | **0.4795** |
| TF-IDF + Ridge (α=10) | 0.8912 | 0.9616 | 1.2519 | 0.4248 |
| TF-IDF + English stopwords removed + Ridge (α=1) | 0.6365 | 0.9392 | 1.2365 | 0.4388 |

**Best tested model:** TF-IDF + Ridge with α=1. It has the lowest test MAE and RMSE, and the highest R² among the five tested pipelines.

**Overfitting:** Linear Regression has a very low training MAE of 0.0387 but a much higher test MAE of 1.7724. Its negative test R² means it performs worse than a test-set mean predictor under the R² comparison. This large train–test gap is strong evidence of overfitting. Ridge regularization reduces the gap by shrinking large coefficients. Among the tested Ridge settings, α=1 gives the best test results. This is the best value among the candidates tested here, not proof that α=1 is globally optimal; cross-validation on the training data would be a stronger way to tune alpha.

## Task 6 – Manual metric calculation

For the first five test reviews using Model 3 (Ridge α=1):

| Review | Actual | Predicted | Error (actual − predicted) | Absolute error | Squared error |
|---:|---:|---:|---:|---:|---:|
| 1 | 7.9000 | 8.7335 | -0.8335 | 0.8335 | 0.6948 |
| 2 | 9.2000 | 8.1634 | 1.0366 | 1.0366 | 1.0745 |
| 3 | 7.1000 | 6.2062 | 0.8938 | 0.8938 | 0.7989 |
| 4 | 10.0000 | 9.6727 | 0.3273 | 0.3273 | 0.1071 |
| 5 | 10.0000 | 8.2510 | 1.7490 | 1.7490 | 3.0591 |

\[
MAE=\frac{0.8335+1.0366+0.8938+0.3273+1.7490}{5}=0.9681
\]

\[
RMSE=\sqrt{\frac{0.6948+1.0745+0.7989+0.1071+3.0591}{5}}=1.0709
\]

The manually calculated values match scikit-learn: MAE = **0.9681** and RMSE = **1.0709** (to the displayed precision).

## Task 7 – Clip predictions to the score range

The raw Model 3 predictions ranged from **1.6741** to **11.3863**, outside the valid score range of 2.5–10. After clipping:

- MAE: **0.8959**
- RMSE: **1.1852**
- R²: **0.4845**
- Predictions within one score point: **63.86%**

Before clipping, Model 3 had MAE = 0.9097, RMSE = 1.1908, and R² = 0.4795. Clipping slightly improved all three metrics because it corrected some out-of-range predictions. Clipping does not guarantee better performance in every dataset; its effect must be measured.

## Task 8 – Negation: stopwords kept vs removed

| Review | Model 3: stopwords kept | Model 5: stopwords removed |
|---|---:|---:|
| The breakfast was not good and the coffee was disappointing. | 7.4930 | 8.3124 |
| The room was not clean and the bathroom was not comfortable. | 5.3418 | 8.3594 |
| The staff were not helpful, but the location was not bad. | 4.8785 | 7.5728 |

Removing English stopwords removes important negation words such as `not`. As a result, phrases such as “not clean” can lose their negative meaning and receive an unrealistically high prediction. In this experiment, Model 3 retains the negation words and gives lower, more plausible scores for these negative examples. Its overall test MAE (0.9097) is also lower than Model 5's (0.9392).

## Task 9 – Feature coefficients

The ten most negative coefficients learned by Model 3 were:

| Term | Weight |
|---|---:|
| rude | -5.8582 |
| dirty | -5.5539 |
| terrible | -4.9351 |
| worst | -4.8731 |
| not | -4.8413 |
| poor | -4.1595 |
| bad | -3.9952 |
| nothing every | -3.9909 |
| horrible | -3.9237 |
| not helpful | -3.3672 |

The ten most positive coefficients were:

| Term | Weight |
|---|---:|
| not to | 3.2659 |
| beautiful | 2.8495 |
| amazing | 2.8127 |
| best | 2.5994 |
| perfect | 2.5797 |
| fault | 2.5179 |
| great | 2.5045 |
| fantastic | 2.4068 |
| wonderful | 2.3873 |
| lovely | 2.2873 |

The selected surprising term was **`rude`**, which had a strongly negative coefficient. Three training examples containing it included:

1. A review describing a staff member as rude during a call about a room request.
2. A review mentioning very rude reception staff, alongside other complaints about the room and service.
3. “rude staff”

The negative coefficient makes sense in these examples because `rude` is associated with dissatisfaction. However, coefficients show learned associations in this dataset; they do not prove that a word causes a particular score.

## Task 10 – Error analysis

The average clipped prediction increased as the rounded true-score band increased:

| Rounded true score | Average prediction |
|---:|---:|
| 2 | 6.3112 |
| 3 | 6.2367 |
| 4 | 6.3474 |
| 5 | 6.7597 |
| 6 | 7.0674 |
| 7 | 7.5530 |
| 8 | 8.1502 |
| 9 | 8.5979 |
| 10 | 9.0946 |

The model tends to pull predictions toward the high average score, especially for low-rated reviews. This is related to the positive skew in the dataset: high scores are more common, so the model has fewer examples from which to learn the language of very dissatisfied guests.

**Five largest overestimates** (prediction higher than actual):

| Actual | Predicted | Error |
|---:|---:|---:|
| 2.50 | 9.06 | +6.56 |
| 2.90 | 9.15 | +6.25 |
| 2.50 | 8.43 | +5.93 |
| 2.90 | 8.78 | +5.88 |
| 2.50 | 8.34 | +5.84 |

These examples contain short or ambiguous text such as “Nice location friendly staff and clean rooms” and “Nothing Avrything.” The model interprets positive words as strong positive signals even though the given scores are very low. This may reflect missing context or a mismatch between the written text and the numerical rating.

**Five largest underestimates** (prediction lower than actual):

| Actual | Predicted | Error |
|---:|---:|---:|
| 10.00 | 5.82 | -4.18 |
| 10.00 | 6.19 | -3.81 |
| 10.00 | 6.36 | -3.64 |
| 10.00 | 6.37 | -3.63 |
| 10.00 | 6.48 | -3.52 |

Some examples include a negative phrase such as “bad smell,” “No aircon,” or a complaint about a maid, despite the reviewer giving a score of 10. The model focuses on negative words and does not fully capture the reviewer's overall judgment. These cases show why a review's text and score may not always align.

## Task 11 – Predictions for five new reviews

| New review | Predicted score |
|---|---:|
| The room was spotless, the bed was comfortable, and the staff were friendly. | 9.29 |
| Excellent breakfast, beautiful views, and a very convenient location. | 9.48 |
| The room was dirty, the shower did not work, and nobody helped us. | 5.66 |
| The staff were rude and the noise from the street made it difficult to sleep. | 5.98 |
| The location was excellent and the staff were kind, but the room was small and breakfast was disappointing. | 7.61 |

The predictions follow the general sentiment of the reviews: positive comments receive higher scores, negative comments receive lower scores, and the mixed review receives a middle score. These are model estimates, not guaranteed ratings from real guests.

## Overall business conclusion

A hotel could use this model as an initial tool to organize and screen written feedback, but it should not rely on the prediction alone to identify unhappy guests. The clipped Model 3 MAE is **0.8959**, which means the average absolute prediction error is close to one score point. More importantly, the error analysis shows that some very low scores are overestimated by more than six points. This is a serious weakness if the purpose is to identify dissatisfied guests.

For a practical hotel workflow, predictions should be combined with a separate low-rating/negative-sentiment flag and human review. The hotel should pay particular attention to false negatives—negative reviews that the model predicts as positive—because these could cause staff to miss complaints. A future version should test aspect-based sentiment, improve handling of negation and short reviews, and evaluate low-score recall on a separate validation process before deployment.
