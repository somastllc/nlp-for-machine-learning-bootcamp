# Part A – Research

## 1. Define Sentiment Analysis

Sentiment Analysis is a Natural Language Processing (NLP) technique used to identify opinions, emotions, and attitudes expressed in text. It commonly classifies opinions as positive, negative, or neutral.

There are three main levels:

**Document-Level Sentiment Analysis**

Analyzes an entire document or review and assigns one overall sentiment.

*Example:* A customer writes a hotel review describing excellent rooms, friendly staff, and a pleasant experience. The system classifies the entire review as positive.

**Sentence-Level Sentiment Analysis**

Analyzes individual sentences to identify the sentiment expressed in each one.

*Example:*
- "The room was beautiful." – Positive.
- "The staff were unfriendly." – Negative.

**Aspect-Based Sentiment Analysis (ABSA)**

Identifies opinions about specific features or aspects of a product or service.

*Example:* A hotel review says, "The food was excellent, but the room was dirty."

- Food – Positive.
- Room – Negative.

**Conclusion:** Document-level analysis identifies overall sentiment, sentence-level analyzes individual sentences, and aspect-based analysis focuses on specific features.

## 2. Classification vs Regression

Classification and regression are two common supervised machine learning tasks.

**Classification** predicts a category or class. For example, a sentiment model may classify a hotel review as positive, negative, or neutral.

**Regression** predicts a continuous numerical value. For example, a model may predict a hotel review rating of 8.5 out of 10.

| Classification | Regression |
|---|---|
| Predicts categories | Predicts numerical values |
| Positive or negative | Rating of 1–10 |
| Uses accuracy, precision and recall | Uses MAE, RMSE and R² |

**When should each be used?**

Classification is suitable when the goal is to identify sentiment categories. Regression is suitable when the goal is to predict the exact strength of an opinion or a numerical review rating.

**Ordinal Targets**

Star ratings are ordinal because they have a meaningful order. For example, 5 stars represent a higher rating than 3 stars. They can be treated as classification classes or as numerical regression targets. Regression preserves the numerical distance between ratings, while classification treats each rating as a separate category.

## 3. Linear Regression with TF-IDF

Linear Regression is an algorithm that predicts a numerical value using a weighted combination of input features.

In text analysis, TF-IDF converts review text into numerical features. Each word or phrase receives a weight based on its importance in the document and its frequency across documents.

Linear Regression uses these features and learns a coefficient for each feature to predict the review score.

The prediction formula is:

\[
\hat{y}=b_0+b_1x_1+b_2x_2+\cdots+b_nx_n
\]

Where:
- \(\hat{y}\) = predicted review score.
- \(b_0\) = intercept.
- \(b_i\) = learned coefficient.
- \(x_i\) = TF-IDF feature value.

**Why does it overfit?**

Text datasets can contain thousands of unique words, creating more features than training examples. When the number of features exceeds the number of training samples, the model can fit the training data too closely, including noise and unimportant word patterns.

As a result, it may achieve very low training error but perform poorly on unseen reviews. This is called overfitting.

## 4. Regularization, Ridge and Lasso

Regularization is a technique used to reduce overfitting by adding a penalty to the model's loss function. It discourages unnecessarily large coefficients and helps the model generalize better to unseen data.

**Ridge Regression (L2)**

Ridge adds the squared values of coefficients to the regression loss function.

\[
Loss = MSE + \alpha\sum_{j=1}^{n}\beta_j^2
\]

It reduces the size of coefficients but usually does not make them exactly zero.

**Alpha Parameter**

The `alpha` parameter controls the strength of regularization.

- Small alpha: weaker regularization.
- Large alpha: stronger regularization.
- Alpha = 0: equivalent to ordinary least squares.

A very large alpha can cause underfitting because the model becomes too restricted.

**Ridge vs Lasso**

| Ridge (L2) | Lasso (L1) |
|---|---|
| Uses squared coefficients | Uses absolute coefficients |
| Shrinks coefficients | Can shrink coefficients to zero |
| Usually keeps all features | Can eliminate less useful features |
| Useful with many correlated features | Useful for feature selection |

Both methods help control overfitting, but they apply different penalties.

## 5. Evaluation Metrics: MAE, RMSE and R²

Regression models need evaluation metrics to measure how accurately they predict numerical values.

**Mean Absolute Error (MAE)**

MAE measures the average absolute difference between actual and predicted values.

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

A lower MAE indicates better predictions.

**Root Mean Squared Error (RMSE)**

RMSE measures the square root of the average squared prediction errors.

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

RMSE is more sensitive to large errors because it squares the differences. It is especially useful when large prediction mistakes are more costly than small ones.

**R-squared (R²)**

R² measures how much of the variation in the target values is explained by the model.

\[
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
\]

- R² = 1: perfect predictions.
- R² = 0: performs like the mean prediction baseline.
- R² below 0: performs worse than the mean baseline.

**Why use a baseline?**

A baseline provides a simple reference for evaluating whether a machine learning model actually improves predictions. For example, always predicting the training mean or median helps determine whether a more complex model provides meaningful improvement.

## 6. Main Challenges of Sentiment Analysis

Sentiment analysis faces several language-related challenges.

**Negation**

Negation changes the meaning of words or sentences.

Example: "The breakfast was good" is positive, while "The breakfast was not good" is negative.

One method is negation handling, where words following negation terms such as "not" are marked or transformed. For example, "not good" can be represented as a special feature such as "NOT_good".

A limitation is that simple negation rules may fail to understand complex sentences, long negation scopes, and implicit negation.

**Mixed Opinions**

A review can contain both positive and negative opinions.

Example: "The hotel was beautiful, but the service was terrible."

A model may struggle to determine the overall sentiment.

**Sarcasm**

Sarcasm occurs when someone expresses an opinion using words that mean something different from their actual intention.

Example: "Wonderful service! I waited three hours for my food."

The words appear positive, but the actual meaning is negative.

**Domain Differences**

Words can have different meanings depending on the context or industry.

For example, "unpredictable" may be positive when describing a movie but negative when describing hotel service.

A model trained in one domain may perform poorly in another because language and expressions differ.

## 7. Case Study: Predicting Hotel Ratings from Online Reviews

A relevant study is **"Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis"** by Nikolić, Stojanović, and Marjanović (2026).

**Dataset**

The researchers used 26,675 Booking.com reviews covering 819 hotels. After cleaning, 26,384 reviews were retained. The target was to predict individual hotel review ratings on a 1–10 scale.

**Features**

The study used review titles, review text, and tags. TF-IDF with unigram and bigram features was used to represent text numerically. Additional experiments included review reliability, reviewer history, text length, sentiment features, and metadata.

**Models Compared**

The researchers compared:
- TF-IDF + Ridge Regression.
- LSTM.
- BiLSTM.
- BiLSTM with Attention.
- BERT.
- RoBERTa.
- DistilBERT.
- MobileBERT and TinyBERT.

**Results**

The strongest classical model was TF-IDF Ridge with additional reliability and metadata features, achieving an MAE of 0.5913 and an R² of 0.7182.

DistilBERT achieved the best overall performance, with:

- MAE: 0.4370
- RMSE: 0.6979
- R²: 0.8217

These results show that review text can be used to predict hotel ratings and that contextual language models can improve prediction accuracy.

**Conclusion:** This case study demonstrates that machine learning models can learn relationships between review language and customer ratings. It also shows why different models and evaluation metrics should be compared.


## Part B: Practical Tasks

### Task 1: Data Exploration

The original dataset contained **30,000 rows and 3 columns**: `Positive_Review`, `Negative_Review`, and `Reviewer_Score`. There were no missing values. The dataset contained 7,914 `No Negative` placeholders and 2,262 `No Positive` placeholders.

The reviewer scores ranged from **2.5 to 10.0**, with a mean of **8.3817**, a median of **8.8**, and a standard deviation of **1.6496**. There were 36 different score values.

### Task 2: Data Cleaning

The positive and negative review columns were combined into one `Review` column so that the model could use both parts of each guest's feedback. Placeholder text was handled, whitespace was normalized, and empty reviews were removed. The cleaned dataset contained **29,983 rows and 2 columns**: `Review` and `Reviewer_Score`.

### Task 3: Baseline Models

The training-set mean score was **8.3741**, and the median was **8.8**.

| Baseline | MAE | RMSE |
|---|---:|---:|
| Mean baseline | 1.3081 | 1.6194 |
| Median baseline | 1.2466 | 1.6648 |

The median baseline had the lower MAE, while the mean baseline had the lower RMSE. This is expected because the median is useful for minimizing absolute errors, whereas the mean is optimal for squared-error loss.

### Task 4: Compare Five Pipelines

Five TF-IDF and regression pipelines were evaluated on the same train/test split.

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.0450 | 1.8017 | 2.3262 | -1.0645 |
| Ridge, alpha = 0.1 | 0.2725 | 1.0000 | 1.3030 | 0.3522 |
| Ridge, alpha = 1 | 0.6052 | **0.8927** | **1.1742** | **0.4740** |
| Ridge, alpha = 10 | 0.8928 | 0.9383 | 1.2243 | 0.4281 |
| Ridge with English stop words, alpha = 1 | 0.6432 | 0.9251 | 1.2257 | 0.4268 |

Model 3 (Ridge with alpha = 1) performed best on the test set because it had the lowest test MAE and RMSE and the highest R² among the five models.

### Task 5: Overfitting and Alpha

Linear Regression overfit the most. Its training MAE was only **0.0450**, but its test MAE was **1.8017**, showing a large gap between training and test performance.

As Ridge alpha increased, training MAE increased because stronger regularization restricted the model. Test MAE improved from **1.0000** at alpha 0.1 to **0.8927** at alpha 1, but worsened to **0.9383** at alpha 10. Alpha should be selected using validation data or cross-validation rather than repeatedly tuning against the test set. The test set should be reserved for final evaluation.

### Task 6: Calculate Metrics by Hand

For the first five test predictions, the manual calculations produced:

- Manual MAE: **1.15797**
- Manual RMSE: **1.63645**

The scikit-learn calculations produced the same values:

- Scikit-learn MAE: **1.15797**
- Scikit-learn RMSE: **1.63645**

The matching results confirm that the manual metric calculations were implemented correctly. These values are for the first five predictions only, not the full test set.

### Task 7: Clip Predictions

The original Model 3 predictions ranged from **3.2919 to 10.9705**. Predictions were clipped to the valid score range of 2.5–10.

| Metric | Original predictions | Clipped predictions |
|---|---:|---:|
| MAE | 0.8927 | **0.8807** |
| RMSE | 1.1742 | **1.1701** |
| R² | 0.4740 | **0.4776** |

Clipping slightly improved all three metrics by preventing predictions above the maximum possible rating. There were **3,934** test predictions within one point of the actual score.

### Task 8: Negation Test

Model 3 handled the negation examples better than Model 5. For “The hotel was good and the room was clean,” Model 3 predicted **7.98**; for “The hotel was not good and the room was not clean,” it predicted **5.55**. Model 5 predicted **8.84** for both of those reviews.

This happens because Model 5 uses `stop_words="english"`, which removes words such as “not.” Removing negation can reverse or weaken the meaning of a review and cause misleading predictions. The third example also showed that Model 5 predicted a relatively high score (**9.18**) for a review that included “the service was not good.”

### Task 9: Feature Coefficients

The strongest negative features included `rude` (-5.8202), `dirty` (-5.3236), `terrible` (-5.1042), `not` (-4.9002), and `worst` (-4.7578). The strongest positive features included `beautiful` (2.7511), `amazing` (2.7314), `great` (2.4204), `wonderful` (2.4022), and `best` (2.3469).

The coefficient for `clean` was **+0.7849**, indicating that the model associated this feature with higher predicted ratings in the training data. Coefficients show learned associations, not guaranteed meanings. For example, the same word can appear in different contexts, and bigrams such as “not to” can have a different coefficient from the single word “not.”

### Task 10: Prediction Error Analysis

The model tended to overestimate low ratings and underestimate high ratings. For example, the average actual score in rating band 2 was **2.50**, while the average prediction was **6.44**. In rating band 10, the average actual score was **9.85**, while the average prediction was **9.09**.

The largest overestimate was for a review with an actual score of **2.9** and a predicted score of **9.74**. Some of the largest underestimates occurred for reviews with actual scores of **10.0** but predictions of **5.27** and **5.95**. These errors can happen because the model relies on learned word patterns and may not fully understand context, mixed opinions, unusual wording, spelling errors, or the reason behind the reviewer's numerical rating. In a real hotel setting, overestimating an unhappy guest's review could hide a service problem, while underestimating a positive review could give an unfair impression of the hotel.

### Task 11: Test New Reviews

Five new reviews were written and passed to Model 3. The predicted scores were:

| Review type | Review summary | Predicted score |
|---|---|---:|
| Positive | Wonderful hotel, friendly staff, very clean room | 9.82 |
| Positive | Excellent location, comfortable beds, amazing breakfast | 9.79 |
| Negative | Dirty room, rude staff, terrible service | 2.92 |
| Negative | Noisy hotel, dirty bathroom, disappointing food | 4.91 |
| Mixed | Excellent location and friendly staff, but small and noisy room | 6.68 |

The model gave high predictions to the two positive reviews and low predictions to the two negative reviews. The mixed review received a middle score, reflecting both positive and negative details. These results are consistent with the general patterns learned by the model, although they are predictions rather than actual guest ratings.

---

## Overall Conclusion

The experiments showed that TF-IDF combined with Ridge Regression can predict hotel review scores more effectively than the tested unregularized Linear Regression model. Model 3 (Ridge, alpha = 1) was the strongest of the five pipelines, with a test MAE of approximately **0.89** before clipping and **0.88** after clipping.

The experiments also highlighted important limitations. Negation, mixed opinions, unusual wording, and context can cause substantial prediction errors. The model is useful for estimating patterns in review text, but its predictions should be treated as approximate and should not replace human interpretation of customer feedback.
"""