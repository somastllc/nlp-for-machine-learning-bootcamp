## 1. Definition of Sentiment Analysis

Sentiment analysis is a Natural Language Processing (NLP) task that identifies and analyzes opinions, emotions, attitudes, and evaluations expressed in text. It helps computers understand whether a piece of text expresses a positive, negative, or neutral sentiment. Sentiment analysis can be performed at different levels, including document-level, sentence-level, and aspect-based analysis.

### Document-Level Sentiment Analysis

Document-level sentiment analysis determines the overall sentiment of an entire document, such as a hotel review, product review, or customer feedback message.

**Example:** A customer writes, "The hotel was excellent, the staff were friendly, and the room was very comfortable." The system classifies the overall review as positive.

### Sentence-Level Sentiment Analysis

Sentence-level sentiment analysis identifies the sentiment expressed in an individual sentence. Different sentences in the same document may express different sentiments.

**Example:** "The room was clean, but the food was disappointing." The first part expresses positive sentiment, while the second expresses negative sentiment.

### Aspect-Based Sentiment Analysis

Aspect-based sentiment analysis identifies opinions about specific aspects or features of a product or service rather than assigning one overall sentiment to the entire text.

**Example:** In the review "The hotel staff were friendly, but the breakfast was poor and the room was comfortable," the system identifies positive sentiment toward the staff and room, but negative sentiment toward the breakfast.

These approaches are useful for understanding customer opinions at different levels of detail. Document-level analysis provides an overall evaluation, sentence-level analysis captures individual statements, and aspect-based analysis identifies specific strengths and weaknesses.

### References

- Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Morgan & Claypool Publishers.
- Pang, B., & Lee, L. (2008). Opinion Mining and Sentiment Analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135.


## 2. Difference Between Classification and Regression

Classification and regression are two major types of supervised machine learning tasks. Classification predicts discrete categories or labels, while regression predicts numerical values based on input features.

### Classification

Classification is used when the target variable represents a category or class. For example, a sentiment analysis model may classify a hotel review as positive, negative, or neutral.

### Regression

Regression is used when the target variable is numerical. For example, a model can analyze a hotel review and predict a score of 8.5 out of 10.

### When Should We Use Each Approach?

Classification should be used when the goal is to identify a specific category, such as determining whether a review is positive or negative. Regression should be used when the goal is to estimate a numerical value, such as predicting a customer's review score.

### Ordinal Targets: Star Ratings

Star ratings are ordinal targets because they have a natural order. For example, a five-star rating represents a higher evaluation than a four-star rating.

Star ratings can be treated as classification targets, where the model predicts one of five categories (1, 2, 3, 4, or 5 stars). Alternatively, they can be treated as regression targets, where the model predicts a numerical score, such as 4.3 stars.

The main difference is that classification predicts a specific rating category, whereas regression estimates a numerical value and can represent differences between ratings.

For this assignment, regression is appropriate because the objective is to predict numerical hotel review scores from textual features.

### References

- Pang, B., & Lee, L. (2008). Opinion Mining and Sentiment Analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135.
- Li, F., Liu, N. N., Jin, H., Zhao, K., Yang, Q., & Zhu, X. (2011). Incorporating Reviewer and Product Information for Review Rating Prediction. *Proceedings of IJCAI 2011*, 1820–1824.

## 3. Linear Regression with TF-IDF Features and Overfitting

Linear Regression is a supervised machine learning algorithm that predicts a numerical target using a mathematical relationship between input features and the target variable.

In text-based sentiment analysis, TF-IDF converts hotel reviews into numerical feature vectors. Each word or phrase becomes a feature with a numerical weight. Linear Regression learns a coefficient for each feature and combines these coefficients to predict a review score.

The prediction can be represented as:

\[
\hat{y}=b_0+b_1x_1+b_2x_2+\cdots+b_nx_n
\]

Where:
- \(\hat{y}\) is the predicted review score.
- \(b_0\) is the intercept.
- \(b_1,\ldots,b_n\) are the learned coefficients.
- \(x_1,\ldots,x_n\) are the TF-IDF feature values.

### Why Does Overfitting Occur?

Overfitting happens when a model learns training data too closely, including noise and patterns that do not generalize to new examples.

When the number of word features is greater than the number of training examples, Linear Regression can become more likely to overfit. It may also produce unstable or non-unique coefficient estimates because there is insufficient training information to determine all feature relationships reliably.

For example, if a dataset contains 500 hotel reviews but TF-IDF produces 5,000 features, the model has many more features than training examples. This increases the risk of learning specific patterns rather than general relationships.

Regularization methods such as Ridge Regression help control this problem by penalizing excessively large coefficients.

### References

- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning: With Applications in R* (2nd ed.). Springer.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.

## 4. Regularization: Ridge (L2) and Lasso (L1)

Regularization is a technique used in machine learning to reduce overfitting by adding a penalty to the model's objective function. It discourages excessively large coefficients and helps the model generalize better to unseen data.

### Ridge Regression (L2)

Ridge Regression is a regularized version of Linear Regression that adds a penalty based on the squared values of the model coefficients.

Its objective function is:

\[
RSS+\alpha\sum_{j=1}^{p}\beta_j^2
\]

Where:
- RSS represents the residual sum of squares.
- \(\alpha\) controls the strength of regularization.
- \(\beta_j\) represents each model coefficient.

A larger alpha applies a stronger penalty and generally reduces coefficient magnitudes. However, an excessively large alpha can cause underfitting.

### Lasso Regression (L1)

Lasso Regression uses the absolute values of coefficients in its penalty term:

\[
RSS+\alpha\sum_{j=1}^{p}|\beta_j|
\]

Unlike Ridge, Lasso can reduce some coefficients exactly to zero. This makes it useful for feature selection because it can remove less useful features.

### Comparison Between Ridge and Lasso

| Feature | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | Squared coefficients | Absolute coefficients |
| Coefficients | Shrinks coefficients | Can make coefficients zero |
| Feature selection | Does not usually eliminate features | Can eliminate features |
| Main purpose | Reduce overfitting | Reduce overfitting and select features |

In this assignment, Ridge Regression is used with different alpha values to investigate how regularization affects training and testing performance.

### References

- Hoerl, A. E., & Kennard, R. W. (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. *Technometrics, 12*(1), 55–67.
- Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. *Journal of the Royal Statistical Society: Series B, 58*(1), 267–288.

## 5. Regression Evaluation Metrics: MAE, RMSE, and R²

Regression models are evaluated using different metrics to measure prediction errors and determine how well they explain variations in the target variable.

### Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

A lower MAE indicates that predictions are closer to the actual values. It is easy to interpret because it uses the same units as the target variable.

### Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction errors.

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

RMSE is more sensitive to large errors than MAE because it squares the individual errors. It is particularly useful when large prediction mistakes are more costly than small ones.

### R-squared (R²)

R² measures how much of the variation in the target variable is explained by the regression model.

\[
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2}
\]

An R² value of 1 indicates perfect predictions, while 0 indicates performance equivalent to predicting the test-set mean. A negative R² means that the model performs worse than this mean-based reference on the evaluated data.

### Why Is a Baseline Important?

A baseline is a simple prediction method used as a reference for evaluating more advanced models. In this assignment, the training mean and training median are used as baselines.

Comparing machine learning models against these baselines helps determine whether the models actually learn useful patterns from review text and improve prediction accuracy.

### References

- Willmott, C. J., & Matsuura, K. (2005). Advantages of the Mean Absolute Error (MAE) over the Root Mean Square Error (RMSE) in Assessing Average Model Performance. *Climate Research, 30*, 79–82.
- Chicco, D., Warrens, M. J., & Jurman, G. (2021). The coefficient of determination R-squared is more informative than SMAPE, MAE, MAPE, MSE and RMSE in regression analysis evaluation. *PeerJ Computer Science, 7*, e623.

## 6. Main Challenges of Sentiment Analysis

Sentiment analysis faces several challenges because natural language contains complex meanings, context, and expressions that are difficult for computers to interpret correctly.

### Negation

Negation occurs when words such as "not," "never," and "no" change the meaning of a statement. For example, "The breakfast was good" expresses positive sentiment, while "The breakfast was not good" expresses negative sentiment.

One method for handling negation is to preserve negation words and use bigram features such as "not good" and "not clean." This allows the model to learn expressions containing negation. However, this method has limitations because it may not understand long-distance negation, complex sentence structures, or context-dependent meanings.

### Mixed Opinions

Mixed opinions occur when a review contains both positive and negative statements. For example, "The room was comfortable, but the restaurant service was poor." A model may struggle to represent both opinions with one overall sentiment.

### Sarcasm

Sarcasm occurs when someone uses words that express the opposite of their intended meaning. For example, "Wonderful service! I waited three hours for my room." The positive word "wonderful" actually expresses dissatisfaction in this context.

### Domain Differences

Words can have different sentiment meanings depending on the subject or industry. For example, "unpredictable" may describe an exciting movie positively but an unreliable hotel service negatively. A model trained in one domain may not perform well in another domain.

These challenges show that accurate sentiment analysis requires more than identifying individual positive and negative words. It also requires understanding context, word relationships, and the intended meaning of sentences.

### References

- Pang, B., & Lee, L. (2008). Opinion Mining and Sentiment Analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135.
- Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Morgan & Claypool Publishers.

## 7. Case Study: Predicting Hotel Ratings from Review Text

A relevant research study is "Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis" by Nikolić, Stojanović, and Marjanović (2026).

### Dataset

The researchers used a publicly available Booking.com dataset containing 26,675 hotel reviews from 819 hotels. After cleaning, 26,384 reviews were retained for the main prediction task. The target variable was the numerical rating assigned to each review.

### Features

The study used review titles, review text, and reviewer tags as textual inputs. It applied TF-IDF with unigram and bigram features for classical models. Additional features included review length, textual repetition, sentiment differences between titles and review bodies, and reviewer history information.

### Models Compared

The researchers compared TF-IDF Ridge Regression, LSTM, BiLSTM, BiLSTM with Attention, and several transformer models, including DistilBERT, BERT, RoBERTa, MobileBERT, and TinyBERT.

### Results

DistilBERT achieved the best overall performance among the evaluated models, with an MAE of 0.4370, RMSE of 0.6979, and R² of 0.8217. The classical TF-IDF Ridge baseline achieved an MAE of 0.5913 and an R² of 0.7182.

### Conclusion

The study demonstrates that hotel review text can be used to predict numerical customer ratings. It also shows that advanced language models can outperform traditional regression approaches. However, TF-IDF and Ridge Regression remain useful because they provide simpler and more interpretable baselines for comparison.

### Reference

Nikolić, M., Stojanović, M., & Marjanović, M. (2026). Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis. *Computers, 15*(6), 374. https://doi.org/10.3390/computers15060374





## Part B: Practical Implementation – Hotel Review Sentiment Analysis

### 1. Dataset Preparation

The original hotel reviews dataset contained 515,738 rows and 17 columns. I selected the `Positive_Review`, `Negative_Review`, and `Reviewer_Score` columns.

I combined positive and negative review text into one `Review` column, removed empty reviews and duplicate records, and saved the cleaned dataset.

After cleaning:
- Total records: 504,779
- Columns: 2 (`Review`, `Reviewer_Score`)
- Missing values: 0

For faster model training, I randomly sampled 50,000 reviews using `random_state=7`.

### 2. Train-Test Split

I divided the sampled dataset into:
- Training samples: 40,000 (80%)
- Testing samples: 10,000 (20%)

I used `random_state=7` to ensure reproducibility.

### 3. TF-IDF Feature Extraction

I used `TfidfVectorizer` with:
- `ngram_range=(1,2)`
- `min_df=2`

The resulting feature matrices were:
- Training: 40,000 × 100,736
- Testing: 10,000 × 100,736

TF-IDF converts review text into numerical features that machine learning models can process.

### 4. Baseline Models

I compared the regression models with mean and median baselines.

| Baseline | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean | 1.3064 | 1.6283 | -0.00008 |
| Median | 1.2535 | 1.6771 | -0.0609 |

### 5. Regression Model Comparison

I trained five regression configurations.

| Model | Train MAE | Test MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.0315 | 1.8208 | 2.4571 | -1.2773 |
| Ridge (α=0.1) | 0.2681 | 0.9296 | 1.2414 | 0.4187 |
| Ridge (α=1) | 0.5836 | 0.8396 | 1.1242 | 0.5233 |
| Ridge (α=10) | 0.8431 | 0.8866 | 1.1756 | 0.4787 |
| Ridge (α=1, stop words) | 0.6067 | 0.8749 | 1.1667 | 0.4865 |

**Best Model: Ridge Regression with alpha=1.**

It achieved the lowest test MAE (0.8396) and highest R² (0.5233).

Linear Regression showed signs of overfitting because its training error was very low while its testing error was much higher.

### 6. First Five Predictions

| Actual Rating | Predicted Rating | Absolute Error |
|---:|---:|---:|
| 7.5 | 9.23 | 1.73 |
| 9.6 | 8.73 | 0.87 |
| 10.0 | 9.63 | 0.37 |
| 8.8 | 9.01 | 0.21 |
| 10.0 | 9.92 | 0.08 |

### 7. Negation Handling

I tested positive and negative sentences to examine how the model handles negation.

| Review | Predicted Rating |
|---|---:|
| The hotel was good | 8.07 |
| The hotel was not good | 6.95 |
| The room was clean | 7.85 |
| The room was not clean | 4.59 |

The results show that the model can distinguish some sentences containing negation. However, it does not understand every complex sentence perfectly.

### 8. Feature Weights

Top positive features included:
- excellent
- great
- amazing
- perfect
- lovely

Top negative features included:
- dirty
- not
- rude
- terrible
- bad

These features show how words and phrases influence the predicted hotel rating.

### 9. Error Analysis

The best model achieved an average absolute error of approximately 0.8396.

Some reviews had large prediction errors. For example, one review had an actual rating of 2.9 but a predicted rating of approximately 9.68.

This suggests that the model sometimes struggles with mixed opinions, context, and complex review language.

### 10. New Review Predictions

I tested five new hotel reviews.

| New Review | Predicted Rating |
|---|---:|
| Excellent hotel and friendly staff | 9.59 |
| Dirty room and terrible service | 3.96 |
| Perfect location and delicious breakfast | 9.16 |
| Not good and uncomfortable room | 5.97 |
| Helpful staff but noisy room | 7.92 |

### 11. Conclusion

This practical assignment demonstrated how TF-IDF and regression models can be used to predict hotel ratings from customer reviews.

Ridge Regression with alpha=1 performed best among the tested models. The experiment also demonstrated the importance of regularization, evaluation metrics, negation handling, and error analysis.

The experiment used a random sample of 50,000 reviews from the cleaned dataset of 504,779 records.
