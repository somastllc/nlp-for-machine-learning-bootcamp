# Assignment 6 – Sentiment Analysis

# Part A – Research

## 1. Definition and Levels of Sentiment Analysis

Sentiment analysis is a Natural Language Processing (NLP) technique used to identify and analyze opinions, emotions, attitudes, and evaluations expressed in written text. It helps organizations understand whether customers are satisfied or dissatisfied with their products and services.

There are three common levels of sentiment analysis:

**Document-level sentiment analysis**

This approach analyzes an entire document or review and assigns one overall sentiment label. For example, a hotel review saying, "The hotel was excellent, the staff were friendly, and the room was comfortable" would be classified as positive.

**Sentence-level sentiment analysis**

This approach identifies the sentiment expressed in each individual sentence. For example, in a review containing "The room was clean" and "The breakfast was terrible," the first sentence is positive while the second is negative.

**Aspect-based sentiment analysis (ABSA)**

This approach identifies opinions about specific features or aspects of a product or service. For example, a hotel review might express positive sentiment about the location and staff but negative sentiment about the room size. This provides more detailed information than assigning one overall sentiment to the entire review.

## 2. Classification vs. Regression

Classification and regression are two major supervised machine learning tasks.

**Classification** predicts a category or class. For example, a sentiment model may classify a review as positive, negative, or neutral.

**Regression** predicts a continuous numerical value. For example, a model may predict that a hotel review has a rating of 8.5 out of 10.

The appropriate method depends on the purpose of the task. Classification is suitable when the objective is to identify sentiment categories, while regression is suitable when the objective is to estimate a numerical rating or sentiment score.

Star ratings are ordinal because they have a meaningful order, with higher ratings representing better evaluations. However, the distance between rating levels is not necessarily equal. They can be treated as classification categories or as numerical regression targets, depending on the research objective.

## 3. Linear Regression with TF-IDF

TF-IDF (Term Frequency–Inverse Document Frequency) converts text into numerical feature vectors. It measures the importance of words in individual documents relative to the entire collection of documents.

Linear Regression uses these numerical features to estimate a numerical target such as a review rating.

Its prediction can be represented as:

\[
\hat{y} = \beta_0+\beta_1x_1+\beta_2x_2+\cdots+\beta_px_p
\]

Here, \(x_i\) represents a TF-IDF feature, \(\beta_i\) represents its learned coefficient, and \(\beta_0\) is the intercept.

The model learns coefficients from training examples and combines them to predict a review score.

Overfitting can occur when there are more features than training examples. TF-IDF may produce thousands of word and phrase features, creating a high-dimensional feature space. Linear Regression can fit the training data extremely closely, including noise and accidental word associations, but perform poorly on unseen reviews.

This is why regularization is important when working with high-dimensional text data.

## 4. Regularization: Ridge and Lasso

Regularization is a technique that reduces overfitting by adding a penalty for large model coefficients. It discourages the model from depending too heavily on individual features.

**Ridge Regression (L2)**

Ridge adds the squared magnitude of coefficients to the ordinary least squares loss function:

\[
\text{Loss}=\sum_{i=1}^{n}(y_i-\hat y_i)^2+
\alpha\sum_{j=1}^{p}\beta_j^2
\]

The `alpha` parameter controls regularization strength. A small alpha applies a weaker penalty, while a larger alpha shrinks coefficients more strongly toward zero.

**Lasso Regression (L1)**

Lasso uses the absolute values of coefficients as its penalty:

\[
\text{Loss}=\sum_{i=1}^{n}(y_i-\hat y_i)^2+
\alpha\sum_{j=1}^{p}|\beta_j|
\]

Lasso can force some coefficients to become exactly zero, effectively selecting a smaller group of features.

**Main difference:** Ridge usually keeps all features but reduces their coefficient sizes, whereas Lasso can remove less useful features by setting their coefficients to zero.

## 5. Regression Evaluation Metrics

Regression models can be evaluated using MAE, RMSE, and R².

**Mean Absolute Error (MAE)**

MAE calculates the average absolute difference between actual and predicted values.

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]

A lower MAE indicates that predictions are closer to the actual values. For example, an MAE of 0.9 means the average absolute prediction error is 0.9 rating points.

**Root Mean Squared Error (RMSE)**

RMSE calculates the square root of the average squared prediction errors.

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

RMSE penalizes large errors more heavily than MAE. It is particularly useful when large prediction mistakes are more serious than smaller ones.

**Coefficient of Determination (R²)**

R² measures how well a regression model explains the variation in the target variable.

\[
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}
{\sum_{i=1}^{n}(y_i-\bar y)^2}
\]

An R² of 1 represents perfect predictions, while an R² of 0 indicates performance equivalent to predicting the mean of the actual target values.

A negative R² means the model performs worse than the mean-prediction baseline on the evaluated data.

Every regression model should be compared with a simple baseline to establish whether machine learning provides a meaningful improvement over a basic prediction strategy.

## 6. Main Challenges in Sentiment Analysis

Sentiment analysis faces several challenges because human language contains context, ambiguity, and different ways of expressing opinions.

**Negation**

Negation can reverse the meaning of positive or negative words. For example, "The breakfast was good" expresses a positive opinion, while "The breakfast was not good" expresses a negative opinion.

One method for handling negation is to identify negation words and attach a special prefix such as `NOT_` to words within their scope. For example, "not good" becomes "NOT_good."

However, this approach has limitations because determining the exact scope of negation is difficult. It may also fail with complex sentence structures.

**Mixed opinions**

A review may contain both positive and negative opinions. For example, a customer may appreciate the hotel location but dislike the room size. A single overall sentiment label may not represent both opinions accurately.

**Sarcasm**

Sarcasm occurs when someone expresses an opinion using words that may communicate the opposite of their actual meaning. For example, "Wonderful service! I waited three hours for my food." A model may interpret the positive word "wonderful" incorrectly without understanding the context.

**Domain differences**

Words can express different sentiments in different domains. For example, the word "unpredictable" may be positive when describing a movie plot but negative when describing hotel service. A model trained on one domain may therefore perform poorly in another domain.

## 7. Case Study: Predicting Ratings from Review Text

Ganu, Kakodkar, and Marian (2013) conducted a study titled *Improving the Quality of Predictions Using Textual Information in Online User Reviews*, published in the journal Information Systems.

The researchers investigated how information extracted from restaurant review text could improve rating predictions and recommendation systems.

**Data:** The study used real-world online restaurant reviews containing written opinions and numerical ratings.

**Features:** The researchers extracted topical and sentiment information from review sentences, including opinions about restaurant features such as food, ambience, price, and service.

**Models:** They developed a quadratic regression model using textual information to derive review ratings. They also compared textual rating approaches with average-based rating strategies and investigated personalized prediction methods using soft clustering of users.

**Results:** The researchers reported that the quadratic regression model provided a better fit than their earlier simple and linear regression approaches. They also found that using textual information improved rating predictions compared with approaches relying only on numerical ratings in their recommendation experiments.

**Conclusion:** This study demonstrates that review text contains useful information for predicting ratings. It also shows the value of extracting opinions about individual features rather than relying entirely on overall numerical ratings.

# Part B – Practical

## 1. Dataset Exploration

The original hotel dataset contained 30,000 rows and three columns: Positive_Review, Negative_Review, and Reviewer_Score.

There were no missing values. The dataset contained 7,914 "No Negative" placeholders and 2,262 "No Positive" placeholders. Reviewer_Score had 36 different values, with a mean of 8.3817.

## 2. Cleaning and Splitting

I replaced the "No Negative" and "No Positive" placeholders with empty strings and combined the positive and negative review text into one Review column.

After normalizing whitespace, I removed 17 empty reviews and 352 duplicate review-score records. The final cleaned dataset contained 29,631 rows.

I divided the data using `test_size=0.2` and `random_state=7`. The training set contained 23,704 reviews, and the test set contained 5,927 reviews.

Stratification was not used because the target is a continuous numerical variable rather than a set of classification categories.

## 3. Baseline Models

| Baseline | MAE | RMSE |
|---|---:|---:|
| Training mean | 1.3229 | 1.6510 |
| Training median | 1.2600 | 1.6982 |

The median baseline achieved the lower MAE because the median minimizes the sum of absolute prediction errors. The mean baseline had a lower RMSE because the mean is more suitable for minimizing squared errors.

## 4–5. Model Comparison

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.0387 | 1.7724 | 2.2599 | -0.8745 |
| Ridge alpha=0.1 | 0.2681 | 1.0080 | 1.3113 | 0.3689 |
| Ridge alpha=1 | 0.6037 | 0.9097 | 1.1908 | 0.4795 |
| Ridge alpha=10 | 0.8912 | 0.9616 | 1.2519 | 0.4248 |
| Ridge + Stopwords | 0.6365 | 0.9392 | 1.2365 | 0.4388 |

Linear Regression overfits the most because its training MAE is extremely low while its test MAE is much higher.

As alpha increases, the gap between training and test MAE decreases in the Ridge models. However, very strong regularization can reduce the model's ability to learn useful patterns.

Model 3 achieved the best test MAE and R² among the five models. However, selecting alpha using the test set creates data leakage in the model-selection process. A better approach is to use cross-validation on the training set to select alpha, then evaluate the final model once on an untouched test set.

## 6. Metrics Calculated by Hand

For the first five test reviews, the actual and predicted scores were:

| Review | Actual | Predicted | Error |
|---|---:|---:|---:|
| 1 | 7.9000 | 8.7333 | 0.8333 |
| 2 | 9.2000 | 8.1633 | -1.0367 |
| 3 | 7.1000 | 6.2064 | -0.8936 |
| 4 | 10.0000 | 9.6725 | -0.3275 |
| 5 | 10.0000 | 8.2511 | -1.7489 |

The hand calculations were:

\[
MAE=\frac{0.8333+1.0367+0.8936+0.3275+1.7489}{5}
\]

\[
MAE=0.9680
\]

\[
RMSE=\sqrt{\frac{
0.8333^2+(-1.0367)^2+(-0.8936)^2+
(-0.3275)^2+(-1.7489)^2}{5}}
\]

\[
RMSE=1.0709
\]

Both results matched the corresponding Scikit-learn metrics.

## 7. Clipping Predictions

Model 3 produced a lowest prediction of 1.6742 and a highest prediction of 11.3862, outside the valid hotel rating range.

After applying `np.clip(predictions, 2.5, 10)`, the MAE improved from 0.9097 to 0.8959, RMSE improved from 1.1908 to 1.1852, and R² improved from 0.4795 to 0.4845.

Clipping helped slightly because it restricted predictions to the valid rating range. Approximately 63.88% of predictions were within one point of their actual ratings.

## 8. Negation Analysis

Model 3 and Model 5 produced different predictions for the three negated reviews.

For "The breakfast was not good," Model 3 predicted 6.93, while Model 5 predicted 8.66.

The main reason is that English stop-word removal can remove the word "not," which is important for understanding negation. Removing it may change the meaning of a sentence and cause incorrect sentiment predictions.

## 9. What the Model Learned

The most negative features included "rude," "dirty," "terrible," "worst," and "not." These words generally indicate dissatisfaction with a hotel experience.

The most positive features included "beautiful," "amazing," "best," "perfect," and "great." These features make sense because they are commonly associated with positive experiences.

The word "small" was selected for further investigation. The training reviews showed that it frequently appeared in mixed contexts: some customers complained about small rooms, while others described small boutiques or cafes positively. This explains why its coefficient may not represent a single consistent sentiment.

## 10. Error Analysis

The average predicted score increased as the true score increased. For example, the average prediction was 6.31 for reviews with a rounded score of 2 and 9.09 for reviews with a rounded score of 10.

The largest overestimates included reviews with positive words such as "nice," "friendly," and "good," even though their actual ratings were low.

The largest underestimates included high-rated reviews containing negative phrases such as "bad smell," "no aircon," and complaints about noise or room size.

This demonstrates that review text and numerical ratings do not always agree. A customer may mention one negative experience but still give the hotel a high overall rating.

## 11. New Reviews

Model 3 produced the following clipped predictions:

| Review | Predicted Score |
|---|---:|
| Wonderful hotel, friendly staff and clean room | 9.85 |
| Excellent location, delicious breakfast and comfortable beds | 9.31 |
| Dirty room, terrible bathroom and rude staff | 3.01 |
| Poor service, noisy and uncomfortable hotel | 5.17 |
| Excellent location and friendly staff, but small room and disappointing breakfast | 7.35 |

The mixed review received a score of 7.35, which was reasonable because it included both positive and negative aspects. The fourth review's score of 5.17 was somewhat surprising because it contained several negative expressions.

## Final Practical Discussion

If a hotel wants to identify unhappy guests from their review text, I would consider using Model 3 because it achieved the lowest test MAE of 0.9097 and the highest R² of 0.4795 among the five models. An MAE of approximately 0.9 is a useful starting point, but it may not be good enough for making important customer-service decisions without further improvement. Underestimating a guest's score is particularly dangerous because an unhappy guest may be classified as satisfied, causing the hotel to miss an opportunity to resolve a complaint. Therefore, I would combine the predicted ratings with negative sentiment detection and manual review of potentially dissatisfied customers.

# References

1. Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Morgan & Claypool Publishers. https://doi.org/10.1007/978-3-031-02145-9

2. Pang, B., & Lee, L. (2008). Opinion Mining and Sentiment Analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135. https://doi.org/10.1561/1500000011

3. Hu, M., & Liu, B. (2004). Mining and Summarizing Customer Reviews. *Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 168–177. https://doi.org/10.1145/1014052.1014073

4. Ganu, G., Kakodkar, Y., & Marian, A. (2013). Improving the Quality of Predictions Using Textual Information in Online User Reviews. *Information Systems, 38*(1), 1–15. https://doi.org/10.1016/j.is.2012.03.001

5. Scikit-learn Developers. Ridge Regression Documentation. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html

6. Scikit-learn Developers. R² Score Documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html

7. Negation Scope Detection for Sentiment Analysis: A Reinforcement Learning Framework for Replicating Human Interpretations. (2020). *Information Sciences, 536*, 205–221. https://doi.org/10.1016/j.ins.2020.05.022