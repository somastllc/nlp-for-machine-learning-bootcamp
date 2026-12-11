# Assignment 6 – Sentiment Analysis

## Part A – Research

### 1. What Is Sentiment Analysis?

Sentiment analysis is a Natural Language Processing (NLP) technique used to identify and analyze opinions, emotions, and attitudes expressed in text. It helps organizations understand whether people have positive, negative, or neutral opinions about products, services, events, or other subjects. Depending on the task, a system may predict a sentiment category or estimate a numerical sentiment score.

There are three important levels of sentiment analysis:

**Document-level sentiment analysis**

This approach assigns one overall sentiment to an entire document, such as a complete hotel or product review. It assumes that the document expresses one dominant opinion.

*Example:* A customer writes a long review describing a hotel as comfortable, clean, and affordable. The system classifies the complete review as positive.

**Sentence-level sentiment analysis**

This approach identifies the sentiment expressed by each individual sentence. It is useful when different sentences in the same document express different opinions.

*Example:* In a hotel review, the sentence "The room was clean and comfortable" is positive, while "The breakfast was expensive" is negative.

**Aspect-based sentiment analysis (ABSA)**

Aspect-based sentiment analysis identifies opinions about specific features or aspects of an entity instead of assigning only one overall sentiment. It can identify both the aspect being discussed and the sentiment associated with it.

*Example:* A hotel review says, "The staff were friendly, but the room was noisy." An aspect-based system identifies:
- Staff: Positive.
- Room noise: Negative.

Aspect-based analysis provides more detailed information because it shows exactly which parts of a service customers appreciate or dislike.

### 2. Classification vs. Regression in Sentiment Analysis

Classification and regression are two different supervised machine learning approaches.

**Classification** predicts a category or class. For example, a sentiment model may classify a review as positive, negative, or neutral. The output belongs to a predefined set of labels.

**Regression** predicts a continuous numerical value. For example, a model can estimate a hotel review score of 7.8 out of 10 based on the review text.

The appropriate approach depends on the intended output:
- Use classification when the goal is to identify a sentiment category, such as positive or negative.
- Use regression when the goal is to estimate a numerical score, such as a customer satisfaction rating.

Star ratings are an example of ordinal targets. A rating of five stars represents a higher level of satisfaction than four stars, and four stars represents a higher level than three stars. Therefore, the values have a meaningful order.

However, star ratings can be treated in two ways. They can be treated as classification labels when the goal is to predict the exact star category. Alternatively, they can be treated as regression targets when predicting a numerical rating and measuring how far the prediction is from the actual score.

One limitation of ordinary regression is that it assumes numerical distances are meaningful. For example, it treats the difference between one and two stars as equal to the difference between four and five stars. This assumption may not always represent how customers perceive satisfaction.

### 3. Linear Regression with TF-IDF and Overfitting

Linear Regression is a supervised learning algorithm that predicts a numerical target using a weighted combination of input features.

In text-based rating prediction, TF-IDF converts review text into numerical features. TF-IDF gives greater importance to words that are relatively informative in a document and less importance to words that appear frequently across many documents.

After vectorization, each review is represented by a numerical feature vector. Linear Regression learns a coefficient for each feature and calculates a predicted rating:

\[
\hat{y}=\beta_0+\beta_1x_1+\beta_2x_2+\cdots+\beta_px_p
\]

Where:
- \(\hat{y}\) is the predicted review score.
- \(\beta_0\) is the intercept.
- \(x_1,\ldots,x_p\) are TF-IDF features.
- \(\beta_1,\ldots,\beta_p\) are the learned coefficients.

For example, words such as "excellent" or "comfortable" may receive positive coefficients, while words such as "dirty" or "unfriendly" may receive negative coefficients. The model combines their contributions to estimate a review score.

**Why can Linear Regression overfit?**

Text datasets often contain thousands of unique words and word combinations. Consequently, the number of TF-IDF features can be greater than the number of training reviews.

When there are more features than training examples, ordinary least squares may have many possible coefficient combinations that fit the training observations. The model can assign large coefficients to features that describe accidental patterns or noise rather than general relationships.

This creates a high-variance model: it may achieve very low training error but perform poorly on unseen reviews. Having more features than observations does not guarantee overfitting in every situation, but it increases the risk, particularly when features are sparse and correlated.

### 4. Regularization: Ridge and Lasso

Regularization is a technique that reduces overfitting by adding a penalty for large model coefficients. Instead of minimizing prediction error alone, the model also considers the size of its coefficients.

**Ridge Regression (L2 regularization)**

Ridge adds the squared magnitude of the coefficients to the ordinary least squares objective:

\[
\min_{\beta}\left[
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2+
\alpha\sum_{j=1}^{p}\beta_j^2
\right]
\]

The parameter `alpha` controls the strength of the penalty.

- A small alpha applies weak regularization.
- A larger alpha applies stronger regularization and shrinks coefficients closer to zero.
- An excessively large alpha may cause underfitting because the model becomes too restricted.

Ridge usually keeps all features but reduces their coefficient magnitudes. This is useful for text data because many words may provide small amounts of predictive information.

**Lasso Regression (L1 regularization)**

Lasso uses the absolute values of the coefficients as its penalty:

\[
\min_{\beta}\left[
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2+
\alpha\sum_{j=1}^{p}|\beta_j|
\right]
\]

Unlike Ridge, Lasso can force some coefficients to become exactly zero. This means it can perform feature selection by removing less useful features.

**Comparison**

| Feature | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | Squared coefficients | Absolute coefficients |
| Coefficients | Shrinks coefficients | Can make coefficients exactly zero |
| Feature selection | Usually retains features | Can remove features |
| Useful when | Many features contribute information | A smaller set of features may be sufficient |

Both methods can reduce overfitting. Ridge is often useful when many correlated text features contribute to prediction, while Lasso is useful when a sparse set of important features is desirable.

### 5. Regression Evaluation Metrics

Regression models require numerical evaluation measures to determine how close their predictions are to actual values.

**Mean Absolute Error (MAE)**

MAE measures the average absolute difference between actual and predicted values.

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

For example, an MAE of 0.8 on a ten-point hotel rating scale means that predictions differ from actual ratings by an average of 0.8 points.

A lower MAE indicates better average prediction accuracy.

**Root Mean Squared Error (RMSE)**

RMSE is the square root of the average squared prediction errors.

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

RMSE gives greater importance to large errors because errors are squared before averaging. It is particularly useful when making a very inaccurate prediction is more costly than making several small errors.

For example, predicting 9.5 for a review with an actual score of 3 is a serious error. RMSE penalizes this more strongly than MAE.

**Coefficient of Determination (R²)**

R² measures how much of the variation in the target values is explained by the model compared with predicting the mean.

\[
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
\]

Where \(\bar{y}\) is the mean of the actual target values.

Its interpretation is:
- \(R^2=1\): Perfect predictions.
- \(R^2=0\): No improvement over predicting the test-set mean.
- \(R^2<0\): The model performs worse than that mean-prediction reference.

A negative R² does not mean the model's predictions are negative. It means its squared prediction errors are larger than the errors from the mean-based reference.

**Why use a baseline?**

A baseline provides a simple reference for judging whether a more complex model actually learns useful patterns. For example, a model that predicts the training mean for every review provides a basic comparison. If a TF-IDF model cannot outperform this baseline on unseen data, there is little evidence that its text features provide useful predictive information.

MAE is easy to interpret, while RMSE highlights large mistakes. Both should be considered alongside R² because they describe different aspects of prediction performance.

### 6. Main Challenges in Sentiment Analysis

Sentiment analysis is difficult because people express opinions in different ways, and the literal meaning of words does not always represent the intended opinion.

**Negation**

Negation changes or reverses the meaning of an expression. For example, "The breakfast was good" expresses a positive opinion, while "The breakfast was not good" expresses a negative opinion.

A simple method is to identify negation words such as "not", "never", and "no", then mark the words within their scope. For example, a preprocessing method could transform "not good" into "NOT_good". This helps a model distinguish the phrase from the positive word "good" by itself.

However, this method has limitations. Negation does not always affect only the next word, and its scope can be difficult to identify. Expressions such as "not only clean but also comfortable" do not express a negative opinion. A simple rule may therefore produce incorrect interpretations.

**Mixed opinions**

A review can contain both positive and negative statements. For example, "The location was excellent, but the room was very small." A single document-level prediction may hide these differences. Aspect-based analysis can provide a more detailed interpretation.

**Sarcasm**

Sarcasm occurs when the intended meaning differs from the literal words. For example, "Wonderful service! I only waited two hours for my food." A model that focuses on the word "wonderful" may predict a positive sentiment even though the writer is criticizing the service.

**Domain differences**

The meaning and importance of words can change between domains. For example, "unpredictable" may describe a positive movie experience but could be negative when describing a hotel booking process. A model trained on movie reviews may therefore perform poorly on hotel reviews.

These challenges show why sentiment systems need appropriate training data, contextual information, and careful evaluation.

### 7. Case Study: Predicting Hotel Ratings from Online Reviews

A relevant recent study is Nikolić, Stojanović, and Marjanović (2026), titled *Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis*.

**Dataset**

The researchers used 26,675 Booking.com review records covering 819 hotels. After minimal cleaning, 26,384 reviews were retained. The target variable was the numerical hotel review rating on a scale from 1 to 10.

**Features**

The text input combined review titles, review bodies, and reviewer tags. The study used TF-IDF features with unigrams and bigrams for its traditional machine learning baseline. It also investigated additional review reliability and metadata signals that were constructed without using the target rating.

**Models compared**

The study compared several model families:
- TF-IDF with Ridge Regression as a traditional baseline.
- Recurrent neural networks, including LSTM and BiLSTM.
- Transformer models, including BERT, RoBERTa, DistilBERT, MobileBERT, and TinyBERT.

**Results**

The TF-IDF Ridge baseline achieved an MAE of 0.5913 and an R² of 0.7182 on the chronological test set. DistilBERT achieved the strongest overall reported result, with an MAE of 0.4370, an RMSE of 0.6979, and an R² of 0.8217.

These findings suggest that review text contains useful information for predicting customer ratings. More advanced language models can capture contextual patterns that traditional word-based representations may miss.

**Limitations and interpretation**

The results come from one Booking.com dataset and should not automatically be assumed to generalize to every hotel platform or language. The study also highlights the importance of avoiding data leakage and examining low-rating reviews separately, since an accurate overall prediction does not necessarily mean that a model identifies unhappy customers reliably.

This case study is directly relevant to the practical assignment because it treats review rating prediction as a regression task and compares TF-IDF-based methods with more advanced models.

## References

1. Behdenna, S., Barigou, F., & Belalem, G. (2018). Document Level Sentiment Analysis: A survey. *EAI Endorsed Transactions on Context-aware Systems and Applications*. https://doi.org/10.4108/eai.14-3-2018.154339

2. Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634

3. Liu, B. (2015). *Sentiment Analysis: Mining Opinions, Sentiments, and Emotions*. Cambridge University Press.

4. Nikolić, M., Stojanović, M., & Marjanović, M. (2026). Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis. *Computers, 15*(6), 374. https://doi.org/10.3390/computers15060374

5. Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *Proceedings of EMNLP 2002*, 79–86. https://doi.org/10.3115/1118693.1118704

6. Scikit-learn Developers. (2026). *Linear Models, Regression Metrics, and Model Evaluation Documentation*. https://scikit-learn.org/stable/modules/linear_model.html and https://scikit-learn.org/stable/modules/model_evaluation.html

7. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B, 58*(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

8. Velikovich, L., McDonald, R., & Councill, I. G. (2010). What's great and what's not: Learning to classify the scope of negation for improved sentiment analysis. *Proceedings of the Workshop on Negation and Speculation in Natural Language Processing*.


# Part B: Practical Implementation and Results

## Task 1: Dataset Exploration

The original dataset contains 30,000 reviews and three columns: `Positive_Review`, `Negative_Review`, and `Reviewer_Score`. There are no missing values, but 7,914 records contain the "No Negative" placeholder and 2,262 contain the "No Positive" placeholder. The dataset contains 36 distinct scores, ranging from 2.5 to 10.0, with an average score of approximately 8.38.

## Task 2: Data Cleaning and Train-Test Split

After replacing placeholders, combining the positive and negative review text, normalizing whitespace, removing empty reviews, and removing duplicate review-score pairs, 29,631 records remained. The cleaned dataset was divided into 23,704 training records and 5,927 test records using an 80/20 split and `random_state=7`.

Stratification was not used because this is a regression problem with a numerical target rather than a classification problem with a small number of classes. The training mean was 8.3637, while the test mean was 8.4007.

## Task 3: Baseline Models

The training-mean baseline achieved an MAE of 1.3229 and an RMSE of 1.6510. The training-median baseline achieved an MAE of 1.2600 and an RMSE of 1.6982. The median performed better on MAE, while the mean performed better on RMSE, because the median minimizes absolute error and the mean minimizes squared error.

## Task 4: Regression Models

Five TF-IDF regression pipelines were evaluated using Linear Regression and Ridge Regression with different alpha values.

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.0387 | 1.7724 | 2.2599 | -0.8745 |
| Ridge (α=0.1) | 0.2681 | 1.0080 | 1.3113 | 0.3689 |
| Ridge (α=1) | 0.6037 | 0.9097 | 1.1908 | 0.4795 |
| Ridge (α=10) | 0.8912 | 0.9616 | 1.2519 | 0.4248 |
| Ridge (α=1) with stop words | 0.6365 | 0.9392 | 1.2365 | 0.4388 |

Model 3, Ridge Regression with alpha=1, achieved the best test results among the five models. Linear Regression showed severe overfitting because its training MAE was very low (0.0387), while its test MAE was much higher (1.7724) and its R² was negative. Increasing Ridge regularization reduced overfitting, but alpha=10 performed worse than alpha=1 on the test set.

The test set was used for this comparison as part of the exercise. In a production experiment, hyperparameters should be selected using validation data or cross-validation, leaving the test set untouched for final evaluation.

## Task 5: Model Comparison

Ridge Regression with alpha=1 was the strongest of the tested models, with a test MAE of 0.9097, RMSE of 1.1908, and R² of 0.4795. The results demonstrate that regularization improves generalization compared with ordinary Linear Regression. Removing English stop words did not improve performance in this experiment.

## Task 6: Manual Metric Calculation

For the first five test reviews, the actual scores were 7.9, 9.2, 7.1, 10.0, and 10.0. The corresponding predictions were approximately 8.7333, 8.1633, 6.2064, 9.6725, and 8.2511.

The manually calculated MAE was 0.9680, matching the Scikit-learn result. The manually calculated RMSE was 1.0709, also matching Scikit-learn. This confirms that both metric calculations were implemented correctly for these five examples.

## Task 7: Clipping Predictions

The original predictions ranged from 1.6742 to 11.3862, outside the valid score range of 2.5 to 10. After clipping predictions to this range, the MAE was 0.8959, RMSE was 1.1852, and R² was 0.4845. Approximately 63.88% of the clipped predictions were within one point of the actual score.

Clipping slightly improved the model's metrics and ensured that predictions stayed within the valid rating range. However, more than one-third of predictions were still more than one point away from the actual score.

## Task 8: Negation Analysis

Three negated reviews were tested using Model 3 and Model 5. For the review "The room was not clean and the bed was not comfortable," Model 3 predicted 5.33, while Model 5 predicted 8.98. This illustrates how removing stop words can remove important negation terms such as "not" and change the meaning of a review.

Model 3 also struggled with the sentence "The staff were not rude and the location was not bad," predicting 4.19. TF-IDF represents words and phrases as features but does not fully understand sentence meaning or the way negation changes sentiment.

## Task 9: What the Model Learned

The most negative features included "rude," "dirty," "terrible," "worst," and "bad." The most positive features included "beautiful," "amazing," "best," "perfect," and "great."

The feature "small" had a negative coefficient of approximately -1.9577. However, the three training reviews containing this word had scores of 7.9, 9.6, and 8.3. This demonstrates that a word's effect depends on the surrounding context and other information in the review; a single negative feature does not necessarily mean the entire review is negative.

## Task 10: Error Analysis

Average predictions generally increased as the rounded actual score increased. For example, the average prediction was approximately 6.31 for the lowest rounded-score group and 9.09 for the score-10 group. This suggests that the model learned a general relationship between review language and hotel ratings.

However, some predictions were substantially wrong. A review with an actual score of 2.5 was predicted as 9.06, while a review with an actual score of 10.0 was predicted as 5.82. These errors may occur when the review text is short, incomplete, contradictory, or does not explain the reasons behind the reviewer's rating.

## Task 11: Predictions for New Reviews

Five new reviews were tested with the clipped Model 3 predictions:

| Review Type | Predicted Score |
|---|---:|
| Positive: wonderful hotel, spotless room, friendly staff | 10.00 |
| Positive: excellent location, comfortable bed, delicious breakfast | 9.64 |
| Negative: dirty room, bad smell, unhelpful staff | 3.64 |
| Negative: terrible food, noisy room, never stay again | 4.59 |
| Mixed: excellent location and friendly staff, but small room and disappointing breakfast | 7.35 |

The model assigned high scores to positive reviews and lower scores to negative reviews. The mixed review received an intermediate score, suggesting that the model can combine positive and negative language when estimating a rating.

## Practical Conclusion

This model could help hotels identify reviews that may indicate unhappy guests and prioritize them for further inspection. Model 3 achieved a test MAE of approximately 0.91, which means its predictions differed from actual ratings by about 0.91 points on average. This may be useful for basic analysis, but it is not sufficiently reliable to replace human review, especially because some predictions contain large errors and negation remains a weakness.

Overestimating a very negative review could be particularly harmful because a hotel might fail to recognize an unhappy guest. Underestimating a positive review can also distort performance analysis. Therefore, hotels should use the predictions as a supporting signal rather than as a final judgment about customer satisfaction.