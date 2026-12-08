Assignment 6 – Sentiment Analysis

Part A – Research

1. Define Sentiment Analysis

Sentiment Analysis is a Natural Language Processing (NLP) technique used to identify and analyze people's opinions, emotions, attitudes, and feelings expressed in written text. It helps computers understand whether a piece of text communicates a positive, negative, or neutral opinion.

Sentiment analysis is widely used by businesses, organizations, and researchers to understand customer feedback, social media discussions, product reviews, and public opinions.

Types of Sentiment Analysis

1. Document-Level Sentiment Analysis

Document-level sentiment analysis identifies the overall sentiment of an entire document or review. It considers the complete text and assigns one sentiment label or score.

Example:

A customer writes:

"The hotel was clean, the staff were friendly, and the breakfast was excellent."

The system identifies the entire review as Positive.

2. Sentence-Level Sentiment Analysis

Sentence-level sentiment analysis examines each sentence separately to identify its sentiment. Different sentences within the same document may express different opinions.

Example:

A hotel review contains:

- "The room was very comfortable." – Positive.
- "The food was expensive." – Negative.
- "The staff were helpful." – Positive.

The system analyzes each sentence independently.

3. Aspect-Based Sentiment Analysis (ABSA)

Aspect-based sentiment analysis identifies opinions about specific features or aspects of a product, service, or experience.

Example:

A customer writes:

"The hotel room was excellent, but the restaurant service was terrible."

Aspect| Sentiment
Hotel room| Positive
Restaurant service| Negative

These three approaches help organizations understand customer opinions at different levels, from an entire document to individual sentences and specific aspects.

---

2. Difference Between Classification and Regression

Classification and regression are two major types of supervised machine learning. Both learn patterns from labeled training data, but they produce different types of predictions.

Classification

Classification is a machine learning task that predicts a category or class. The output belongs to a predefined group.

Examples:

- Positive sentiment.
- Negative sentiment.
- Neutral sentiment.

Example: A system analyzes a hotel review and predicts whether the customer is satisfied or dissatisfied.

Regression

Regression is a machine learning task that predicts a continuous numerical value. Instead of assigning a category, it estimates a number based on the input features.

Examples:

- Predicting a hotel rating of 8.5.
- Predicting house prices.
- Predicting customer satisfaction scores.

Example: A system analyzes a hotel review and predicts a rating of 7.8 out of 10.

Comparison

Classification| Regression
Predicts categories| Predicts numbers
Uses class labels| Uses numerical targets
Example: Positive| Example: 8.5
Evaluated using accuracy, precision and recall| Evaluated using MAE, RMSE and R²

Classification should be used when the goal is to identify sentiment categories, such as positive, negative, or neutral. Regression should be used when the goal is to predict a numerical sentiment score or customer review rating.

Ordinal targets such as star ratings: Star ratings have an order. For example, one star represents a worse experience than five stars. They can be treated as classification when predicting exact rating categories, or regression when predicting a numerical score. Regression is useful when numerical differences between ratings are meaningful, although it assumes that numerical differences can be treated approximately equally.

---

3. How Linear Regression Predicts Numbers from TF-IDF Features

Linear Regression is a supervised machine learning algorithm that predicts a numerical value by learning relationships between input features and a target variable.

In sentiment analysis, text reviews must first be converted into numerical representations because machine learning algorithms cannot directly understand raw text.

TF-IDF

TF-IDF stands for Term Frequency–Inverse Document Frequency. It is a text representation technique that measures how important a word is in a document compared with the entire collection of documents.

It combines two measurements:

- Term Frequency (TF): Measures how frequently a word appears in a particular review.
- Inverse Document Frequency (IDF): Reduces the importance of words that appear in many documents and gives more importance to relatively uncommon words.

For example, words such as "excellent", "dirty", and "comfortable" may help identify the meaning of hotel reviews.

How Linear Regression Works

The process follows these steps:

1. Collect hotel reviews and their numerical ratings.
2. Convert the reviews into numerical TF-IDF vectors.
3. Use the vectors as input features.
4. Train Linear Regression using the known review scores.
5. Learn a coefficient (weight) for each feature.
6. Use the learned weights to predict scores for new reviews.

The mathematical formula is:

ŷ = b + w₁x₁ + w₂x₂ + ... + wₙxₙ

Where:

- ŷ = Predicted review score.
- b = Intercept.
- w = Learned feature weights.
- x = TF-IDF feature values.
- n = Number of features.

For example, words such as "excellent" may receive positive weights, while words such as "dirty" may receive negative weights.

Why Does Linear Regression Overfit When There Are More Features Than Training Examples?

TF-IDF can generate thousands of word and phrase features, especially when using unigrams and bigrams.

When the number of features is greater than the number of training examples, the model may have too many parameters compared with the available data.

This creates several problems:

- The model can memorize training examples instead of learning general patterns.
- It may assign very large weights to certain words.
- It can perform very well on training data but poorly on unseen reviews.
- Its predictions may become unstable.

This problem is known as overfitting.

Regularization techniques such as Ridge Regression help reduce this problem by controlling the size of model coefficients.

---

4. Regularization: Ridge (L2) and Lasso (L1)

Regularization is a machine learning technique used to prevent overfitting by adding a penalty to the model's objective function. It discourages unnecessarily large coefficients and helps models generalize better to new data.

Ridge Regression (L2)

Ridge Regression is a regularized version of Linear Regression. It adds a penalty based on the squared values of the model coefficients.

Its objective function is:

Loss = Σ(yᵢ - ŷᵢ)² + αΣwⱼ²

Where:

- yᵢ = Actual value.
- ŷᵢ = Predicted value.
- wⱼ = Model coefficients.
- α = Regularization strength.
- p = Number of features.

What Does Alpha Control?

The alpha parameter controls how strongly Ridge Regression penalizes large coefficients.

- Small alpha: Weak regularization. The model behaves more like ordinary Linear Regression and may overfit.
- Large alpha: Stronger regularization. Coefficients are reduced more, which can help prevent overfitting.
- Alpha = 0: No regularization; the objective becomes ordinary least squares.

However, an excessively large alpha may cause underfitting because the model becomes too simple.

Lasso Regression (L1)

Lasso Regression uses the absolute values of coefficients as its penalty instead of their squared values.

Its objective function is:

Loss = Σ(yᵢ - ŷᵢ)² + αΣ|wⱼ|

Lasso can reduce some coefficients exactly to zero, meaning it can perform automatic feature selection.

Comparison Between Ridge and Lasso

Ridge (L2)| Lasso (L1)
Uses squared coefficients| Uses absolute coefficients
Shrinks coefficients| Shrinks coefficients
Usually keeps all features| Can remove some features
Useful with many correlated features| Useful when feature selection is desired
Does not normally make coefficients exactly zero| Can make coefficients exactly zero

Ridge is useful for hotel review prediction because TF-IDF creates many features, and Ridge reduces extreme weights while retaining information from different words.

---

5. Evaluation Metrics: MAE, RMSE and R²

Regression models need evaluation metrics to measure how accurately they predict numerical values.

Three important metrics are Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R-squared (R²).

A. Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual values and predicted values.

Formula:

MAE = (1/n) Σ |yᵢ - ŷᵢ|

Where:

- n = Number of observations.
- yᵢ = Actual score.
- ŷᵢ = Predicted score.

Example: If the actual hotel rating is 8 and the predicted rating is 7, the absolute error is 1.

A lower MAE indicates better predictions. An MAE of 0 means the predictions are perfect.

B. Root Mean Squared Error (RMSE)

RMSE measures prediction errors by squaring them, calculating their average, and taking the square root.

Formula:

RMSE = √[(1/n) Σ(yᵢ - ŷᵢ)²]

RMSE gives more importance to large prediction errors because errors are squared before averaging.

When is RMSE more useful than MAE?

RMSE is more useful when large prediction mistakes are particularly costly. For example, predicting a very dissatisfied hotel guest as highly satisfied could be more serious than making several small rating errors.

C. R-squared (R²)

R², also called the coefficient of determination, measures how much of the variation in the target variable is explained by the regression model.

Formula:

R² = 1 - [Σ(yᵢ - ŷᵢ)² / Σ(yᵢ - ȳ)²]

Where:

- yᵢ = Actual value.
- ŷᵢ = Predicted value.
- ȳ = Mean of actual values.

Interpretation:

- R² = 1: Perfect predictions.
- R² = 0: The model performs like a model that always predicts the mean of the actual target values.
- R² less than 0: The model performs worse than that mean-prediction baseline on the evaluated data.

Why Should Every Regression Model Be Compared with a Simple Baseline?

A baseline provides a simple reference point for evaluating whether a machine learning model actually learns useful patterns.

For example, a hotel rating model should be compared with a model that always predicts the mean training score.

If a complex model cannot outperform this simple approach, it may not provide meaningful predictive value.

MAE measures average absolute error, RMSE penalizes large errors more heavily, and R² measures explained variation. Using all three gives a more complete understanding of model performance.

---

6. Main Challenges of Sentiment Analysis

Sentiment analysis is challenging because human language contains different meanings, expressions, emotions, and writing styles. A computer may understand individual words but still misunderstand the overall meaning of a sentence.

The following are four important challenges.

A. Negation

Negation occurs when a word or expression changes the meaning or sentiment of a sentence.

Examples:

- "The hotel was good." – Positive.
- "The hotel was not good." – Negative.
- "The service was not bad." – Generally positive or mildly positive.

A sentiment model may incorrectly classify a negative sentence as positive if it focuses only on the word "good".

One method for handling negation:

Negation handling can use a rule-based approach that detects negation words such as "not", "never", and "no", then identifies the words within their scope.

For example:

"The room was not clean."

A system can detect "not" and recognize that it changes the meaning of "clean".

Limitation: Rule-based methods may fail with complex sentences, double negation, and long-distance relationships between words. They may also misunderstand expressions that depend on context.

B. Mixed Opinions

Mixed opinions occur when a review contains both positive and negative feelings.

Example:

"The hotel location was excellent, but the rooms were dirty and the food was expensive."

The review contains positive and negative opinions. A model that assigns only one overall sentiment may fail to capture these different experiences.

A possible solution is aspect-based sentiment analysis, which identifies sentiment for individual hotel features.

C. Sarcasm

Sarcasm occurs when people express an opinion using words that communicate the opposite of their intended meaning.

Example:

"Wonderful! I waited three hours just to check into the hotel."

Although the word "Wonderful" is positive, the actual meaning is negative.

This is difficult because a computer may focus on positive vocabulary without understanding the speaker's real intention.

A possible solution is using contextual language models and surrounding sentence information to identify sarcasm.

D. Domain Differences

Domain differences occur when words have different meanings or sentiment depending on the subject area.

Examples:

- In a hotel review, "small room" may be negative.
- In a technology review, "small device" may be positive.
- In a movie review, "unpredictable ending" may be positive or negative depending on context.

A model trained on one domain may not perform well in another domain because vocabulary and opinions differ.

A possible solution is training or fine-tuning models using data from the specific domain where they will be applied.

Negation, mixed opinions, sarcasm, and domain differences make sentiment analysis difficult. Understanding context is essential for improving prediction accuracy.

---

7. Case Study: Hotel Rating Prediction from Online Guest Feedback

Research Paper

Title: Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis.

Authors: Milena Nikolić, Miloš Stojanović, and Marina Marjanović.

Publication: Computers, 2026.

This research investigates how machine learning and natural language processing can predict hotel ratings using written customer reviews. The study treats hotel rating prediction as a regression problem.

A. Dataset

The researchers collected 26,675 Booking.com reviews covering 819 hotels.

After basic data cleaning, 26,384 reviews were retained for analysis.

The dataset included customer review text and associated hotel ratings.

B. Features Used

The study investigated several types of features:

1. TF-IDF features: Represented words and terms in customer reviews numerically.
2. Textual features: Included review length and repeated text patterns.
3. Sentiment features: Examined differences between review titles and review text.
4. Reviewer-related features: Included previous reviewer activity and other review reliability signals.

The researchers also took steps to prevent data leakage by fitting text vectorizers and constructing features using training data only.

C. Models Compared

The study compared several machine learning approaches:

- TF-IDF Ridge Regression.
- Recurrent Neural Networks (LSTM).
- Bidirectional LSTM (BiLSTM).
- BiLSTM with attention.
- Transformer models such as BERT, RoBERTa, DistilBERT, MobileBERT, and TinyBERT.

D. Results

The study reported the following results for its best-performing model:

Metric| DistilBERT
MAE| 0.4370
RMSE| 0.6979
R²| 0.8217

These results indicate that DistilBERT achieved relatively low prediction errors and explained a substantial proportion of the variation in hotel ratings.

The researchers also found that BiLSTM models showed stronger sensitivity to low-rating reviews.

E. Conclusion

This research demonstrates that customer review text can be used to predict hotel ratings through regression techniques. It also shows that advanced language models can improve prediction performance compared with simpler text-based approaches.

The study is relevant to this assignment because it uses hotel reviews, TF-IDF, Ridge Regression, and numerical rating prediction. It provides evidence that review text contains useful information about customer satisfaction.

---

References

1. Pang, B., & Lee, L. (2008). Opinion Mining and Sentiment Analysis. Foundations and Trends in Information Retrieval, 2(1–2), 1–135.

2. Liu, B. (2020). Sentiment Analysis: Mining Opinions, Sentiments, and Emotions. Cambridge University Press.

3. Nikolić, M., Stojanović, M., & Marjanović, M. (2026). Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis. Computers, 15(6), 374.

4. Cortis, K., & Davis, B. (2021). Over a Decade of Social Opinion Mining: A Systematic Review. Artificial Intelligence Review, 54, 4873–4965.

5. Scikit-learn Developers. Ridge Regression Documentation.

6. Scikit-learn Developers. Regression Metrics and Model Evaluation.

7. Negation Scope Detection for Sentiment Analysis: A Reinforcement Learning Framework for Replicating Human Interpretations (2020). Information Sciences, 536, 205–221.

Part B – Regression Practice Report

1. Dataset Loading and Exploration

The cleaned hotel reviews dataset was loaded successfully using Pandas.

- Total records: 29,631
- Total columns: 2
- Input feature: "Review"
- Target variable: "Reviewer_Score"
- Missing values: 0

The dataset contains hotel review text and numerical reviewer scores ranging from 2.5 to 10.0.

The average reviewer score was 8.37, with a standard deviation of 1.65.

2. Train-Test Split

The dataset was divided into training and testing sets using the following configuration:

- Test size: 20%
- Random state: 7
- Training samples: 23,704
- Testing samples: 5,927

The training and testing sets had similar average scores, indicating a reasonable split.

3. Baseline Models

Two baseline approaches were evaluated:

Baseline| MAE| RMSE
Mean Baseline| 1.3229| 1.6510
Median Baseline| 1.2600| 1.6982

The median baseline achieved a lower MAE than the mean baseline.

These baseline results were used to evaluate the performance of the regression models.

4. Regression Models

TF-IDF vectorization was used to convert review text into numerical features.

The vectorizer used:

- N-gram range: (1, 2)
- Minimum document frequency: 2

Five regression models were trained and evaluated.

Model Comparison

Model| Train MAE| Test MAE| Test RMSE| R²
Linear Regression| 0.0387| 1.7724| 2.2599| -0.8745
Ridge α=0.1| 0.2681| 1.0080| 1.3113| 0.3689
Ridge α=1| 0.6037| 0.9097| 1.1908| 0.4795
Ridge α=10| 0.8912| 0.9616| 1.2519| 0.4248
Ridge α=1 with Stopwords| 0.6365| 0.9392| 1.2365| 0.4388

Best Model

Ridge Regression with alpha = 1 achieved the best overall test performance.

Its evaluation results were:

- Test MAE: 0.9097
- Test RMSE: 1.1908
- R²: 0.4795

This model performed better than the other four models and both baseline approaches.

Linear Regression showed a large difference between training and testing errors, indicating overfitting.

5. Manual Error Calculation

The first five test predictions were examined by comparing actual and predicted reviewer scores.

The following error calculations were performed:

- Error = Actual Score - Predicted Score
- Absolute Error = Absolute value of Error
- Squared Error = Error squared

For the first five samples:

- Manual MAE: 0.9680
- Manual RMSE: 1.0709

These calculations helped demonstrate how regression prediction errors are measured.

6. Prediction Range and Clipping

The original Ridge alpha = 1 model produced predictions outside the valid reviewer score range.

- Minimum prediction: 1.6742
- Maximum prediction: 11.3862

Since the valid reviewer score range is 2.5 to 10, predictions were clipped using NumPy.

After clipping:

- Minimum prediction: 2.5
- Maximum prediction: 10.0
- Clipped MAE: 0.8959
- Clipped RMSE: 1.1852
- Predictions within one point: 63.88%

Clipping slightly improved the evaluation results and ensured that predictions stayed within the valid score range.

7. Negation Comparison

The performance of Model 3 and Model 5 was compared using reviews containing negation words such as:

- Not
- No
- Never
- Nothing
- Neither

A total of 2,070 test reviews contained at least one of the selected negation words.

Model| Negation MAE
Ridge alpha = 1| 0.9872
Ridge alpha = 1 with English Stopwords| 1.0396

Model 3 performed better on negation-containing reviews.

This comparison shows that removing English stopwords did not improve performance for this subset.

8. Learned Word Weights

The learned coefficients of Model 3 were examined to identify words and phrases associated with higher or lower reviewer scores.

Top Positive Words

- Beautiful
- Amazing
- Best
- Perfect
- Great
- Fantastic
- Wonderful
- Excellent

Top Negative Words

- Rude
- Dirty
- Terrible
- Worst
- Poor
- Bad
- Horrible
- Unhelpful

Positive coefficients generally contributed to higher predicted scores, while negative coefficients generally contributed to lower predicted scores.

9. Error Analysis

The model performed better on reviews with higher actual scores than on reviews with lower scores.

The MAE by rounded actual score showed:

Actual Score| MAE
2| 3.8111
3| 3.1399
4| 2.3214
5| 1.7366
6| 1.1115
7| 0.8969
8| 0.7088
9| 0.7129
10| 0.8021

The model struggled with some negative reviews that contained positive words and some mixed reviews containing both positive and negative experiences.

This suggests that understanding context and sentiment remains challenging for a TF-IDF-based regression model.

10. Predictions on New Reviews

Five new hotel reviews were tested using the trained Ridge Regression model.

New Review| Predicted Score
Excellent hotel and friendly staff| 10.000 (clipped)
Dirty room and terrible service| 3.622
Perfect location and amazing breakfast| 9.863
Rude staff and noisy room| 4.504
Comfortable hotel but expensive food| 8.700

The results demonstrate that the model can estimate numerical hotel review scores from previously unseen review text.

11. Conclusion

In this regression practice, I successfully developed and evaluated five regression models using the hotel reviews dataset.

Ridge Regression with alpha = 1 achieved the best performance, with a test MAE of 0.9097, RMSE of 1.1908, and R² of 0.4795.

After clipping predictions between 2.5 and 10, the MAE improved to 0.8959 and RMSE improved to 1.1852.

The experiment demonstrated the importance of text vectorization, model comparison, error analysis, negation handling, and prediction range control.

Overall, Ridge Regression was more suitable than ordinary Linear Regression for this hotel review score prediction task.
