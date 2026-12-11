# Assignment 6 – Sentiment Analysis: Hotel Review Score Prediction

## Part A – Research

### 1. Sentiment Analysis

Sentiment analysis is an NLP task used to identify the opinion, attitude, or emotional polarity expressed in text. It is commonly used to understand whether people are positive, negative, or neutral about a product, service, or topic.

There are several levels of sentiment analysis:

- **Document-level sentiment analysis** assigns one overall sentiment to an entire document or review. For example, a hotel review describing clean rooms, friendly staff, and a willingness to return could be classified as positive.
- **Sentence-level sentiment analysis** determines the sentiment of individual sentences. For example, in "The room was comfortable but the bathroom was dirty," the first part is positive while the second part is negative.
- **Aspect-based sentiment analysis (ABSA)** identifies sentiment toward particular aspects. A hotel review might be positive about the staff and location but negative about breakfast and room cleanliness.

Hotel reviews are a good example of why aspect-based analysis is useful because one review can contain opinions about several different parts of the same hotel. A systematic review of hotel sentiment-analysis research also highlights aspect extraction and the relationship between textual opinions and numerical ratings as important areas of study (Basiri et al., 2023).

---

### 2. Classification vs Regression

Classification predicts a discrete category, while regression predicts a numerical value. For example, a sentiment classifier could predict `positive`, `negative`, or `neutral`, while a regression model could predict a hotel score such as `8.7`.

Classification is more suitable when the target represents separate categories. Regression is useful when the numerical distance between predictions matters. Predicting 9.0 instead of 9.5 is a smaller error than predicting 4.0 instead of 9.5.

Hotel ratings are also ordinal because their order matters. A score of 9 is better than 7, and 7 is better than 5. However, the difference between ratings is not necessarily psychologically equal. In this project, the observed scores range from 2.5 to 10 and contain 36 different values, so treating the target as a numerical regression problem is reasonable.

---

### 3. Linear Regression with TF-IDF

TF-IDF converts text into numerical features. In this project, the vectorizer uses words and bigrams, allowing the model to represent both individual terms and short phrases. A linear regression model then learns a coefficient for each feature.

The prediction can be represented as:

$$
\hat{y} = \beta_0 + \beta_1x_1 + \beta_2x_2 + \cdots + \beta_px_p
$$

A positive coefficient increases the predicted score, while a negative coefficient decreases it.

The main problem with ordinary Linear Regression for text is the very high dimensional feature space. A review dataset can produce thousands of word and phrase features, many of which are sparse or correlated. Without regularization, the model can learn very specific patterns from the training set instead of patterns that generalize to unseen reviews.

This happened clearly in my experiment. Linear Regression had a training MAE of only **0.0298**, but the test MAE increased to **2.0025**, with an R² of **-1.4996**. This large difference indicates severe overfitting.

---

### 4. Regularization, Ridge and Lasso

Regularization reduces overfitting by penalizing large model coefficients. Instead of minimizing only prediction error, the model also considers the size of its coefficients.

Ridge Regression uses L2 regularization:

$$
Loss =
\sum_i(y_i-\hat{y}_i)^2
+
\alpha\sum_j\beta_j^2
$$

The `alpha` parameter controls the strength of regularization. A larger alpha applies a stronger penalty and generally shrinks the coefficients more. When alpha is zero, Ridge is equivalent to ordinary least squares.

Lasso uses L1 regularization:

$$
Loss =
\sum_i(y_i-\hat{y}_i)^2
+
\alpha\sum_j|\beta_j|
$$

The main difference is that Lasso can reduce some coefficients exactly to zero, which can perform feature selection. Ridge normally keeps the features but reduces their coefficient magnitudes.

My results show why regularization was important. The train-test MAE gap decreased from **1.9728** with Linear Regression to **0.7431** with Ridge alpha=0.1, **0.2966** with alpha=1, and **0.0528** with alpha=10. However, stronger regularization was not always better because alpha=10 produced a slightly worse test MAE than alpha=1.

---

### 5. MAE, RMSE and R²

**Mean Absolute Error (MAE)** measures the average absolute difference between the true and predicted values:

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

MAE is easy to interpret because it uses the same units as the target. For example, an MAE of 0.9 means that predictions are approximately 0.9 score points away from the true score on average.

**Root Mean Squared Error (RMSE)** is:

$$
RMSE =
\sqrt{
\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}
$$

RMSE gives larger errors more influence because the errors are squared. Therefore, it is useful when large mistakes are especially important.

**R²** compares the model with a mean-prediction baseline:

$$
R^2 =
1 -
\frac{\sum_i(y_i-\hat{y}_i)^2}
{\sum_i(y_i-\bar{y})^2}
$$

An R² of 1 represents perfect prediction. An R² of 0 means the model performs like predicting the mean, while a negative R² means the model performs worse than that mean baseline.

A baseline is important because it shows whether the machine learning model actually provides useful information. In my experiment, the mean baseline had MAE **1.3149**, while the median baseline had MAE **1.2569**. Model 3 improved considerably on both.

---

### 6. Challenges in Sentiment Analysis

Sentiment analysis is difficult because the meaning of words depends on context.

**Negation** is one important challenge. "The room was clean" and "The room was not clean" contain many of the same words but express opposite opinions. One simple solution is to preserve negation words such as `not`, `no`, and `nothing`, or include features that capture the relationship between negation and nearby words. However, simple word-based methods can still struggle with longer or more complicated negation.

**Mixed opinions** are another challenge. A guest might say that the staff were excellent but the room was uncomfortable. A single document-level prediction may not represent these separate opinions.

**Sarcasm** is also difficult because the literal words may not represent the intended sentiment. For example, "Wonderful, another two-hour wait at reception" contains a positive word but expresses dissatisfaction.

**Domain differences** matter as well. A word that is useful for sentiment prediction in restaurant reviews may not have the same meaning or importance in hotel reviews.

My practical experiment also showed the importance of context. The model learned a strong positive weight for the word `fault`, but several training reviews used it in phrases such as "couldn't fault our stay," where the overall meaning is positive.

---

### 7. Case Study: Hotel Rating Prediction from Online Guest Feedback

Nikolić, Stojanović, and Marjanović (2026) studied hotel rating prediction using online guest feedback. Their dataset contained **26,675 Booking.com reviews covering 819 hotels**, with 26,384 reviews retained after cleaning. They used a chronological evaluation setup and compared classical and neural approaches.

The study evaluated models including TF-IDF with Ridge, LSTM, BiLSTM, and transformer models such as BERT, RoBERTa, and DistilBERT. TF-IDF with Ridge provided a strong classical baseline, while DistilBERT achieved the best overall result, with a reported MAE of **0.4370**, RMSE of **0.6979**, and R² of **0.8217**.

This study is relevant to my project because it also treats hotel rating prediction as a regression problem and shows that TF-IDF with Ridge can be a useful baseline before moving to more complex neural models. At the same time, the stronger transformer models require more computational resources and more careful evaluation.

---

# Part B – Practical

## 1. Explore the Dataset

The original dataset contained **30,000 reviews** with three columns: `Positive_Review`, `Negative_Review`, and `Reviewer_Score`. There were no missing values. However, **2,262** positive-review fields contained `No Positive`, and **7,914** negative-review fields contained `No Negative`.

The scores ranged from **2.5 to 10**, with **36 different score values**. The mean score was **8.38**. The placeholder values were not actual review text, so they needed to be removed before training the model.

---

## 2. Clean and Split

I replaced the `No Positive` and `No Negative` placeholders with empty text, joined the positive and negative review fields, normalized whitespace, and removed empty reviews. This left **29,983** reviews before duplicate removal. After removing **604 duplicate reviews**, the final cleaned dataset contained **29,379 reviews**.

The regression script used an 80/20 split with `random_state=7`. This produced **23,503 training reviews** and **5,876 test reviews**. The training mean was **8.368**, while the test mean was **8.382**. I did not use stratification because the target is a numerical score rather than a class label.

---

## 3. Baselines

| Baseline | Prediction | MAE | RMSE |
|---|---:|---:|---:|
| Mean | 8.368 | 1.3149 | 1.6445 |
| Median | 8.800 | **1.2569** | 1.6968 |

The **median baseline had the lower MAE**, 1.2569 compared with 1.3149 for the mean. This is expected because the median minimizes absolute error. The mean had the lower RMSE because the mean minimizes squared error.

---

## 4. Five Regression Pipelines

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| TF-IDF + Linear Regression | 0.0298 | 2.0025 | 2.5999 | -1.4996 |
| TF-IDF + Ridge, alpha=0.1 | 0.2643 | 1.0075 | 1.3048 | 0.3704 |
| TF-IDF + Ridge, alpha=1 | 0.6004 | **0.8971** | **1.1765** | **0.4881** |
| TF-IDF + Ridge, alpha=10 | 0.8902 | 0.9430 | 1.2319 | 0.4388 |
| TF-IDF + Ridge, alpha=1 + English stopwords | 0.6334 | 0.9304 | 1.2195 | 0.4501 |

**Model 3, TF-IDF + Ridge(alpha=1), performed best** among the five tested models. It had the lowest test MAE and RMSE and the highest R².

---

## 5. Model Comparison and Overfitting

Model 1 had the most serious overfitting. Its training MAE was only **0.0298**, while its test MAE was **2.0025**, giving a train-test gap of **1.9728**. Its R² of **-1.4996** also means that it performed worse than simply predicting the mean.

| Model | Train-Test MAE Gap |
|---|---:|
| Linear Regression | 1.9728 |
| Ridge alpha=0.1 | 0.7431 |
| Ridge alpha=1 | 0.2966 |
| Ridge alpha=10 | 0.0528 |

As alpha increased, the gap became much smaller because regularization reduced the model's tendency to fit the training data too closely. However, alpha=10 was slightly too strong, since its test MAE increased from **0.8971** to **0.9430**.

Choosing alpha directly from the test set is not a good model-selection procedure because it allows the test set to influence the choice. A better approach is to use cross-validation or a separate validation set on the training data, then evaluate the selected model once on the untouched test set.

---

## 6. Metrics by Hand

For the first five test reviews, Model 3 produced these predictions:

| Review | True | Predicted | Error | Absolute Error | Squared Error |
|---|---:|---:|---:|---:|---:|
| 1 | 8.80 | 8.4593 | -0.3407 | 0.3407 | 0.1161 |
| 2 | 9.60 | 8.8064 | -0.7936 | 0.7936 | 0.6298 |
| 3 | 2.90 | 5.7191 | 2.8191 | 2.8191 | 7.9473 |
| 4 | 9.60 | 9.2434 | -0.3566 | 0.3566 | 0.1272 |
| 5 | 7.10 | 9.5496 | 2.4496 | 2.4496 | 6.0006 |

The manual MAE was:

$$
MAE =
\frac{0.3407+0.7936+2.8191+0.3566+2.4496}{5}
= 1.351922
$$

The manual RMSE was:

$$
RMSE =
\sqrt{
\frac{0.1161+0.6298+7.9473+0.1272+6.0006}{5}
}
= 1.721681
$$

The scikit-learn calculations produced the same values:

- Hand MAE: **1.351922**
- scikit-learn MAE: **1.351922**
- Hand RMSE: **1.721681**
- scikit-learn RMSE: **1.721681**

This confirms that the manual calculations were correct.

---

## 7. Keeping Predictions on the Valid Score Scale

The raw predictions from Model 3 were not always within the valid range. The minimum prediction was **1.7472**, while the maximum was **11.60**.

Before clipping:

- MAE: **0.8971**
- RMSE: **1.1765**
- R²: **0.4881**

After applying `np.clip()` to restrict predictions to 2.5–10:

- MAE: **0.8835**
- RMSE: **1.1703**
- R²: **0.4936**
- Predictions within 1 point: **65.11%**

Clipping slightly improved all three metrics. It also makes the predictions consistent with the actual score range in the dataset.

---

## 8. Negation

I tested three reviews with Model 3 and Model 5:

| Review | Stopwords Kept | Stopwords Removed |
|---|---:|---:|
| The breakfast was not good. | 7.043 | 8.703 |
| The room was not clean and the bed was not comfortable. | 5.335 | 8.908 |
| The staff were not helpful and the location was not convenient. | 5.579 | 9.087 |

The model that kept stopwords was able to use words such as `not` when predicting the sentiment. After English stopword removal, words such as `not`, `no`, and `nothing` could be removed, making expressions such as "good" and "not good" more difficult to distinguish.

This was also visible in the overall results. Model 3 had a test MAE of **0.8971**, while Model 5 had a worse MAE of **0.9304**.

---

## 9. What the Model Learned

The strongest negative features included:

```text
rude
dirty
not
terrible
worst
poor
bad
nothing everything
broken
horrible
```

The strongest positive features included:

```text
excellent
amazing
perfect
beautiful
not to
great
fantastic
best
not far
fault
```

I selected **`fault`** as a surprising feature because the word itself does not always sound positive. Its learned weight was **2.425013**. However, the training examples showed phrases such as "couldn't fault our stay," "can't fault the hotel," and "couldn't fault it for the price."

This suggests that the model learned that `fault` often appeared in positive contexts in this dataset. At the same time, the model only assigns one global weight to the feature, so it cannot fully understand how the meaning changes depending on the surrounding words.

---

## 10. Error Analysis

The average predictions by true score were:

| True Score | Average Prediction |
|---:|---:|
| 2.0 | 6.53 |
| 3.0 | 5.99 |
| 4.0 | 6.40 |
| 5.0 | 6.69 |
| 6.0 | 7.06 |
| 7.0 | 7.50 |
| 8.0 | 8.17 |
| 9.0 | 8.65 |
| 10.0 | 9.09 |

The model tends to pull extreme scores toward the middle. Low scores are often overestimated, while very high scores are often underestimated. This is partly related to the high concentration of reviews around the upper end of the score range.

### Five biggest overestimates

1. **True 3.8, predicted 9.76**  
   "Wifi very good All staff in the slow everything"

2. **True 3.3, predicted 9.13**  
   "Nothing Every thing"

3. **True 2.5, predicted 8.13**  
   "Cruel uncompromising booking staff"

4. **True 2.5, predicted 7.99**  
   A longer review where the reason for the low score was not clearly represented by the text features.

5. **True 2.5, predicted 7.92**  
   A complaint about paying for internet at a hotel where the reviewer expected free Wi-Fi.

Some low-score reviews were very short or contained words that also appeared in positive reviews. This makes it difficult for a simple TF-IDF model to understand the reviewer's actual reason for giving a low score.

### Five biggest underestimates

1. **True 9.6, predicted 4.96**  
   "No regrigerator"

2. **True 9.2, predicted 4.68**  
   "bed sheaths were not clean"

3. **True 10.0, predicted 6.11**  
   "Room dising"

4. **True 9.2, predicted 5.42**  
   "There were dirty food trays outside a lot of rooms"

5. **True 10.0, predicted 6.30**  
   A mostly positive review that also mentioned several complaints.

The main pattern is that a review can mention one negative issue while the guest still gives the hotel a very high overall score. Therefore, the review text does not always contain enough information to reproduce the exact numerical rating.

---

## 11. New Hotel Reviews

| Review | Predicted Score |
|---|---:|
| The hotel was excellent, the room was spotless and the staff were extremely friendly. | **9.92** |
| Beautiful location, comfortable room and very helpful staff. I would definitely stay here again. | **10.00** |
| The room was dirty, the bed was uncomfortable and the staff were rude. | **3.77** |
| Terrible experience. The hotel was noisy, the room was not clean and the service was poor. | **4.11** |
| The location was excellent and the staff were friendly, but the room was small and the breakfast was disappointing. | **7.62** |

The predictions were generally reasonable. The clearly positive reviews received high scores, the negative reviews received low scores, and the mixed review received a score between them. None of the predictions was particularly surprising.

---

# Overall Findings

The practical results show that regularization was necessary for this text regression problem. Ordinary Linear Regression almost fitted the training data directly, with a training MAE of **0.0298**, but its test MAE was **2.0025**. Ridge substantially improved generalization, with alpha=1 giving the best test performance among the five models.

The experiment also showed that preprocessing choices matter. Removing English stopwords reduced performance, partly because important negation words such as `not` can be removed. Finally, clipping the predictions to the valid 2.5–10 range slightly improved the metrics and made the output consistent with the actual rating scale.

---

# Would I Use Model 3 to Find Unhappy Guests?

I would use Model 3, **TF-IDF + Ridge(alpha=1)**, as a useful baseline, but I would not use its predicted score alone to identify unhappy guests. Its MAE is about **0.90**, which is a reasonable improvement over the baselines, but the error analysis shows that the model can seriously overestimate some low scores. For example, several reviews with true scores between 2.5 and 3.8 were predicted around 8 or 9.

For this business use case, **overestimation is more harmful than underestimation** because an overestimated score could cause the hotel to miss a genuinely unhappy guest. An underestimated score may create a false alert, but the guest can still be reviewed by staff. I would therefore use the regression model as one signal and combine it with a separate low-score classifier or threshold-based system, preferably optimized for recall on genuinely dissatisfied reviews.

An MAE of around 0.9 is useful for general score prediction, but I would not consider it sufficient by itself for an operational unhappy-guest detection system.

---

# Conclusion

This project showed how hotel sentiment analysis can be treated as a regression problem when the target is a numerical review score. TF-IDF provided a simple way to represent review text, but ordinary Linear Regression overfit severely because of the high-dimensional feature space.

Ridge regularization produced much better generalization. Model 3, TF-IDF with Ridge alpha=1, achieved a test MAE of **0.8971**, RMSE of **1.1765**, and R² of **0.4881** before clipping. After clipping predictions to the valid score range, the metrics improved to **0.8835 MAE**, **1.1703 RMSE**, and **0.4936 R²**.

The experiment also showed that preserving negation is important for sentiment-related prediction. More generally, the results demonstrate that review text can provide useful information about hotel ratings, but a text-only model cannot always recover the exact score because guests may mention individual problems while still giving a high overall rating.

# References

1. Basiri, M. E., et al. (2023). *Sentiment Analysis for Hotel Reviews: A Systematic Literature Review*. ACM Computing Surveys. DOI: 10.1145/3605152.

2. Li, F., Liu, N. N., Jin, H., Zhao, K., Yang, Q., & Zhu, X. (2011). *Incorporating Reviewer and Product Information for Review Rating Prediction*. Proceedings of the Twenty-Second International Joint Conference on Artificial Intelligence, 1820–1824. DOI: 10.5591/978-1-57735-516-8/IJCAI11-305.

3. Nikolić, M., Stojanović, M., & Marjanović, M. (2026). *Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis*. Computers, 15(6), 374. DOI: 10.3390/computers15060374.

4. Borgholt, L., Simonsen, P., & Hovy, D. (2015). *The Rating Game: Sentiment Rating Reproducibility from Text*. Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing, 272–280.

5. scikit-learn developers. (2026). *LinearRegression*. scikit-learn documentation.

6. scikit-learn developers. (2026). *Ridge Regression*. scikit-learn documentation.

7. scikit-learn developers. (2026). *TfidfVectorizer*. scikit-learn documentation.

8. scikit-learn developers. (2026). *train_test_split*. scikit-learn documentation.

9. scikit-learn developers. (2026). *mean_absolute_error*. scikit-learn documentation.

10. scikit-learn developers. (2026). *r2_score*. scikit-learn documentation.
