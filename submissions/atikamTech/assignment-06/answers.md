# Assignment 06: Sentiment Analysis as Regression

## Part A — Research

### 1. What is sentiment analysis?

Sentiment analysis is a natural language processing (NLP) task that identifies opinions, emotions, or evaluations expressed in text. It can be performed at different levels. Document-level analysis assigns an overall sentiment to an entire hotel review; sentence-level analysis evaluates individual sentences, such as “The room was clean”; and aspect-based analysis identifies sentiment about particular features, such as staff, cleanliness, food, price, or location. A review can be positive about location but negative about service, so aspect-level analysis preserves details that one overall label can hide.

### 2. Classification versus regression for review ratings

Classification predicts a category, such as positive, neutral, or negative, or one of a fixed set of star-rating classes. Regression predicts a numerical value, such as a score of 8.4. Review ratings are ordered: a 9 is higher than an 8, and the difference between predicted 8.5 and actual 9 is smaller than the difference between 3 and 9. Treating ratings as numbers allows regression to represent distance between scores. However, star ratings are ordinal and may not have perfectly equal psychological intervals, so ordinal classification or ordinal regression can also be appropriate. The choice depends on whether exact numerical error or category accuracy is more important.

### 3. Linear Regression with TF-IDF and overfitting

TF-IDF converts text into numerical features. Each column represents a word or n-gram, and its value reflects how informative that term is in a document relative to the corpus. Linear Regression estimates a coefficient for each feature and combines the weighted features to predict a score. Text vocabularies can contain thousands of features, often with many more features than training examples. Sparse, correlated terms and rare phrases can lead ordinary least squares to fit accidental patterns in the training data. The result is very low training error but poor performance on unseen reviews. This is overfitting.

### 4. Regularization: Ridge and Lasso

Regularization adds a penalty to the training objective to discourage overly complex coefficient values. Ridge regression uses an L2 penalty: it adds the sum of squared coefficients multiplied by alpha. Increasing alpha shrinks coefficients more strongly and can reduce variance and overfitting, although excessive regularization can cause underfitting. Lasso uses an L1 penalty, the sum of absolute coefficient values. Lasso can force some coefficients exactly to zero and therefore perform feature selection, while Ridge generally shrinks coefficients without usually making them exactly zero. Alpha controls penalty strength; it should be selected using validation data or cross-validation on the training set, not by repeatedly choosing the best test-set result.

### 5. Regression evaluation metrics

- **MAE:** the average absolute difference between actual and predicted values. It is expressed in the target's units and is easy to interpret.
- **RMSE:** the square root of the average squared error. It penalizes large errors more strongly than MAE.
- **R²:** compares the model's squared prediction error with the error from predicting the mean target. An R² of 1 is a perfect fit, 0 is equivalent to the mean baseline under the standard definition, and a negative value means the model performs worse than that baseline on the evaluated data.

A baseline is a simple reference model, such as always predicting the training mean or median. A text model should be compared with a baseline to demonstrate that text features add predictive value.

### 6. Challenges in sentiment analysis

Important challenges include negation (“not good”), mixed opinions (“great location but poor service”), sarcasm, short or ambiguous comments, spelling errors, and domain shift. A model trained on hotel reviews may not interpret product or restaurant reviews in the same way. One method for handling negation is to preserve negation words and add bigram features, or mark words in the scope of negation (for example, `NOT_good`). This can help distinguish “good” from “not good”, but it does not fully understand sentence context, long negation scope, or complex phrases.

### 7. Case study: predicting hotel review ratings from text

Tanrısevdi, Öztürk, and Öztürk (2022) studied supervised data mining for predicting hotel comment-card ratings. Their study used 2,851 hotel comment-card reviews and considered aspects including dining, cleanliness, service, entertainment, price, public areas, and rooms. The authors manually labeled positive and negative comments by aspect and applied text preprocessing and supervised text-mining methods. This illustrates how hotel feedback can be transformed into features and used to estimate or classify customer evaluations. A more recent study by Nikolić, Stojanović, and Marjanović (2026) evaluated hotel-rating prediction on Booking.com reviews, comparing TF-IDF Ridge with recurrent and transformer models. It emphasizes that rating prediction should be evaluated carefully, with attention to rating imbalance and data leakage. These studies show that text can help predict ratings, but model choice, data quality, and evaluation design strongly affect results.

## Part B — Practical work

### Dataset exploration and cleaning

The original dataset contained 30,000 rows and three columns: `Positive_Review`, `Negative_Review`, and `Reviewer_Score`. There were no missing values. It contained 2,262 `No Positive` placeholders and 7,914 `No Negative` placeholders, 36 distinct score values, and a mean reviewer score of 8.381693. After combining the positive and negative text, normalizing whitespace, removing 17 empty reviews and 604 duplicate review texts, 29,379 records remained. The cleaned file contains `Review` and `Reviewer_Score`.

### Train/test split

The cleaned data was split with `test_size=0.2` and `random_state=7`, producing 23,503 training reviews and 5,876 test reviews. The training mean was 8.36834 and the test mean was 8.38206. Stratification was not used because this is a regression experiment with a numerical target; stratifying continuous scores would require creating artificial bins first.

### Baseline results

| Baseline | MAE | RMSE |
|---|---:|---:|
| Training mean | 1.314908 | 1.644535 |
| Training median | 1.256943 | 1.696755 |

The median baseline had the lower MAE, while the mean baseline had the lower RMSE. The median is less influenced by extreme values and can minimize absolute error; the mean is the natural constant prediction for squared-error loss.

### Model comparison

All models used a TF-IDF representation with unigrams and bigrams and `min_df=2`, except the final model, which additionally removed English stop words.

| Model | Train MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.029766 | 2.002550 | 2.599998 | -1.499712 |
| Ridge alpha=0.1 | 0.264340 | 1.007472 | 1.304837 | 0.370412 |
| Ridge alpha=1 | 0.600449 | **0.897065** | **1.176544** | **0.488129** |
| Ridge alpha=10 | 0.890166 | 0.942998 | 1.231908 | 0.438822 |
| Ridge alpha=1 + stop words | 0.633389 | 0.930398 | 1.219501 | 0.450069 |

Linear Regression clearly overfit: its training MAE was only 0.0298, but its test MAE was 2.0025 and R² was negative. Ridge reduced the train/test gap and improved generalization. Increasing alpha from 0.1 to 1 improved test MAE, but increasing it to 10 made test performance worse, suggesting stronger regularization began to remove useful signal. The stop-word model also performed worse than Ridge alpha=1. Alpha selection using the test set is not a sound final model-selection method; cross-validation on training data should be used before one final test evaluation.

### First five test reviews and manual metric verification

| Actual | Predicted | Absolute error |
|---:|---:|---:|
| 8.8 | 8.459238 | 0.340762 |
| 9.6 | 8.806379 | 0.793621 |
| 2.9 | 5.719043 | 2.819043 |
| 9.6 | 9.243446 | 0.356554 |
| 7.1 | 9.549661 | 2.449661 |

The manual MAE was 0.8970650532 and manual RMSE was 1.1765440777. Both exactly matched the scikit-learn results. The model overestimated the very negative short review “It is terrible” and overestimated the review that complained about high parking fees.

### Clipping predictions

Model 3 predictions were clipped to the valid rating range of 2.5 to 10. The clipped minimum was 2.5 and maximum was 10. Clipping improved MAE from 0.897065 to 0.883526 and RMSE from 1.176544 to 1.170281. A total of 65.1123% of predictions were within one rating point of the actual score.

### Negation experiment

| Example | Model 3 | Model 5 with stop words |
|---|---:|---:|
| Not good and not clean | 5.429190 | 8.554663 |
| Not friendly and not helpful | 5.008128 | 9.316298 |
| Not bad but not excellent | 6.737856 | 7.195045 |

The first two examples show a serious weakness in the stop-word model. Removing the word “not” can leave positive terms such as “good”, “clean”, “friendly”, and “helpful”, causing the model to predict a much higher rating. Keeping negation words helps, although TF-IDF still has limited understanding of context and scope.

### Important coefficients

The strongest negative coefficients included `rude` (-5.9005), `dirty` (-5.5821), `not` (-5.1484), `terrible` (-5.0319), and `worst` (-4.7753). The strongest positive coefficients included `excellent` (+3.1668), `amazing` (+3.1338), `perfect` (+2.7232), `beautiful` (+2.6907), and `great` (+2.6724). Example training reviews included “The arabic staff is very rude” for `rude`, “Excellent hotel friendly staff” for `excellent`, and “Staff Dirty tea cups in the room” for `dirty`. These weights are learned associations in this dataset, not universal sentiment scores. The positive weights for phrases such as `not to` and `not far` demonstrate why individual coefficients need context.

### Error analysis

The average predictions show regression toward the middle. For reviews with rounded actual score 2, the average actual score was 2.50 but the average prediction was 6.53. For score 3, the actual average was 3.16 and predicted average was 5.99. At the high end, score-9 reviews averaged 9.03 actual versus 8.65 predicted, and score-10 reviews averaged 9.84 actual versus 9.09 predicted. The model therefore tends to overestimate low ratings and underestimate high ratings.

The largest overestimates included “Cruel uncompromising booking staff” (actual 2.5, predicted 8.13) and “Nothing Every thing” (actual 3.3, predicted 9.13). The largest underestimates included “No refrigerator” (actual 9.6, predicted 4.96) and “bed sheaths were not clean” (actual 9.2, predicted 4.68). This shows that the model can miss the overall context: one negative phrase may appear in a highly rated review, while a short negative review may contain too little information for the model to recognize its severity.

### Five self-written reviews

| Review type | Predicted score |
|---|---:|
| Positive: wonderful hotel, friendly staff, clean rooms | 9.633704 |
| Positive: excellent location, delicious breakfast, amazing service | 9.732112 |
| Negative: dirty room, rude staff, terrible service | 2.674683 |
| Negative: poor experience, uncomfortable bed, noisy room | 4.070697 |
| Mixed: excellent location and helpful staff, but small room and disappointing breakfast | 7.259187 |

The predictions were broadly consistent with the intended sentiment: positive examples received high scores, negative examples low scores, and the mixed example an intermediate score.

## Final conclusion

Ridge Regression with alpha=1 was the strongest of the five tested models, with test MAE 0.8971, RMSE 1.1765, and R² 0.4881 before clipping. After clipping, MAE improved to 0.8835. An MAE of approximately 0.9 may be useful for broad trend monitoring, but it is not sufficient by itself for reliably identifying every unhappy guest. The error analysis is particularly important: some very low-rated reviews were predicted near 8 or 9, so using this model alone to decide which customers need urgent follow-up could miss serious complaints. I would use it as a screening aid alongside negative-keyword alerts, low-score thresholds, and human review, not as an automatic decision system. In this application, overestimating a very unhappy guest's rating may be more harmful than underestimating a satisfied guest's rating because it can cause the hotel to overlook a dissatisfied customer.

## References

1. Tanrısevdi, A., Öztürk, G., & Öztürk, A. C. (2022). *A supervised data mining approach for predicting comment card ratings*. International Journal of Contemporary Hospitality Management, 34(5), 1823–1853. https://doi.org/10.1108/IJCHM-05-2021-0675
2. Dag, A. (2022). *Predicting hotel reviews from sentiment: a multinomial classification framework*. Journal of Modelling in Management, 17(2), 697–714. https://doi.org/10.1108/JM2-09-2020-0255
3. Nikolić, M., Stojanović, M., & Marjanović, M. (2026). *Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis*. Computers, 15(6), 374. https://doi.org/10.3390/computers15060374
4. Scikit-learn developers. *Ridge regression documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
5. Scikit-learn developers. *Linear models: Ridge regression and regularization*. https://scikit-learn.org/stable/modules/linear_model.html
