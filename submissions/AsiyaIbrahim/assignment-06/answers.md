# Assignment 6 – Sentiment Analysis

## Part A – Research

### 1. What is sentiment analysis?

Sentiment analysis is a Natural Language Processing (NLP) task that studies opinions and feelings in text. It can identify whether an opinion is positive, negative, or neutral, or estimate how strong the opinion is.

| Level | Meaning | Original real-life example |
|---|---|---|
| Document-level | Studies the overall opinion in a complete review. | A visitor writes a full museum review and the system finds that the overall experience was positive. |
| Sentence-level | Studies the opinion in one sentence. | “The museum guide explained everything clearly.” is positive. |
| Aspect-based | Studies opinions about specific parts of a service or product. | “The exhibitions were interesting, but the ticket queue was slow.” is positive about exhibitions and negative about the queue. |

The level matters because a full review may contain different feelings about different things (Liu, 2012; Brauwers & Frasincar, 2023).

### 2. Classification and regression

Classification predicts a category. For example, a support message can be classified as **satisfied**, **neutral**, or **unsatisfied**. Regression predicts a number. For example, a system can read a customer review and predict a satisfaction score of **6.8 out of 10**.

Star ratings are **ordinal** because the categories have a natural order: 1 star is lower than 2 stars. We can treat stars as classes when the exact category is important. We can use regression when we want to measure how far a prediction is from the true rating. However, ordinary regression assumes distances between scores are meaningful; if ratings are only ordered labels, ordinal regression or ordinal classification may be more suitable.

### 3. Linear Regression with TF-IDF

TF-IDF converts a review into numerical features. Each feature represents a word or phrase and its importance in the review. Linear Regression learns one weight for each feature and predicts a number using:

`predicted_score = intercept + (weight_1 × tfidf_1) + ... + (weight_n × tfidf_n)`

A positive weight increases the predicted score, while a negative weight decreases it. With many word features and only a small number of reviews, the model may learn random details from the training set instead of general patterns. This is **overfitting**: training error can be very small while test error stays large. Having more features than examples raises the risk but does not guarantee overfitting; the data and model constraints also matter.

### 4. Regularization, Ridge, and Lasso

Regularization adds a cost for very large model weights. This can help a model generalize to new reviews instead of depending strongly on a few words.

**Ridge regression (L2)** adds a penalty proportional to the sum of squared weights. Its `alpha` value controls the strength of this penalty. A larger alpha normally makes the weights smaller and the model less flexible. A very large alpha may cause underfitting.

**Lasso regression (L1)** uses the sum of absolute weights as its penalty. Unlike Ridge, Lasso can set some weights exactly to zero, which also selects features. Both methods control complexity, but Ridge usually keeps many features with smaller weights, while Lasso can remove less useful ones (scikit-learn, n.d.).

### 5. MAE, RMSE, R² and the baseline

Let `y_i` be a true score, `p_i` be a predicted score, `n` be the number of reviews, and `mean(y)` be the average true score.

- **MAE (Mean Absolute Error):** `MAE = (1/n) × Σ |y_i − p_i|`. It measures average absolute error in rating points.
- **RMSE (Root Mean Squared Error):** `RMSE = sqrt((1/n) × Σ (y_i − p_i)²)`. It gives more importance to large mistakes.
- **R²:** `R² = 1 − [Σ(y_i − p_i)² / Σ(y_i − mean(y))²]`. A higher value is generally better; 1 means perfect predictions.

RMSE is especially useful when large rating mistakes have a high cost, such as missing a very unhappy customer. A negative R² means the model is worse, on that evaluated set, than predicting the evaluation set's mean. We need a simple training-mean or training-median baseline because a complicated model is not useful if it cannot beat a simple rule. The training-mean baseline does **not** always have test R² exactly equal to zero: that occurs only when its prediction equals the test-set mean.

### 6. Challenges in sentiment analysis

**Negation:** Words such as “not” change meaning. For example, “the elevator was not reliable” is a complaint even though “reliable” is usually positive. **Mixed opinions:** A review can praise the room but criticize the price. **Sarcasm:** “Wonderful, another broken lift” may actually be negative. **Domain differences:** “Unpredictable” can be positive in an adventure story but negative when describing a flight schedule.

One useful method for negation is to keep negation words and include bigrams such as `not reliable` in TF-IDF. This can help the model learn that a negative phrase is different from a positive word. Its limitation is that it may miss long-distance negation and rare phrases, especially when a phrase appears too few times during training (Qu et al., 2010).

### 7. Research case study: predicting review ratings

**Paper:** Qu, Ifrim, and Weikum (2010), *The Bag-of-Opinions Method for Review Rating Prediction from Sparse Text Patterns*.

**Data:** The researchers evaluated rating predictions using Amazon reviews from three product categories: **books, DVDs, and music**. The task was to predict a review's **numeric rating from its text**.

**Features:** They compared simple unigram features, unigram-plus-bigram features, longer n-gram representations, and a special **bag-of-opinions** representation. A bag of opinions groups an opinion word with words that modify or negate it.

**Models:** The paper included a cumulative linear offset (CLO) comparison and introduced a **constrained ridge regression bag-of-opinions (CRR-BoO)** approach. The method combines learned opinion information with words relevant to a particular product category.

**Results:** In the paper's reported **DD+MD** comparison, the proposed CRR-BoO method achieved mean squared errors of **0.884 for books, 0.928 for DVDs, and 0.627 for music**. The unigram-plus-bigram comparison reported **1.403, 1.389, and 1.281** for the same categories. Lower MSE means a better result, so the proposed method performed better in this setting. These are the **paper's published results**, not results from my hotel dataset.

**Limitations:** The results come from the paper's selected product-review domains and evaluation design. Hotel reviews can contain different words and rating patterns, so these numbers cannot tell us how well a model will perform on the hotel dataset. The study also shows that simple words and short phrases may not fully describe complex opinions.

## References

- Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Morgan & Claypool. https://www.cs.uic.edu/~liub/FBS/SentimentAnalysis-and-OpinionMining.pdf
- Brauwers, G., & Frasincar, F. (2023). A survey on aspect-based sentiment classification. *ACM Computing Surveys*. https://doi.org/10.1145/3503044
- Qu, L., Ifrim, G., & Weikum, G. (2010). The bag-of-opinions method for review rating prediction from sparse text patterns. *Proceedings of COLING 2010*, 913–921. https://aclanthology.org/C10-1103/
- scikit-learn developers. (n.d.). *Linear models: Ridge, Lasso, and ordinary least squares*. https://scikit-learn.org/stable/modules/linear_model.html
- scikit-learn developers. (n.d.). *Regression metrics and scoring*. https://scikit-learn.org/stable/modules/model_evaluation.html

<!-- PRACTICAL_START -->
## Part B – Practical

All numbers in this section were produced by the two Python scripts using the local hotel dataset and `random_state=7`.

### Task 1 – Explore

The raw dataset has **30,000 rows** and a mean review score of **8.382**. There are **36 different score values**, **2,262** `No Positive` placeholders, and **7,914** `No Negative` placeholders. Missing-value counts are in `output.txt` under Processing Task 1.

### Task 2 – Clean and split

After removing placeholders, joining the two review fields, normalizing spaces, dropping empty reviews, and removing duplicate review texts, **29,379 reviews** remain. The 80/20 split gave **23,503 training reviews** (mean score **8.368**) and **5,876 test reviews** (mean score **8.382**). We did not use `stratify` because the target is a numeric regression score, not a category; exact-score stratification would change the task and may fail for rare scores.

### Task 3 – Baselines

The mean baseline has MAE **1.315** and RMSE **1.645**. The median baseline has MAE **1.257** and RMSE **1.697**. The **median baseline** has the lower test MAE. Median predictions often reduce absolute error, although the training median is not guaranteed to win on every test set.

### Task 4 – Five pipelines

I trained the five required TF-IDF regression pipelines using the same 80/20 split. Model 5 removes English stopwords; models 1–4 keep them. The comparison below shows the training error and the evaluation results for each model.

### Task 5 – Comparison and overfitting

| Model | Train MAE | Test MAE | Test RMSE | Test R² |
| --- | --- | --- | --- | --- |
| Linear Regression | 0.030 | 2.003 | 2.600 | -1.500 |
| Ridge 0.1 | 0.264 | 1.007 | 1.305 | 0.370 |
| Ridge 1 | 0.600 | 0.897 | 1.177 | 0.488 |
| Ridge 10 | 0.890 | 0.943 | 1.232 | 0.439 |
| Ridge 1 + stopwords | 0.633 | 0.930 | 1.220 | 0.450 |

The largest test-minus-training MAE gap belongs to **Linear Regression** in this run. For Ridge, the gaps at alpha 0.1, 1, and 10 are **0.743**, **0.297**, and **0.053** rating points, respectively. The smallest test MAE is from **Ridge 1**, but choosing a model after inspecting test results can make the estimate too optimistic. A correct approach is to use cross-validation or a validation set on training data to choose alpha, and keep the test set untouched for final evaluation.

### Task 6 – Manual metrics on five test reviews

| Review | True score | Model 3 predicted | Error (true − predicted) | Absolute error | Squared error |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.800 | 8.459 | 0.341 | 0.341 | 0.116 |
| 2 | 9.600 | 8.806 | 0.794 | 0.794 | 0.630 |
| 3 | 2.900 | 5.719 | -2.819 | 2.819 | 7.947 |
| 4 | 9.600 | 9.243 | 0.357 | 0.357 | 0.127 |
| 5 | 7.100 | 9.550 | -2.450 | 2.450 | 6.001 |

Manual MAE = (0.341 + 0.794 + 2.819 + 0.357 + 2.450) / 5 = **1.352**. Manual RMSE = sqrt((0.116 + 0.630 + 7.947 + 0.127 + 6.001) / 5) = **1.722**. Both match scikit-learn on the same five rows within floating-point precision.

### Task 7 – Keep predictions on the score scale

Model 3's raw test predictions range from **1.747** to **11.600**. After clipping to 2.5–10, MAE is **0.884**, RMSE is **1.170**, R² is **0.494**, and **65.1%** of predictions are within one point. Clipping improved the MAE because it moved invalid predictions back into the valid score range.

### Task 8 – Negation

| Review | Stopwords kept (model 3) | Stopwords removed (model 5) |
| --- | --- | --- |
| The corridor was not quiet at night and the curtains did not close properly. | 7.200 | 8.036 |
| The receptionist was not polite, and the bathroom was never warm. | 7.051 | 8.008 |
| The elevator did not arrive on time and the room was not ready. | 7.450 | 8.560 |

English stopword removal can delete important words such as `not`, `no`, and `never`. This can hide a complaint when the model reads a phrase without its negative word. The table shows the actual differences for my three new examples; a difference in prediction does not by itself prove which score is correct.

### Task 9 – What the model learned

Model 3's strongest negative features are: `rude`, `dirty`, `not`, `terrible`, `worst`, `poor`, `bad`, `nothing everything`, `broken`, `horrible`. Its strongest positive features are: `excellent`, `amazing`, `perfect`, `beautiful`, `not to`, `great`, `fantastic`, `best`, `not far`, `fault`. These words can make sense when they appear in the right context, but a word's weight is a pattern learned from the training data, not a fixed dictionary meaning.

I inspected the feature **`perfect`**, with weight **2.723**, and training reviews containing it:

- “The location is perfect The arabic staff is very rude he dont know how to treat people”
- “Staff were really helpful and room was perfect Front looked a bit shabby with the broken revolving door but don t be put off by this”
- “The room was lovely just a little small spaced However perfect for an overnight stay The location is 30 minutes from the center of London”

This feature received its weight because of the scores and nearby words in its training examples. The model learns correlations, so a surprising weight can reflect the types of reviews in which a word appears instead of the word's meaning by itself.

### Task 10 – Error analysis

| Rounded true-score band | Mean predicted score |
| --- | --- |
| 2 | 6.533 |
| 3 | 5.988 |
| 4 | 6.398 |
| 5 | 6.694 |
| 6 | 7.060 |
| 7 | 7.502 |
| 8 | 8.175 |
| 9 | 8.645 |
| 10 | 9.092 |

**Five largest overestimates:**

- True **3.800**, predicted **9.756**: “Wifi very good All staff in the slow everything”
- True **3.300**, predicted **9.130**: “Nothing Every thing”
- True **2.500**, predicted **8.127**: “Cruel uncompromising booking staff”
- True **2.500**, predicted **7.991**: “Hello 01 01 2017 we stayed in your hotel My name NYCYPORENKO OLEKSANDR for all of your services I paid cash because on this day you have not worked for the terminal an...”
- True **2.500**, predicted **7.915**: “Stayed at London s Hilton four weeks ago free wifi Stayed two weeks ago at Budapest s Hilton free wifi But in Vienna s Hilton you have to pay for internet access Even ...”

**Five largest underestimates:**

- True **9.600**, predicted **4.961**: “No regrigerator”
- True **9.200**, predicted **4.684**: “bed sheaths were not clean”
- True **10.000**, predicted **6.112**: “Room dising”
- True **9.200**, predicted **5.418**: “There were dirty food trays outside a lot of rooms”
- True **10.000**, predicted **6.303**: “Great style and service Couldn t get a table for dinner in jugged Hare until 9pm Friday which was no good as we travelled a long time and the phone wasn t answered in ...”

In the largest overestimate, the model predicted **9.756** for a true score of **3.800**; in the largest underestimate, it predicted **4.961** for a true score of **9.600**. One pattern to check is whether the model moves unusually low or high scores toward the common middle scores. Review text and numeric score do not always agree because guests may leave short, mixed, or unclear comments.

### Task 11 – Five new hotel reviews

| Original review | Type | Model 3 clipped score |
| --- | --- | --- |
| The rooftop garden was peaceful, the room had fresh towels, and check-in was very quick. | positive | 8.828 |
| I enjoyed the quiet reading corner and the helpful luggage service throughout my stay. | positive | 8.951 |
| The shower leaked onto the floor, and I waited a long time for a replacement room. | negative | 7.843 |
| There was dust on the desk, the door lock failed twice, and nobody answered my calls. | negative | 7.109 |
| The view across the city was beautiful, but the hallway was noisy and the internet was unreliable. | mixed | 8.740 |

The five examples include two positive reviews, two negative reviews, and one mixed review. The lowest predicted score was **7.109** and the highest was **8.951**. The mixed review can be difficult because it contains both praise and a complaint; checking its prediction against the other reviews helps us see how the model handles this.

### Practical conclusion – finding unhappy hotel guests

I would use model 3 only as an **early warning tool**, not as the final decision about a guest. In my test data, Ridge(alpha=1) had MAE **0.897** before clipping, compared with the training-mean baseline MAE **1.315**. An MAE around 0.9 means the average absolute error is about 0.9 rating points, which may be useful for trends but is not enough by itself to catch every unhappy guest. Overestimating a low score is worse for this business goal because the hotel may miss a guest who needs support; my biggest overestimate predicted **9.756** instead of **3.800**. I would review low-score predictions and suspicious complaints manually, and measure recall for unhappy guests before using the model in the hotel's workflow.
<!-- PRACTICAL_END -->
