## Part A: Research Answers

### 1. Sentiment analysis and its three levels

**Definition.** Sentiment analysis (opinion mining) is the NLP task of automatically identifying the opinion, attitude or emotion expressed in text, usually as a polarity (positive, negative, neutral) or an intensity score.

| Level | Unit labelled | Real-life example |
|---|---|---|
| **Document-level** | The whole review or article gets one label. It assumes one opinion about one entity. | A full Amazon laptop review is classified as 4 stars or "positive". |
| **Sentence-level** | Each sentence is labelled separately, often after deciding whether it is opinionated at all. | Tweets about a phone launch: "The battery lasts all day" is positive, "The screen is too dim" is negative, "It ships Friday" is neutral. |
| **Aspect-based (ABSA)** | A sentiment is assigned to each aspect mentioned. | "The food was excellent but the service was painfully slow": food is positive, service is negative. A restaurant platform can rank places on service separately from food. |

Each level is finer than the last. Document-level analysis hides mixed opinions, and aspect-based analysis is the most informative but also the hardest.

### 2. Classification vs. regression

- **Classification** predicts a discrete label from a fixed set (positive / neutral / negative) and is evaluated with accuracy or F1. A wrong answer is simply wrong.
- **Regression** predicts a continuous number (for example a score from 2.5 to 10) and is evaluated with MAE, RMSE and R². A wrong answer is wrong by some amount.

**Predict a class when** the categories are the real decision (route a complaint, flag toxic content) or when labels have no meaningful distance (joy / anger / fear). **Predict a number when** magnitude matters: ranking hotels by how positive their reviews are, tracking average sentiment over time, or measuring intensity ("good" vs "fantastic").

**Ordinal targets such as star ratings** are ordered but not truly numeric: the gap between 1 and 2 stars need not equal the gap between 4 and 5.

| Treated as | Advantage | Drawback |
|---|---|---|
| Classes (1–5) | No assumption about spacing. | Ignores order: predicting 4 for a true 5 is as wrong as predicting 1. Needs enough examples per class. |
| Numbers | Respects order, so near misses cost less. | Assumes equal spacing. Predictions must be rounded or clipped to the valid range. Tends to pull predictions toward the middle. |

Ordinal regression (predicting "rating > k?" for each threshold) sits between the two. A practical approach is to try both and compare them with an order-aware metric such as MAE on the rating scale.

### 3. How Linear Regression predicts from TF-IDF, and why it overfits

**TF-IDF** turns each document into a vector with one entry per vocabulary word. The entry is high when the word is frequent in this document but rare across the corpus:

tf-idf(t, d) = tf(t, d) × log(N / df(t))

(libraries use slightly different smoothed variants).

**Linear Regression** predicts the score as a weighted sum of these features:

ŷ = b + w₁x₁ + w₂x₂ + … + w_p x_p

Training chooses the weights that minimize Σ(yᵢ − ŷᵢ)². Each weight is that word's contribution to the score: "excellent" gets a positive weight and "dirty" a negative one.

**Why it overfits when there are more features (p) than examples (n):**
- With p > n, the system Xw = y has infinitely many exact solutions, so the model can reach zero training error by memorizing each review. XᵀX is singular, so ordinary least squares has no unique answer.
- Rare words (typos, names, one-off phrases) appear in only one or two reviews. The model uses them as fingerprints and gives them huge weights that explain that single review exactly.
- This fits noise instead of signal: training error is near zero while test error is large, and the weights are huge and unstable.

### 4. Regularization, Ridge and Lasso

**Regularization** adds a penalty on the size of the weights to the loss, so the model must trade fit against simplicity. This reduces variance at the cost of a little bias.

**Ridge (L2)** minimizes: Σ(yᵢ − ŷᵢ)² + α · Σ wⱼ²

The closed-form solution is w = (XᵀX + αI)⁻¹Xᵀy; adding αI makes the matrix invertible even when p > n.

**`alpha` controls the strength of the penalty:** alpha = 0 is ordinary Linear Regression; small alpha gives light shrinkage; large alpha shrinks all weights toward zero and underfits (in the extreme the model predicts the mean). Choose it by validation or cross-validation. Ridge shrinks weights but almost never sets them exactly to zero.

| | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | α Σ wⱼ² | α Σ \|wⱼ\| |
| Effect | Shrinks all weights smoothly. | Drives many weights to exactly 0 (sparse model). |
| Feature selection | No. | Yes, built in. |
| Correlated words ("great", "excellent") | Spreads weight across them. | Tends to keep one and drop the others. |
| Interpretability | All words kept. | A short list of influential words. |

When p > n, Lasso can keep at most n features. Elastic Net combines both penalties.

### 5. Regression metrics

Let yᵢ be the true value, ŷᵢ the prediction, ȳ the mean of the true values, and n the number of examples.

- **MAE** = (1/n) Σ |yᵢ − ŷᵢ|: the average error in the original units.
- **RMSE** = √[(1/n) Σ (yᵢ − ŷᵢ)²]: also in the original units, but squaring makes large errors count more.
- **R²** = 1 − SS_res / SS_tot, where SS_res = Σ(yᵢ − ŷᵢ)² and SS_tot = Σ(yᵢ − ȳ)². It is the fraction of the variance in the scores that the model explains.

**When RMSE is more useful than MAE:** when large mistakes are disproportionately costly. Predicting 9 for a true 3 is far worse than being off by one point several times; RMSE penalizes that and MAE does not. RMSE ≥ MAE always, and a large gap between them signals a few big errors. MAE is easier to explain and more robust to outliers.

**Negative R²** means the model is worse than the trivial predictor that always outputs the mean (which scores R² = 0). It happens on test data when a model badly overfits.

**Why compare with a baseline:** a metric has no meaning on its own. An MAE of 0.9 sounds good, but if the mean or median predictor already gets about 1.3 on a skewed dataset, the model's real gain is the difference. Always compare with a mean/median baseline and ideally a simple model; a complex model that cannot beat them has learned nothing useful.

### 6. Main challenges of sentiment analysis

Sentiment analysis is hard because people do not always state opinions directly. Four important challenges are negation, mixed opinions, sarcasm and domain differences.

**6.1 Negation.** Words such as *not, never, no, cannot* can reverse the polarity of an expression: "The hotel was good" is positive, "The hotel was not good" is negative. A bag-of-words model sees "good" and may score it positive. Negation can also be subtle ("not bad", "I cannot say the service was excellent").

*Method: negation marking.* Detect a negation cue and mark the words in its scope, usually until the next punctuation mark. "The room was not clean." becomes "The room was not NOT_clean.", so the model learns "clean" and "not clean" as different features. (This technique goes back to Das & Chen, 2001, and was used by Pang, Lee & Vaithyanathan, 2002.) A variant merges the cue and the next word into one feature such as `not_clean`.

*Limitations.* Finding the true scope of negation is difficult. In "The room was not only clean but also comfortable", "not" is not a negative opinion, and a simple rule would wrongly mark "clean". The rule also struggles with double negation, long sentences and complex grammar, and it doubles the vocabulary (`clean` and `NOT_clean`), which makes the features sparser and overfitting more likely. More context-aware methods, such as parse-based scope detection or transformer models, handle negation better.

**6.2 Mixed opinions.** One review can praise some aspects and criticize others: "The hotel location was excellent, and the staff were friendly, but the room was dirty and the breakfast was poor." A document-level model must collapse this into one label and hides what the guest liked and disliked. Aspect-based sentiment analysis solves this by giving a sentiment per aspect (location +, staff +, room −, breakfast −). For score prediction, a single predicted number necessarily averages the aspects.

**6.3 Sarcasm.** Sarcasm uses words whose literal meaning is opposite to the writer's real feeling: "Wonderful! I waited three hours just to check into the hotel." A model that sees "Wonderful" may call it positive. Models can use the surrounding context and background knowledge, or combine text with other signals such as audio or images. It remains hard because people express sarcasm in many ways and the intent is not always clear from the text alone.

**6.4 Domain differences.** A model trained in one domain often performs poorly in another because word sentiment depends on the subject. "Unpredictable" is positive for a movie plot but negative for a car's brakes; "The phone is small" may be praise, while "The room is small" is a complaint. A restaurant model also meets different vocabulary in hotel reviews (food and taste vs rooms and cleanliness). Domain adaptation or fine-tuning on target-domain labels helps, but labelled data for every domain is expensive.

**Conclusion.** Sentiment analysis needs more than a list of positive and negative words: it must consider negation, context, mixed opinions, sarcasm and the subject being discussed. Sarcasm detection, context dependence and cross-domain performance remain open research areas.

### 7. Case study: hotel rating prediction from guest reviews

**Reference.** Nikolić, M., Stojanović, M., & Marjanović, M. (2026). *Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis.* Computers, 15(6), 374. https://doi.org/10.3390/computers15060374

**Aim.** The study predicts the numerical rating a guest gave from the text of their review. Its main contribution is a leakage-controlled evaluation protocol: the data are split chronologically before any vectorizer fitting or training, and review reliability is modelled with features that do not use the target rating, while the test set is never filtered. It also asks whether neural language models beat traditional TF-IDF models. It extends a 2025 conference paper that predicted the hotel's average rating, so the two sets of results are not comparable.

**Data.** A public Booking.com dataset of 26,675 reviews from 819 hotels (July 2018 to July 2021). After removing records with missing ratings, missing text or no alphanumeric content, 26,384 reviews remain. The target is the individual reviewer rating on a 1–10 scale. The data are strongly skewed: 88.7% of ratings are 7 or above, so low ratings are rare and hard to predict. The chronological split is 18,468 training, 2,639 validation and 5,277 test reviews. The test period (March 2020 to July 2021) falls inside the COVID-19 pandemic, so it is a real temporal shift.

**Features.** The text input is the review title, review body and reviewer tags joined together. Traditional models use TF-IDF with unigrams and bigrams, optionally with extra numeric features (review length, sentiment scores, reviewer history and rating-independent reliability signals). The recurrent models learn trainable word embeddings; the transformer models use pretrained representations.

**Models compared.** (1) TF-IDF + Ridge regression; (2) recurrent networks: LSTM, BiLSTM and BiLSTM with attention; (3) transformers fine-tuned for regression: DistilBERT, BERT, RoBERTa, MobileBERT and TinyBERT. All were evaluated on the same unfiltered chronological test set.

**Results.** Metrics are on the original 1–10 scale.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| TF-IDF Ridge (with reliability and metadata features, strongest classical baseline) | 0.5913 | 0.8778 | 0.7182 |
| BiLSTM + Attention (lowest MAE among recurrent models) | 0.5353 | not listed | not listed |
| **DistilBERT (best overall)** | **0.4370** | **0.6979** | **0.8217** |

The paper's Table 6 gives the full results for the other models. DistilBERT had the lowest error, and its predictions were on average within about 0.44 rating points of the true score. The standard BiLSTM had the best recall of low-rated reviews. The authors caution that, with few seeds and overlapping standard deviations among the strongest models, the ranking is indicative rather than statistically proven.

All models were weakest on rare low ratings. For reviews rated 1–3, DistilBERT reduced MAE from 2.478 (Ridge) to 1.734, but it still overestimated very negative reviews (in the selected run, mean true rating 1.90 vs mean prediction 3.58).

**Conclusion and relevance.** Customer review text can predict a numerical hotel rating. TF-IDF + Ridge is a strong baseline, and transformers improved on it, with DistilBERT best. This is closely related to my practical project because both predict hotel review scores from text and compare Ridge with other models. The results should not be assumed to hold for other datasets, because performance depends on the data, language, rating distribution and evaluation method.

---

## Part B: Practical

All numbers below come from my own run (`Output.text`). Data: 29,379 cleaned hotel reviews; random 80/20 split (`RANDOM_STATE = 7`), giving 23,503 training and 5,876 test reviews. Target: review score from 2.5 to 10.

### Comparison table (task 5)

| Model | Training MAE | Test MAE | Test RMSE | Test R² | MAE gap (test − train) |
|---|---:|---:|---:|---:|---:|
| 1. LinearRegression | 0.0298 | 2.0025 | 2.5999 | −1.4996 | 1.9728 |
| 2. Ridge alpha=0.1 | 0.2643 | 1.0075 | 1.3048 | 0.3704 | 0.7431 |
| **3. Ridge alpha=1** | 0.6004 | **0.8971** | **1.1765** | **0.4881** | 0.2966 |
| 4. Ridge alpha=10 | 0.8902 | 0.9430 | 1.2319 | 0.4388 | 0.0528 |
| 5. Ridge alpha=1 + stopwords | 0.6334 | 0.9304 | 1.2195 | 0.4501 | 0.2970 |

Baselines on the same test set: mean prediction (8.368) gives MAE 1.315 and RMSE 1.645; median prediction (8.8) gives MAE 1.257 and RMSE 1.697.

### Hand calculation (task 6): model 3, first five test reviews

Error = predicted − true.

| # | True | Predicted | Error | Absolute error | Squared error |
|---|---:|---:|---:|---:|---:|
| 1 | 8.800 | 8.459 | −0.341 | 0.341 | 0.1163 |
| 2 | 9.600 | 8.806 | −0.794 | 0.794 | 0.6304 |
| 3 | 2.900 | 5.719 | 2.819 | 2.819 | 7.9468 |
| 4 | 9.600 | 9.243 | −0.357 | 0.357 | 0.1274 |
| 5 | 7.100 | 9.550 | 2.450 | 2.450 | 6.0025 |
| **Sum** | | | | **6.761** | **14.8234** |

- MAE = 6.761 / 5 = **1.352**
- RMSE = √(14.8234 / 5) = √2.9647 = **1.722**

Both closely match the sklearn results (1.35192 and 1.72168) due to rounding. RMSE is larger than MAE because two reviews (errors of 2.82 and 2.45) dominate the squared sum.

### Short answers, tasks 1–11

**1. Clean dataset.** Cleaning reduced 30,000 raw rows to 29,379: 17 empty reviews and 604 duplicates were dropped, and no text is missing. Scores range from 2.5 to 10 with 36 distinct values. The mean (8.37) is below the median (8.8), so the scores are skewed toward high values.

**2. Train/test split.** The 80/20 split gives 23,503 training and 5,876 test reviews with nearly identical mean scores (8.368 vs 8.382). We do not use stratify because this is a regression task with continuous numerical targets; stratification is mainly used in classification to preserve class proportions. A random split is appropriate here, although the training and test score distributions should still be checked, as the close means suggest they match. Duplicates were removed before splitting, so the same text cannot appear in both sets.

**3. Baselines.** The median baseline has the lower MAE (1.257 vs 1.315) and the mean baseline has the lower RMSE (1.645 vs 1.697). This is expected, since the median minimizes absolute error and the mean minimizes squared error. Any useful model must beat roughly 1.26 MAE and 1.65 RMSE.

**4. Five pipelines.** Model 3 (Ridge, alpha=1) is best on every test metric (MAE 0.897, RMSE 1.177, R² 0.488) and beats the best baseline MAE by about 29% (1.257 → 0.897). Alpha should not be selected using the test set; it should be chosen with cross-validation or a validation set, and the test set kept for the final evaluation only. In my run I compared the alpha values on the test set (alpha=1 had the lowest test MAE, 0.8971), so the reported test performance may be slightly optimistic and alpha=1 should be confirmed with cross-validation.

**5. Comparison and overfitting.** Plain LinearRegression nearly memorizes the training data (training MAE 0.03) but fails on test (MAE 2.00, R² −1.50), which is worse than the mean baseline, so it overfits badly. Raising alpha shrinks the train–test gap (0.74 → 0.30 → 0.05) but raises training error. Test MAE is lowest at alpha=1, and alpha=10 starts to underfit.

**6. Manual metrics.** My hand-calculated MAE (1.352) and RMSE (1.722) closely match the sklearn results due to rounding. Most of the error comes from two reviews that were overestimated by about 2.5 to 2.8 points.

**7. Clipping.** Raw predictions ranged from 1.75 to 11.6, which falls outside the valid 2.5–10 scale. Clipping improved all three metrics in my experiment (MAE 0.8971 → 0.8835, RMSE 1.1765 → 1.1703, R² 0.4881 → 0.4936) because some predictions were outside the valid rating range. However, clipping does not guarantee a meaningful improvement on every dataset, since the gain depends on how many predictions fall outside the range. 65.11% of clipped predictions are within 1 point of the true score.

**8. Negation.** Model 5 (stop words removed) predicts higher scores than model 3 for all three test sentences (e.g. 6.73 vs 5.04 for "not clean"). Model 3 itself handles negation poorly: "The breakfast was not good…" still gets 7.8. The English stop-word list deletes "not", so model 5 loses it entirely. Its gain on the third sentence (5.73 → 6.14) is a coincidence of that sentence, not understanding. Stop-word removal also made overall test MAE worse (0.897 → 0.930).

**9. Learned words.** The most negative weights are sensible complaint words (rude −5.90, dirty −5.58, terrible, worst, broken), and the most positive are praise words (excellent +3.17, amazing, perfect). The surprises are "not" (−5.15) alongside "not to" (+2.68) and "not far" (+2.47), and "fault" (+2.43). Guests write "couldn't fault the hotel", so in this dataset "fault" appears in praise. This shows the model learns word co-occurrence, not meaning or negation. "nothing everything" (−3.71) most likely comes from joining a "Nothing" positive part with an "Everything" negative part, which is my inference, not something the output proves.

**10. Error analysis.** Predictions are squeezed toward the middle: true scores of 2–4 average predictions of 6.0–6.5, and true 10s average 9.09. The biggest overestimates are very short, vague or off-topic reviews ("Nothing Every thing", true 3.3, predicted 9.13) or complaints phrased with positive-looking words (the Hilton wifi review, true 2.5, predicted 7.92). The biggest underestimates are short reviews that mention a small problem but come from guests who still scored 9–10 ("No regrigerator", true 9.6, predicted 4.96).

**11. New reviews.** The two positive reviews get 9.50 and 9.97, the two negative reviews get 4.99 and 5.03, and the mixed review gets 7.75, so the ordering is sensible. However, the clearly negative reviews land near 5, not near the 2.5–4 range a very unhappy guest would give, which matches the compression toward the mean seen in task 10.

### Business question: finding unhappy guests

I would use model 3 only as a screening and ranking tool, not as the sole detector, and an MAE of about 0.9 is not good enough on its own to rely on. The headline numbers are respectable: MAE 0.897 is about 29% better than the median baseline (1.257), R² is 0.49, and 65% of predictions are within 1 point. But MAE is an average dominated by the many satisfied guests, and the error analysis shows it is worst exactly where the hotel cares: true scores of 2–4 are predicted around 6–6.5 on average, and the five largest overestimates were all guests with true scores of 2.5–3.8 predicted at 7.9–9.8. Overestimating is therefore the worse mistake for this use: an unhappy guest scored as happy is never contacted, while underestimating only creates a false alarm (e.g. "No regrigerator", true 9.6, predicted 4.96) that costs a staff member a minute. So the hotel should flag reviews below a fairly high predicted-score threshold (chosen to favor recall over precision) and have a person read the flagged reviews. To judge this properly, precision and recall should be measured for the "unhappy" class (for example, true score below 6): recall = TP / (TP + FN) is the share of truly unhappy guests the model catches, and precision = TP / (TP + FP) is the share of flagged guests who are truly unhappy. Because missing an unhappy guest is worse than a false alarm, recall should be prioritized when choosing the flagging threshold. I have not computed these yet, because my script reports only MAE, RMSE and R². Also, I compared alpha values on the test set, so the reported test scores are slightly optimistic; cross-validation or a separate validation set would give a fairer estimate.
