# Assignment 6 – Sentiment Analysis

## Part A – Research
### 1. What is sentiment analysis?

Sentiment analysis (also called opinion mining) is the computational study of people's opinions, evaluations, attitudes and emotions expressed in text (Liu, 2012). Its basic output is the polarity of a text (positive, negative or neutral) or its intensity (for example a 1–5 star rating). Liu (2012) describes an opinion as a combination of a target (what is being evaluated), the sentiment towards it, the holder (who holds the opinion) and the time. Different levels of analysis look at different parts of that combination.

Level	Unit analysed	Question answered	Real-life example
Document-level	A whole review or post	Is this document, overall, positive or negative?	A booking site estimating the overall score of a hotel review from its full text, or classifying whole movie reviews as "thumbs up/down" (Pang, Lee & Vaithyanathan, 2002).
Sentence-level	Each sentence	Is this sentence subjective, and if so, positive or negative?	A brand-monitoring tool scoring each sentence of a customer-service chat, so "The agent was helpful." and "My refund still hasn't arrived." are labelled separately.
Aspect-based (ABSA)	Each aspect/feature mentioned	What is the sentiment towards each aspect?	From "Great location, but the room was tiny and noisy", extract location → positive, room size → negative, noise → negative (Hu & Liu, 2004; Pontiki et al., 2014). Hotels use this to see which department causes complaints.

Document-level analysis assumes the whole text expresses one opinion about one target, which is often false: our hotel reviews mix praise and complaints. Aspect-based analysis is the most informative but also the hardest, because it must find the aspects as well as their sentiment.

### 2. Classification vs. regression for sentiment
Classification predicts a category from a fixed set (e.g. positive / negative / neutral). It is evaluated with accuracy, precision, recall, F1 and the confusion matrix.
Regression predicts a continuous number (e.g. a score of 7.3 out of 10). It is evaluated with error measures such as MAE, RMSE and R² (James et al., 2021, ch. 2).

When to predict a class: when the decision downstream is categorical and the categories have no natural order or distance – "route to the complaints team or not", "is this tweet about the product at all?" – or when only coarse labels are available.

When to predict a number: when the target is genuinely quantitative and how far a prediction is wrong matters – predicting a 0–10 review score, tracking average satisfaction over time, or ranking reviews from most to least negative.

Ordinal targets (star ratings). A 1–5 star rating sits between the two. It is ordered (4 is better than 3), but the gaps are not guaranteed to be equal and the values are discrete.

Treated as classification, the model ignores order: predicting 1 star for a 5-star review counts as exactly as wrong as predicting 4 stars.
Treated as regression, the model uses order and distance and its errors are naturally "small" or "large", but it can predict impossible values (6.4 stars, or 11 out of 10) and assumes equal spacing.
Ordinal methods (e.g. ordinal logistic regression, or metric labelling) try to get the best of both (Gaudette & Japkowicz, 2009).

Pang and Lee (2005) compared exactly these choices on movie-review ratings (see the case study, Section 7) and found that neither framing won everywhere: it depended on how many rating classes were used. Our hotel score is a good fit for regression because it has 36 distinct values between 2.5 and 10.

### 3. Linear Regression on TF-IDF features

TF-IDF turns each review into a vector x with one column per word or bigram in the vocabulary (Manning et al., 2008, ch. 6). Linear Regression predicts the score as a weighted sum:

ŷ = b + w₁x₁ + w₂x₂ + … + w_px_p

where each wⱼ is the weight of term j and b is the intercept. Training (ordinary least squares, OLS) chooses the weights that minimise the sum of squared errors on the training set, Σ(yᵢ − ŷᵢ)² (James et al., 2021, ch. 3). A word with a negative weight pulls the predicted score down whenever it appears ("dirty"), and a word with a positive weight pushes it up ("excellent").

Why it overfits when features outnumber examples. With p features and n training examples, OLS has p free weights. If p ≥ n, there are more unknowns than equations, so (except in degenerate cases) there are infinitely many weight vectors that fit the training data perfectly (zero training error) (Hastie, Tibshirani & Friedman, 2009, ch. 3). The fit then uses rare words and bigrams – which appear in only a few reviews – to "memorise" each training review's exact score. Those weights become huge and arbitrary, and they produce wild predictions on new reviews. Even when p is a little below n, as in our data (61,286 features vs 23,503 training reviews, but with most features appearing in very few reviews), the same problem appears: our Linear Regression has a training MAE of 0.03 but a test MAE of 2.00, worse than always predicting the average.

### 4. Regularization: Ridge (L2) and Lasso (L1)

Regularization adds a penalty on the size of the weights to the training objective, so the model must trade a little training fit for simpler, smaller weights. This lowers variance (sensitivity to the particular training sample) at the cost of some bias (Hastie et al., 2009, ch. 3).

Ridge regression (Hoerl & Kennard, 1970) minimises

Σ(yᵢ − ŷᵢ)² + α Σ wⱼ²

The L2 penalty shrinks all weights towards zero, smoothly. Words that appear in very few reviews cannot get huge weights any more, because large weights now cost more than they gain.
Mathematically, adding α to the diagonal of XᵀX makes the problem always solvable with a unique solution, even when p > n.
alpha (α) sets the strength of the penalty. α = 0 gives ordinary Linear Regression (maximum flexibility, overfitting); larger α gives more shrinkage, a smaller gap between training and test error, but eventually underfitting because even useful words are shrunk. In our results the train–test MAE gap falls from 1.97 (α = 0) to 0.74, 0.30 and 0.05 as α goes 0.1 → 1 → 10, while test MAE is best at α = 1.

Lasso (Tibshirani, 1996) uses an L1 penalty instead: α Σ |wⱼ|.

	Ridge (L2)	Lasso (L1)
Penalty	Sum of squared weights	Sum of absolute weights
Effect on weights	Shrinks all weights, rarely exactly to zero	Shrinks and sets many weights exactly to zero
Feature selection	No – keeps every word	Yes – produces a sparse model with a short word list
Correlated features	Shares weight among them ("good", "very good")	Tends to pick one and drop the others somewhat arbitrarily
Computation	Closed-form solution, fast	Needs iterative optimisation
Good when	Many small, spread-out effects (typical for text)	Only a few features truly matter, or interpretability is the priority

Elastic Net combines both penalties (Zou & Hastie, 2005).

### 5. MAE, RMSE and R²

For n reviews with true scores yᵢ, predictions ŷᵢ and mean true score ȳ:

Metric	Formula	Meaning
MAE	(1/n) Σ |yᵢ − ŷᵢ|	Average size of an error, in score points.
RMSE	√[(1/n) Σ (yᵢ − ŷᵢ)²]	Square root of the average squared error; also in score points.
R²	1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²	Share of the variance in the scores explained by the model, compared with always predicting the mean.

When RMSE is more useful than MAE. Because errors are squared before averaging, RMSE punishes large errors much more than small ones: one error of 4 points adds 16 to the sum, the same as sixteen errors of 1 point. RMSE is therefore the better choice when big mistakes are especially costly (e.g. scoring a furious 2.5-point review as a happy 8) or when errors are roughly normal (Chai & Draxler, 2014). MAE is easier to explain and less sensitive to a few outliers (Willmott & Matsuura, 2005). RMSE is always ≥ MAE, and a large difference between them signals that some errors are very large.

Negative R². R² = 0 means the model is exactly as good as always predicting the average score; R² < 0 means it is worse than that constant guess. This happens to overfit models: our plain Linear Regression has R² = −1.50.

Why compare with a baseline. An error number on its own has no meaning: an MAE of 0.9 is excellent if scores vary by 10 points and terrible if most scores are identical. A trivial baseline (predict the training mean or median for every review) shows how much error you get without reading the text at all; a model is only useful to the extent that it beats it. In our data the mean baseline already has MAE 1.31, so a "good-looking" MAE of 1.0 would be only a modest improvement.

### 6. Challenges of sentiment analysis
Challenge	Description	Hotel example
Negation	Words such as not, no, never, nothing reverse or weaken the polarity of nearby words (Wiegand et al., 2010).	"The breakfast was not good." contains the positive word "good".
Mixed opinions	One review praises some aspects and criticises others, so one overall label is a compromise (Liu, 2012).	"Great location but the room was tiny and dirty."
Sarcasm and irony	The literal words are positive but the intended meaning is negative, often signalled only by context (Riloff et al., 2013).	"Lovely to be woken at 5 a.m. by the bin lorry. Five stars."
Domain differences	The same word has different polarity in different domains, so a model trained in one domain transfers poorly (Blitzer, Dredze & Pereira, 2007).	"Unpredictable" is good for a film plot but bad for hot water; "small" is fine for a phone but bad for a hotel room.

One method for handling negation: negation marking. Das and Chen (2001) and Pang et al. (2002) add a prefix such as NOT_ to every word between a negation word and the next punctuation mark. "The breakfast was not good, but the bed was comfy" becomes "the breakfast was not NOT_good, but the bed was comfy". Now NOT_good is a different feature from good and can learn a negative weight. A simpler alternative, which our Part B models use implicitly, is to include bigrams ("not good", "not clean") as features.

Limitation. The scope rule is a crude guess: negation does not always stop at punctuation, sometimes it applies to only one word, and some negations do not reverse polarity at all ("not only good but excellent", "nothing to complain about", "can't fault it"). Marking also doubles the vocabulary, so many NOT_ features are rare and poorly estimated (Wiegand et al., 2010). Our hotel data illustrates the problem: phrases like "nothing not to like" and "not far" are positive, while "not clean" is negative.

### 7. Case study – Pang & Lee (2005), "Seeing stars"

Task. Pang and Lee (2005) introduced the rating-inference problem: rather than deciding only whether a review is positive or negative, predict the reviewer's position on a multi-point rating scale.

Data. The data were movie reviews written by four critics (1,770, 902, 1,307 and 1,027 reviews each); the explicit ratings and the objective sentences were removed from the texts. Each critic's scale was mapped to a three-class and a four-class version (the extreme classes of a five-class version were too small). A small human study showed the task is hard even for people: when asked which of two reviews was more positive, people were right 100% of the time when the ratings were three or more notches apart, but only 83% at two notches and 69% at one notch.

Features. The reviews were represented with bag-of-words features for SVMs. In addition, the authors needed a measure of how similar two reviews are in sentiment. Plain term-overlap cosine did not work because distant rating classes shared about as much vocabulary as neighbouring ones, so they proposed positive-sentence percentage (PSP): a Naive Bayes sentence classifier, trained on 10,662 sentence snippets, labels each subjective sentence, and PSP is the share of positive sentences.

Models compared.

One-vs-all (OVA) SVM – treats each rating as an unordered class.
SVM regression – treats the rating as a number.
Metric labelling on top of each (ova+PSP, reg+PSP) – adjusts predictions so that reviews with similar PSP get similar ratings.

Evaluation used 10-fold cross-validation accuracy with paired t-tests.

Results. On the four-class task regression beat OVA, but on the three-class task OVA beat regression for every author. Metric labelling improved both, giving the best three-class results. On a larger set of 5,394 reviews from 496 authors:

Model	3-class accuracy	4-class accuracy
Majority baseline	52.4%	38.8%
SVM regression	61.4%	51.9%
reg + PSP	61.5%	52.7%
OVA SVM	65.4%	53.8%
ova + PSP	66.3%	54.6%

Relevance to this assignment. This study connects directly to Sections 2 and 5: whether to treat an ordinal rating as a class or a number is an empirical question, and every model was judged against a simple majority baseline. It also shows that fine-grained ratings are hard – even humans struggle with ratings one notch apart – which helps explain why our regression models leave half the variance unexplained (R² ≈ 0.49).

## Part B – Practical

All results below come from output.txt, produced by data_processing_practice.py and regression_practice.py (split test_size=0.2, random_state=7; TfidfVectorizer(ngram_range=(1, 2), min_df=2) in every model).

Comparison table (Task 5)
Model	Train MAE	Test MAE	Test RMSE	Test R²	Gap (test − train MAE)
Mean baseline	–	1.3149	1.6445	−0.0001	–
Median baseline	–	1.2569	1.6968	−0.0646	–
1. LinearRegression	0.0298	2.0025	2.6000	−1.4996	1.9728
2. Ridge(alpha=0.1)	0.2643	1.0075	1.3048	0.3704	0.7431
3. Ridge(alpha=1)	0.6004	0.8971	1.1765	0.4881	0.2966
4. Ridge(alpha=10)	0.8902	0.9430	1.2319	0.4388	0.0528
5. Ridge(alpha=1) + stop words	0.6334	0.9304	1.2195	0.4501	0.2970
Hand calculation (Task 6) – model 3, first five test reviews
Review	True	Predicted	Error (ŷ − y)	|Error|	Error²
1	8.8	8.4593	−0.3407	0.3407	0.1161
2	9.6	8.8064	−0.7936	0.7936	0.6298
3	2.9	5.7191	+2.8191	2.8191	7.9473
4	9.6	9.2434	−0.3566	0.3566	0.1272
5	7.1	9.5496	+2.4496	2.4496	6.0006
MAE = (0.3407 + 0.7936 + 2.8191 + 0.3566 + 2.4496) / 5 = 6.7596 / 5 = 1.3519
RMSE = √[(0.1161 + 0.6298 + 7.9473 + 0.1272 + 6.0006) / 5] = √(14.8210 / 5) = √2.9642 = 1.7217

Both match mean_absolute_error and root_mean_squared_error on the same five reviews (the script prints match: True). RMSE is much larger than MAE here because two of the five errors (2.82 and 2.45) are large, and squaring makes them dominate.

### Task 1 – Explore. 

The file has 30,000 rows and no missing values (pandas counts 0 in every column). The placeholder "No Positive" fills 2,262 Positive_Review fields (7.5%) and "No Negative" fills 7,914 Negative_Review fields (26.4%); 8 rows have both. Reviewer_Score has 36 different values between 2.5 and 10, with a mean of 8.382 and a median of 8.8. The distribution is strongly skewed towards high scores (10.0 is the most common value, with 6,754 reviews).

### Task 2 – Clean and split. 

Removing placeholders and joining the two fields does not drop rows (30,000); removing empty reviews leaves 29,983 (17 removed: reviews with no text left after the placeholders were blanked) and removing duplicate texts leaves 29,379. The training set has 23,503 reviews (mean 8.368) and the test set 5,876 (mean 8.382). We do not use stratify because the target is a continuous number with 36 values, not a class label; stratification needs discrete groups with enough members each, and some scores occur only once or twice. With almost 30,000 reviews, a random split already gives both sets nearly the same distribution, as the means show.

### Task 3 – Baselines. 

Always predicting the training mean (8.368) gives MAE 1.3149 and RMSE 1.6445; always predicting the training median (8.8) gives MAE 1.2569 and RMSE 1.6968. The median has the lower MAE because the median is the single value that minimises the sum of absolute errors, while the mean minimises the sum of squared errors – which is why the mean wins on RMSE. Because the scores are skewed (many 9.6–10, a long tail of low scores), the mean is pulled down by the low scores, whereas the median sits closer to where most reviews are.

### Task 4 – Five pipelines. 

All five were trained on the same split; results are in the table above. The TF-IDF vocabulary has 61,286 features (41,349 with stop words removed) for only 23,503 training reviews, so there are far more word features than examples. Every Ridge model beats both baselines, whereas plain Linear Regression is much worse than the baselines.

### Task 5 – Comparison. 

Model 1 (Linear Regression) overfits most: training MAE 0.03 vs test MAE 2.00 (gap 1.97) and test R² of −1.50 – it memorised the training reviews. As alpha grows the gap shrinks steadily (0.74 at α = 0.1, 0.30 at α = 1, 0.05 at α = 10), because stronger shrinkage stops the model fitting noise; but test MAE is best at α = 1, since α = 10 starts to underfit (training MAE rises to 0.89). Choosing alpha by looking at the test set is a problem because the test set then becomes part of model selection: the chosen score is optimistically biased and no longer an honest estimate for new reviews. The proper way is to pick alpha with cross-validation on the training set only (e.g. RidgeCV or GridSearchCV with 5 folds), or with a separate validation split, and use the test set once at the end.

### Task 6 – Metrics by hand. 

See the hand calculation above: MAE = 1.3519 and RMSE = 1.7217 for the first five test reviews, matching scikit-learn exactly. These five happen to include two large overestimates, so they are worse than model 3's overall test MAE (0.897).

### Task 7 – Keep predictions on the scale. 

Model 3's test predictions range from 1.747 to 11.600: 1 prediction is below 2.5 and 302 are above 10, which is impossible on this scale. After np.clip(…, 2.5, 10), MAE improves from 0.8971 to 0.8835, RMSE from 1.1765 to 1.1703, R² from 0.4881 to 0.4936, and the share of predictions within 1 point of the truth rises from 64.77% to 65.11%. Clipping helped – slightly – because every true score lies between 2.5 and 10, so moving an out-of-range prediction to the nearest boundary can only reduce (never increase) its error; the gain is small because only about 5% of predictions were out of range.

### Task 8 – Negation. 

For "the breakfast was not good", model 3 predicts 7.04 while model 5 predicts 8.70; for "the room was not clean and the staff were not friendly", 4.33 vs 9.14; and for "nothing was wrong, I would never complain about this hotel", 7.15 vs 8.79. scikit-learn's English stop-word list contains not, no, nothing, never, none, nor, cannot, without, so model 5 sees only "breakfast good", "room clean", "staff friendly" – the negation is deleted and the review looks positive. Model 3 keeps "not" (one of its strongest negative words, −5.15) and the bigrams "not good", "not clean", so it moves the score in the right direction. For sentiment, removing standard stop words is harmful because it removes the negation words.

### Task 9 – What the model learned. 

The 10 most negative weights are rude, dirty, not, terrible, worst, poor, bad, "nothing everything", broken, horrible, and the 10 largest positive weights are excellent, amazing, perfect, beautiful, "not to", great, fantastic, best, "not far", fault. Most make sense as obvious praise or complaint words. "nothing everything" comes from our joining step: a guest who wrote "Nothing" in the positive field and "Everything" in the negative field was very unhappy. "not to" and "not far" are positive because of phrases like "nothing not to like" and "not far from the station". The most surprising is "fault" (+2.43), a negative-sounding word. It appears in 229 training reviews with a mean score of 9.16 (vs 8.37 overall), and the examples show why: "Can t fault the hotel…", "Couldn t fault it…". Our tokenizer splits "can't" into "can" and a dropped "t", so the model only sees "fault", which in this corpus almost always appears in the phrase "couldn't fault" – strong praise.

### Task 10 – Error analysis. 

The average clipped prediction is far too high for unhappy guests and somewhat too low for the happiest ones: for true scores around 2–3 the mean prediction is 6.5 and 6.0, for 5 it is 6.7, for 8 it is 8.2 and for 10 it is 9.1. The model pulls everything towards the average (about 8.4), because high scores dominate the training data and Ridge shrinks extreme weights. Overestimates (e.g. true 3.8 → 9.76 for "Wifi very good All staff in the slow everything", true 3.3 → 9.13 for "Nothing Every thing", true 2.5 → 8.13 for "Cruel uncompromising booking staff"): very short, vague or rare-word reviews that contain a positive word, or long narrative complaints that never use the usual negative vocabulary. "Nothing Every thing" was a positive field "Nothing" and a negative field "Every thing", but once joined the model cannot tell which was which. Underestimates (e.g. true 9.6 → 4.96 for "No regrigerator", true 9.2 → 4.68 for "bed sheaths were not clean", true 9.2 → 5.42 for "dirty food trays outside a lot of rooms"): guests who were happy overall but wrote only their small complaint. The text and the score do not always agree: the review text is often a partial comment, and the score reflects the whole stay.

### Task 11 – New reviews. 

The two positive reviews get the maximum 10.00, the two negative reviews 2.98 and 3.19, and the mixed review 6.61. The direction of every prediction is right and the mixed review lands sensibly in the middle. What surprised me is how extreme the negative predictions are, given that real low-score reviews in the test set were predicted around 6 on average. My reviews pack several strong complaint words ("dirty", "broken", "rude", "terrible") into one short text, whereas real unhappy guests often write longer, more varied or mixed texts – so the model is much better on clear-cut text than on real reviews.

Would I use model 3 to find unhappy guests?

I would use model 3 only as a first filter, not as the decision-maker, and an overall MAE of about 0.9 (0.88 after clipping) is not good enough evidence for this use. The MAE is an average dominated by the many happy guests: for the reviews that matter most here it is much worse – the band table shows an MAE of 4.03 for true scores around 2.5, 2.85 around 3 and 2.38 around 4, and the average prediction for a 2.5-point review is 6.5, which looks like a satisfied guest. For this use overestimating is worse than underestimating: an overestimate hides an unhappy guest (the hotel loses the chance to respond and recover them), while an underestimate only means staff read a review that turns out to be fine – like the 9.6-point "No regrigerator" review predicted at 4.96. So instead of trusting the predicted number, I would flag every review with a clipped prediction below a generous threshold (for example 7.5), choosing it on validation data to catch most low scores, and check how many unhappy guests it catches. A better design would keep the positive and negative fields as separate inputs (so "Nothing" / "Everything" keeps its meaning), and train a classifier for "unhappy guest" (e.g. score ≤ 5) with class weights, evaluated on recall for that class rather than on overall MAE.

## References

Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. In Proceedings of ACL 2007 (pp. 440–447).

Chai, T., & Draxler, R. R. (2014). Root mean square error (RMSE) or mean absolute error (MAE)? – Arguments against avoiding RMSE in the literature. Geoscientific Model Development, 7(3), 1247–1250. https://doi.org/10.5194/gmd-7-1247-2014

Das, S., & Chen, M. (2001). Yahoo! for Amazon: Extracting market sentiment from stock message boards. In Proceedings of the Asia Pacific Finance Association Annual Conference (APFA).

Gaudette, L., & Japkowicz, N. (2009). Evaluation methods for ordinal classification. In Advances in Artificial Intelligence (Canadian AI 2009), LNCS 5549 (pp. 207–210). Springer.

Hastie, T., Tibshirani, R., & Friedman, J. (2009). The elements of statistical learning (2nd ed.). Springer.

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. Technometrics, 12(1), 55–67.

Hu, M., & Liu, B. (2004). Mining and summarizing customer reviews. In Proceedings of the 10th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 168–177).

James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). An introduction to statistical learning (2nd ed.). Springer.

Liu, B. (2012). Sentiment analysis and opinion mining. Morgan & Claypool.

Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to information retrieval. Cambridge University Press.

Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales. In Proceedings of ACL 2005 (pp. 115–124). https://aclanthology.org/P05-1015

Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. In Proceedings of EMNLP 2002 (pp. 79–86).

Pontiki, M., Galanis, D., Pavlopoulos, J., Papageorgiou, H., Androutsopoulos, I., & Manandhar, S. (2014). SemEval-2014 Task 4: Aspect based sentiment analysis. In Proceedings of SemEval 2014 (pp. 27–35).

Riloff, E., Qadir, A., Surve, P., De Silva, L., Gilbert, N., & Huang, R. (2013). Sarcasm as contrast between a positive sentiment and negative situation. In Proceedings of EMNLP 2013 (pp. 704–714).

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. Journal of the Royal Statistical Society: Series B, 58(1), 267–288.

Wiegand, M., Balahur, A., Roth, B., Klakow, D., & Montoyo, A. (2010). A survey on the role of negation in sentiment analysis. In Proceedings of the Workshop on Negation and Speculation in Natural Language Processing (pp. 60–68).

Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Climate Research, 30(1), 79–82.

Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. Journal of the Royal Statistical Society: Series B, 67(2), 301–320.