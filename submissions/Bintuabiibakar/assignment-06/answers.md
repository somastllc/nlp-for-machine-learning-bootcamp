# Assignment 6

## Research (draft — case study results not independently verified)

### 1.
Sentiment analysis identifies opinions in text. Document level: overall hotel review; sentence level: “the room was clean”; aspect level: room positive, breakfast negative within one review.

### 2.
Classification predicts categories, regression predicts numbers. Star ratings are ordered categories; regression assumes meaningful numerical distances, whereas ordinal classification explicitly models order.

### 3.
Linear regression predicts b+w·x from TF-IDF features. With many features relative to examples, numerous coefficient combinations can fit training noise, increasing variance and test error.

### 4.
Ridge minimizes squared residuals plus alpha times squared coefficient norm. Larger alpha shrinks coefficients. Lasso uses absolute coefficient penalties and can set coefficients exactly to zero.

### 5.
MAE=mean(|y-p|), RMSE=sqrt(mean((y-p)^2)), R²=1-SSE/SST. RMSE emphasizes large errors; negative R² means worse squared error than predicting the test mean. Compare against training mean/median baselines.

### 6.
Negation reverses or modifies polarity; mixed reviews combine opinions; sarcasm can invert literal meaning; domain differences alter associations. Bigrams preserve “not clean” but fail on long-distance negation.

### 7.
Case study to verify: Pang and Lee (2005), Seeing Stars: Exploiting Class Relationships for Sentiment Categorization with Respect to Rating Scales. It studies rating-scale prediction from movie reviews and compares approaches exploiting class relationships. Exact features and results require checking the paper.

## Practical

1–2. See printed score distribution and cleaning counts. Regression uses a numeric target; ordinary stratification on exact values can create small groups.
3. Compare printed mean and median baselines; median minimizes training absolute error, mean minimizes squared error.
4–5. Linear regression overfits most (train MAE .0298 vs test 2.0025). Ridge alpha=1 has test MAE .8971; larger alpha reduces the gap. Select alpha with training cross-validation, not test performance.
6. Five errors: -.34077, -.79363, 2.81904, -.35655, 2.44967; MAE=1.35193, RMSE=1.72168, matching library metrics.
7. Clipping reduces MAE to .88353 and RMSE to 1.17028; 65.11% within one point. Projection onto the valid interval cannot increase absolute error when targets lie inside it.
8. Stopword removal deletes not and may reverse the apparent opinion.
9. Coefficients show associations; inspect the printed training examples rather than assuming causation.
10. Some low ratings have long mixed text, and some high ratings contain explicit complaints; score and text do not always agree.
11. The mixed review predicts 6.87, while no hot water and terrible noise predicts 5.53, possibly too generous.

Model 3 could assist triage but MAE around .9 alone is insufficient: large overestimates can hide unhappy guests. Evaluate recall for a defined low-score threshold and use human review.

## Actual script output

```text
1 Explore
30000
Positive_Review    0
Negative_Review    0
Reviewer_Score     0
dtype: int64
7914
2262
count    30000.000000
mean         8.381693
std          1.649552
min          2.500000
25%          7.500000
50%          8.800000
75%          9.600000
max         10.000000
Name: Reviewer_Score, dtype: float64
36
2 joined 30000
nonempty 29983
unique 29379
2 split 23503 5876 8.368340211887844 8.382062627637849
3 baseline 8.368340211887844 1.3149083034951117 1.6445350572991815
3 baseline 8.8 1.256943498978897 1.69675540288192
4 model [1, 0.029766782921507213, 2.0025441100734414, 2.5999761655876723, -1.4996701323948884]
4 model [2, 0.26434003798422584, 1.0074706888723242, 1.3048357377422493, 0.37041314277643844]
4 model [3, 0.6004492150252065, 0.897065082252164, 1.1765439116401084, 0.4881293255337392]
4 model [4, 0.8901659997097959, 0.9429983927888553, 1.2319077284595707, 0.4388224002864669]
4 model [5, 0.6333889404588903, 0.9303981620543762, 1.2195017442624367, 0.45006821829748767]
5 comparison  model  train MAE  test MAE     RMSE        R2
     1   0.029767  2.002544 2.599976 -1.499670
     2   0.264340  1.007471 1.304836  0.370413
     3   0.600449  0.897065 1.176544  0.488129
     4   0.890166  0.942998 1.231908  0.438822
     5   0.633389  0.930398 1.219502  0.450068
6 manual [(8.8, np.float64(8.459228804470863), np.float64(-0.3407711955291379)), (9.6, np.float64(8.806374851871146), np.float64(-0.7936251481288537)), (2.9, np.float64(5.719037803233137), np.float64(2.819037803233137)), (9.6, np.float64(9.24345464427243), np.float64(-0.35654535572756885)), (7.1, np.float64(9.549666948567308), np.float64(2.449666948567309))] 1.351929290237201 1.7216813159871593 1.351929290237201 1.7216813159871593
7 clip 1.7472245182368509 11.599974054311732 0.8835263812029208 1.1702812454121514 0.4935641305670928 0.6511232130701157
8 negation [('The room was not clean', np.float64(4.847005536496242), np.float64(8.577184436962504)), ('The staff were not rude', np.float64(4.778450743497844), np.float64(4.104646948235162)), ('The bed was not comfortable', np.float64(6.470500919878129), np.float64(8.955340813033358))]
9 weights [('rude', np.float64(-5.9005228011940645)), ('dirty', np.float64(-5.5820804625394755)), ('not', np.float64(-5.14839853832599)), ('terrible', np.float64(-5.031937481520444)), ('worst', np.float64(-4.775315681150599)), ('poor', np.float64(-4.232298133539806)), ('bad', np.float64(-3.837528650653565)), ('nothing everything', np.float64(-3.7144455090500106)), ('broken', np.float64(-3.6009813174205707)), ('horrible', np.float64(-3.5724804824042793))] [('fault', np.float64(2.4250073577558235)), ('not far', np.float64(2.4735468072272018)), ('best', np.float64(2.5199129807690297)), ('fantastic', np.float64(2.651008651025038)), ('great', np.float64(2.6723945501065773)), ('not to', np.float64(2.677098299585368)), ('beautiful', np.float64(2.690689950302532)), ('perfect', np.float64(2.7231628504497727)), ('amazing', np.float64(3.133842428468352)), ('excellent', np.float64(3.166756904794276))]
example feature excellent                     Excellent hotel friendly staff
Excellent location and very very comfortable Ha...
Greate location Very cleen rooms Excellent brea...
10 bands true
2.0     6.532541
3.0     5.987621
4.0     6.398287
5.0     6.694086
6.0     7.059539
7.0     7.502019
8.0     8.174916
9.0     8.645123
10.0    9.091766
Name: pred, dtype: float64
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      text  true     pred    error
                                                                                                                                                                                                                                                                                                                                                                                                                                                                           Wifi very good All staff in the slow everything   3.8 9.756516 5.956516
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       Nothing Every thing   3.3 9.129915 5.829915
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        Cruel uncompromising booking staff   2.5 8.127342 5.627342
Hello 01 01 2017 we stayed in your hotel My name NYCYPORENKO OLEKSANDR for all of your services I paid cash because on this day you have not worked for the terminal and gave an error on the next day But Yesterday 03 01 2017 years I have with your card the hotel will charge my credit card the amount of 26 60 euros I demand to explain to me the reason for this transaction and get my money back immediately Otherwise I will be forced through your bank to contact your bank and collect that amount Thank you   2.5 7.990582 5.490582
                                                                                                                                                                                                                                                                       Stayed at London s Hilton four weeks ago free wifi Stayed two weeks ago at Budapest s Hilton free wifi But in Vienna s Hilton you have to pay for internet access Even Starbucks around the corner provide free wifi Unacceptable for a 5star hotel   2.5 7.914972 5.414972                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                text  true     pred     error
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    No regrigerator   9.6 4.960582 -4.639418
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         bed sheaths were not clean   9.2 4.683891 -4.516109
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        Room dising  10.0 6.112350 -3.887650
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 There were dirty food trays outside a lot of rooms   9.2 5.418408 -3.781592
Great style and service Couldn t get a table for dinner in jugged Hare until 9pm Friday which was no good as we travelled a long time and the phone wasn t answered in the chiswell rooms Not great if these are the hotel eateries Looking slightly worn room 120 carpet stains and worn desk chair fabric Finally asked for a room with a bath and didn t get a reply at all in a whole week Ended up with a nice shower as it was a disabled room so large wet room but not what we wanted Check in and out queues substantial In the end I walked out and emailed the hotel about our extras The two concierge stood waiting to help should be able to check out guests and the check in process is unduly long  10.0 6.303285 -3.696715
11 new [('Wonderful clean room and helpful staff', np.float64(10.0)), ('Excellent location and comfortable bed', np.float64(9.394042910607704)), ('Dirty bathroom and rude staff', np.float64(3.4360910284246753)), ('No hot water and terrible noise', np.float64(5.525620042016996)), ('Nice room but breakfast was poor', np.float64(6.867467080395205))]

```

## References (verification required)

Pang & Lee (2005). https://aclanthology.org/P05-1015/

Scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html
