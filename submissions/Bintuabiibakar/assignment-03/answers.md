# Assignment 3

## Research (draft — case study results not independently verified)

### 1.
Vectorization maps documents to numeric features of consistent dimensionality for matrix-based estimators. One-hot represents each word by a single active coordinate; a sentence such as “pay rent today” produces three vectors, not one fixed document vector.

### 2.
Bag of words counts tokens without ordering. Rows are documents, columns are terms, cells are counts. Topic detection can tolerate order loss; distinguishing “dog bites man” from “man bites dog” cannot.

### 3.
Vocabulary size is the number of distinct features. Most documents use only a small fraction, so CSR stores nonzero values, column indices and row pointers. min_df removes rare terms, max_df removes ubiquitous terms, max_features caps vocabulary by frequency; lowercase, stopword removal and stemming can merge or remove features.

### 4.
N-grams are consecutive sequences of n tokens. Unigrams are single words, bigrams pairs and trigrams triples. “not safe” retains negation as a bigram. Larger n increases sparsity and computational cost.

### 5.
Spärck Jones (1972) introduced statistical term specificity based on document frequency. TF-IDF = (count/total tokens) × ln(N/df). Scikit-learn defaults to raw counts × [ln((1+N)/(1+df))+1], then L2 normalization. Weights are not probabilities because they need not sum to one.

### 6.
Fit learns vocabulary and IDF; transform applies them; fit_transform combines both. Unknown words are ignored. Split first, fit only training data and transform test data; fitting on test text leaks information and may bias evaluation.

### 7.
Case study to verify: Wang and Manning (2012), Baselines and Bigrams, compares unigram and bigram features on sentiment and topic classification. Bigrams help capture local phrases but cannot establish general semantic equivalence. Exact dataset-specific results require checking the paper.

## Practical

1. Each word has six coordinates; sentence length changes the number of vectors.
2. D1 has win=2; reversed word order gives identical counts.
3. 41 tokens, 32 features.
4. Default tokenization excludes a and punctuation; lowercasing merges Win/WIN. English stopwords remove now, to and not, damaging negation.
5. min_df retains seven recurring terms; max_features retains five frequent terms.
6. not good preserves polarity; sizes 32, 67, 98.
7. Rare D2 terms weigh .38914 versus .31396 for shared terms; repeated win weighs .57389 in D1.
8. cash: .125 × ln(5)=.20118; today: .125 × ln(5/2)=.11454. Same ranking.
9. 121/160 zeros =75.625%.
10. Unknown prize, your, is, moved, tomorrow; lemmatization can merge prize/prizes.
11. Those five words leak when test text is fitted.
12. Both similarities are .75; lexical overlap cannot distinguish synonyms from antonyms.

I would test TF-IDF and counts with bigrams, preserve negation, and tune vocabulary limits on validation data.

## Actual script output

```text

TASK 1
free [0, 0, 1, 0, 0, 0]
cash [1, 0, 0, 0, 0, 0]
win [0, 0, 0, 0, 0, 1]
free [0, 0, 1, 0, 0, 0]
cash [1, 0, 0, 0, 0, 0]

TASK 2
['are' 'before' 'but' 'call' 'cash' 'claim' 'class' 'entry' 'for' 'free'
 'good' 'great' 'lecture' 'lunch' 'me' 'meeting' 'not' 'notes' 'now'
 'phone' 'please' 'prizes' 'reply' 'send' 'still' 'the' 'to' 'today' 'was'
 'we' 'were' 'win']
(5, 32)
[[0 0 0 0 0 1 0 0 0 1 0 0 0 0 0 0 0 0 1 1 0 0 1 0 0 0 1 0 0 0 0 2]
 [0 0 0 1 1 0 0 1 0 1 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 1 0 0 0 1]
 [1 0 0 0 0 0 0 0 1 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 1 0 0 1 0 1 0 0]
 [0 1 0 0 0 0 1 0 0 0 0 0 1 0 1 0 0 1 0 0 1 0 0 1 0 1 0 0 0 0 0 0]
 [0 0 1 0 0 0 0 0 0 0 1 1 1 0 0 0 1 1 0 0 0 0 0 0 0 2 0 0 1 0 1 0]]
[[0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 1]
 [0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 1]]

TASK 3
41 32 ['free' 'lecture' 'notes' 'now' 'the' 'today' 'win']

TASK 4
{} ['claim' 'free' 'now' 'phone' 'reply' 'to' 'win']
{'lowercase': False} ['FREE' 'Reply' 'WIN' 'Win' 'claim' 'now' 'phone' 'to']
{'stop_words': 'english'} ['claim' 'free' 'phone' 'reply' 'win']
not retained: False

TASK 5
{'min_df': 2} 7 ['free' 'lecture' 'notes' 'now' 'the' 'today' 'win']
{'max_features': 5} 5 ['free' 'lecture' 'now' 'the' 'win']

TASK 6
['but' 'good' 'great' 'lecture' 'not' 'notes' 'the' 'was' 'were']
['but' 'but the' 'good' 'good but' 'great' 'lecture' 'lecture was' 'not'
 'not good' 'notes' 'notes were' 'the' 'the lecture' 'the notes' 'was'
 'was not' 'were' 'were great']
1 32
2 67
3 98

TASK 7
[[0.   0.   0.   0.   0.   0.36 0.   0.   0.   0.29 0.   0.   0.   0.
  0.   0.   0.   0.   0.29 0.36 0.   0.   0.36 0.   0.   0.   0.36 0.
  0.   0.   0.   0.57]
 [0.   0.   0.   0.39 0.39 0.   0.   0.39 0.   0.31 0.   0.   0.   0.
  0.   0.   0.   0.   0.31 0.   0.   0.39 0.   0.   0.   0.   0.   0.31
  0.   0.   0.   0.31]
 [0.39 0.   0.   0.   0.   0.   0.   0.   0.39 0.   0.   0.   0.   0.39
  0.   0.39 0.   0.   0.   0.   0.   0.   0.   0.   0.39 0.   0.   0.31
  0.   0.39 0.   0.  ]
 [0.   0.38 0.   0.   0.   0.   0.38 0.   0.   0.   0.   0.   0.31 0.
  0.38 0.   0.   0.31 0.   0.   0.38 0.   0.   0.38 0.   0.31 0.   0.
  0.   0.   0.   0.  ]
 [0.   0.   0.32 0.   0.   0.   0.   0.   0.   0.   0.32 0.32 0.26 0.
  0.   0.   0.32 0.26 0.   0.   0.   0.   0.   0.   0.   0.51 0.   0.
  0.32 0.   0.32 0.  ]]
1 claim 1 0.3556603284226637
1 free 1 0.28694451355187467
1 now 1 0.28694451355187467
1 phone 1 0.3556603284226637
1 reply 1 0.3556603284226637
1 to 1 0.3556603284226637
1 win 2 0.5738890271037493
2 call 1 0.38914146140230915
2 cash 1 0.38914146140230915
2 entry 1 0.38914146140230915
2 free 1 0.31395688082549666
2 now 1 0.31395688082549666
2 prizes 1 0.38914146140230915
2 today 1 0.31395688082549666
2 win 1 0.31395688082549666

TASK 8
cash count 1 tokens 8 df 1 TF 0.125 IDF 1.6094379124341003 TFIDF 0.20117973905426254
today count 1 tokens 8 df 2 TF 0.125 IDF 0.9162907318741551 TFIDF 0.11453634148426939

TASK 9
160 39 121 75.625

TASK 10
['are' 'before' 'call' 'cash' 'claim' 'class' 'entry' 'for' 'free'
 'lecture' 'lunch' 'me' 'meeting' 'notes' 'now' 'phone' 'please' 'prizes'
 'reply' 'send' 'still' 'the' 'to' 'today' 'we' 'win'] [[0 0 0 0 1 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 1 1 0 0 0]]
[['prize', 'your'], ['is', 'moved', 'tomorrow']]

TASK 11
['are' 'before' 'call' 'cash' 'claim' 'class' 'entry' 'for' 'free'
 'lecture' 'lunch' 'me' 'meeting' 'notes' 'now' 'phone' 'please' 'prizes'
 'reply' 'send' 'still' 'the' 'to' 'today' 'we' 'win'] ['are' 'before' 'call' 'cash' 'claim' 'class' 'entry' 'for' 'free' 'is'
 'lecture' 'lunch' 'me' 'meeting' 'moved' 'notes' 'now' 'phone' 'please'
 'prize' 'prizes' 'reply' 'send' 'still' 'the' 'to' 'today' 'tomorrow'
 'we' 'win' 'your'] ['is', 'moved', 'prize', 'tomorrow', 'your']

TASK 12
['delicious' 'food' 'tasty' 'terrible' 'the' 'was']
[[0 1 1 0 1 1]
 [1 1 0 0 1 1]
 [0 1 0 1 1 1]]
[[1.   0.75 0.75]
 [0.75 1.   0.75]
 [0.75 0.75 1.  ]]

```

## References (verification required)

Spärck Jones (1972). A statistical interpretation of term specificity and its application in retrieval. https://doi.org/10.1108/eb026526

Wang & Manning (2012). https://aclanthology.org/P12-2018/

Scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html
