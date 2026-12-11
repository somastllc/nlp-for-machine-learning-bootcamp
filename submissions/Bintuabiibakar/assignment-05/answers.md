# Assignment 5

## Research (draft — case study results not independently verified)

### 1.
An embedding is a learned dense numeric vector for a word; coordinates are latent dimensions rather than named words. A sparse TF-IDF coordinate instead represents the weight of a particular term in a document.

### 2.
Word2Vec learns from context prediction. In “students read books daily”, CBOW predicts books from read and daily (window 1); skip-gram predicts read and daily from books.

### 3.
Cosine = dot(a,b)/(norm(a)norm(b)). For (1,2) and (2,1), cosine=4/5=0.8. Antonyms may occur in similar contexts and therefore be neighbors.

### 4.
vector_size sets dimension, window sets context radius, min_count filters rare words, epochs controls passes through corpus. Small corpora and rare words yield less reliable estimates; morphology and language affect token frequencies.

### 5.
Average known vectors coordinate-wise: (1,2) and (3,4) yield (2,3). “dog bites man” and “man bites dog” yield the same mean. Use a zero vector for no known tokens and track these cases.

### 6.
Fit both representations on training text only. Reuse the split and identical logistic regression settings; changing representation alone isolates its effect under this setup.

### 7.
Case study to verify: Kim (2014), Convolutional Neural Networks for Sentence Classification, uses pretrained Word2Vec and random-initialized CNN variants on sentence classification benchmarks. Exact benchmark results need verification; architecture and pretraining differ from averaged SMS vectors.

## Practical

1–2. 5151 messages; lowercasing and alphanumeric filtering remove punctuation; stratification preserves spam share.
3–4. Both vocabularies have 3064 terms. CBOW free/cash cosine =29.725601/(6.435589×5.171344)=.89318; association reflects promotional contexts.
5. Matrices 4120×50 and 1031×50; seven test messages have no known words.
6–7. TF-IDF logistic regression has the same recall as CBOW logistic regression but only 10 false alarms versus 52.
8. Inspect missed and false alarm examples in output; averaged features may obscure distinctive wording.
9. Reordered known words yield identical means, losing sequence.
10. Review the printed predictions against intended labels.

TF-IDF logistic regression is a reasonable candidate because it improves F1 over both embedding models; random forest has fewer false alarms but misses more spam. Validate the operating threshold.

## Actual script output

```text
1 explore 5151 label
ham     4498
spam     653
Name: count, dtype: int64 4120 1031 0.12669902912621359 0.1270611057225994
2 tokenize I surely dont forgot to come:)i will always be in touch in with you:-) ['i', 'surely', 'dont', 'forgot', 'to', 'come', 'i', 'will', 'always', 'be', 'in', 'touch', 'in', 'with', 'you']
3 embedding 0 3064 [ 0.13372889 -2.0750694   1.4617804   0.04538617 -1.7170303 ]
4 neighbors [('nokia', 0.9377053380012512), ('mobileupd8', 0.9296626448631287), ('tone', 0.9248793125152588), ('reply', 0.9210299253463745), ('rental', 0.9179129600524902)]
[('free', 'cash', np.float32(0.89317995)), ('call', 'phone', np.float32(0.6901419))]
3 embedding 1 3064 [ 0.06354763 -1.1477606   0.5376764   0.17748123 -0.7278426 ]
4 neighbors [('bluetooth', 0.7332292795181274), ('1st', 0.7305788993835449), ('hardcore', 0.7197875380516052), ('polyphonic', 0.716898500919342), ('unlimited', 0.7164949178695679)]
[('free', 'cash', np.float32(0.37590984)), ('call', 'phone', np.float32(0.26040432))]
manual cosine 29.725601 6.435589 5.171344 0.8931799 0.89317995
5 matrices (4120, 50) (1031, 50) 7
6/7 model 1 rows actual ham/spam, columns predicted ham/spam [[894   6]
 [ 24 107]]
6/7 model 2 rows actual ham/spam, columns predicted ham/spam [[848  52]
 [ 12 119]]
6/7 model 3 rows actual ham/spam, columns predicted ham/spam [[890  10]
 [ 12 119]]
 model  accuracy  precision   recall       F1  false alarms
     1  0.970902   0.946903 0.816794 0.877049             6
     2  0.937924   0.695906 0.908397 0.788079            52
     3  0.978661   0.922481 0.908397 0.915385            10
8 missed This message is brought to you by GMW Ltd. and ...
   3. You have received your mobile content. Enjoy
How about getting in touch with folks waiting f...
Hi babe its Chloe, how r u? I was smashed on sa...
Check Out Choose Your Babe Videos @ sms.shsex.n...
false alarms      Now get step 2 outta the way. Congrats again.
Our Prasanth ettans mother passed away last nig...
  Yes:)from last week itself i'm taking live call.
                         Please attend the phone:)
Please protect yourself from e-threats. SIB nev...
9 order [ 0.37595817 -0.16840851  0.7256651  -0.19739713 -0.90398884  0.33357093
 -0.32401666  0.9600002   0.17133927 -1.0013161  -0.00356115 -0.7668473
 -0.00259055 -0.29966474  0.26704347 -0.24567832 -0.8685214   1.7464848
  0.50406694 -0.11976989  0.24793655 -0.5730638  -0.3325685  -0.02777918
  0.37660113 -0.03919725 -0.41896072 -0.1340249  -0.35456225  0.40828857
  0.46335292 -0.89182276  0.34830105  0.5828497   0.47969797  0.4098204
  0.7143862   1.2858571  -0.2051512  -0.2774382  -0.587277    0.28342447
 -0.17185743 -1.0936298   0.23809694  0.6234266  -0.61945105  0.6243997
  0.45590678  0.01602191] [ 0.37595817 -0.16840851  0.7256651  -0.19739716 -0.90398884  0.33357087
 -0.32401663  0.9600003   0.17133927 -1.0013161  -0.00356115 -0.7668473
 -0.00259055 -0.29966474  0.26704347 -0.24567832 -0.8685214   1.7464848
  0.504067   -0.11976989  0.24793655 -0.5730638  -0.3325685  -0.02777918
  0.37660113 -0.03919725 -0.41896072 -0.13402489 -0.35456225  0.40828857
  0.46335292 -0.89182276  0.34830108  0.5828497   0.47969797  0.4098204
  0.71438617  1.2858571  -0.2051512  -0.2774382  -0.587277    0.28342447
 -0.17185743 -1.0936298   0.23809694  0.6234266  -0.619451    0.6243997
  0.45590675  0.01602191] True
10 new [('Claim your cash prize now', 'spam'), ('Win a free voucher today', 'ham'), ('Meet me after class', 'ham'), ('Please call your sister', 'ham'), ('Free lunch at work', 'ham')]

```

## References (verification required)

Mikolov et al. (2013). https://arxiv.org/abs/1301.3781

Kim (2014). https://aclanthology.org/D14-1181/

Scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html
