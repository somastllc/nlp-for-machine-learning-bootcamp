# Assignment 5 – Word Embeddings

## Part A – Research
### 1. What is a word embedding?

A word embedding is a learned mapping from each word in a vocabulary to a short, dense vector of real numbers (typically 50–300 values), chosen so that words used in similar contexts end up with similar vectors (Jurafsky & Martin, 2024, ch. 6). The idea rests on the distributional hypothesis: "a word is characterized by the company it keeps" (Firth, 1957; Harris, 1954). Instead of a human deciding what the dimensions mean, a model such as Word2Vec adjusts the numbers during training so that they help predict nearby words.

#### Dense embedding vs. sparse TF-IDF vector

Dense word embedding (Word2Vec)	Sparse TF-IDF document vector
What is represented	One word	One document (here, one SMS)
Length	Small, fixed (we use 50)	One column per vocabulary term (30,789 columns in our Part B TF-IDF with bigrams)
Values	Almost all non-zero, positive or negative	Almost all zero; non-zero only for terms present in the document
How it is built	Learned by a prediction task (gradient descent)	Counted: term frequency × inverse document frequency (Manning et al., 2008, ch. 6)
Similar words	"call" and "phone" can have similar vectors (cosine 0.67 in our CBOW model)	"call" and "phone" are different columns, so their similarity is exactly 0
Interpretability	Low	High

#### What one coordinate means.

TF-IDF: each coordinate corresponds to one specific term. For example, the value in the column for "prize" in an SMS's row is "how often prize occurs in this message, scaled up because prize occurs in few messages overall". It is directly readable.
Embedding: a single coordinate (e.g. coordinate 1 of "free" in our CBOW model, 1.182) has no fixed human meaning. It is one axis of a learned space; meaning is spread across all 50 coordinates together (a distributed representation). Only directions and distances between vectors are meaningful, and training with a different seed would rotate the space and change every coordinate.

### 2. How Word2Vec learns from surrounding words

Word2Vec (Mikolov et al., 2013a) trains a very shallow neural network on a fake prediction task: predicting words from their neighbours inside a sliding context window. The network has an input embedding matrix and an output matrix; after training the output is thrown away and the input matrix rows become the word vectors. Words that appear in similar contexts must produce similar predictions, so their vectors are pushed close together. To make training fast, Word2Vec does not compute a softmax over the whole vocabulary; with negative sampling it learns to tell the true context word apart from a few randomly sampled "noise" words (Mikolov et al., 2013b).

#### There are two architectures:

CBOW (continuous bag of words): the context words are the input (their vectors are averaged) and the model predicts the centre word.
Skip-gram: the centre word is the input and the model predicts each context word separately.

Example sentence (my own): "please call me after the meeting", window = 2, centre word = me.

Architecture	Input	Prediction target
CBOW	{please, call, after, the} (averaged)	me
Skip-gram	me	please; call; after; the (four separate training pairs: (me→please), (me→call), (me→after), (me→the))

The window then slides to the next word ("after") and the process repeats over the whole corpus for several epochs. Because skip-gram produces one training pair per context word, it gives rare words more updates and is usually better for infrequent words, while CBOW is faster and smooths over the context (Mikolov et al., 2013a). We see this difference in Part B: CBOW's neighbours of "free" all have very high cosines (0.92–0.94), while skip-gram's are more spread out (0.72–0.75).

### 3. Cosine similarity

Cosine similarity measures the angle between two vectors, ignoring their length:

cos(a, b) = (a · b) / (‖a‖ × ‖b‖)

It ranges from −1 (opposite directions) through 0 (unrelated / orthogonal) to 1 (same direction) (Jurafsky & Martin, 2024, ch. 6). Length is ignored because in embeddings and TF-IDF the length mostly reflects frequency or document length rather than meaning.

Worked example. a = (1, 2, 0) and b = (2, 1, 1).

Dot product: 1×2 + 2×1 + 0×1 = 4
‖a‖ = √(1² + 2² + 0²) = √5 ≈ 2.236
‖b‖ = √(2² + 1² + 1²) = √6 ≈ 2.449
cos = 4 / (2.236 × 2.449) = 4 / 5.477 ≈ 0.730

Why words with different meanings can be nearest neighbours. Word2Vec captures distributional similarity (shared contexts), not dictionary meaning. Words that appear in the same slots get similar vectors even if they mean different or opposite things: antonyms such as "hot"/"cold" or "win"/"lose" occur in the same sentence frames ("it is very today"), so they are often close neighbours (Jurafsky & Martin, 2024, ch. 6). In a small, specialised corpus the effect is stronger. In our SMS data the CBOW neighbours of "free" are mins, tone, mobileupd8, nokia, rental: these do not mean "free", but they appear in the same spam template ("FREE mins Nokia line rental call MobileUpd8"), so the model learns that they share contexts.

### 4. Training parameters and what makes a word vector useful

Parameter (gensim)	What it controls	Effect of raising it
vector_size	Number of dimensions per word.	More capacity for fine distinctions, but needs more data; with a small corpus extra dimensions are noisy.
window	Maximum distance between the centre word and a context word.	Small windows (2–5) capture syntactic/functional similarity ("call" ~ "text"); larger windows capture broader topical similarity (Levy & Goldberg, 2014).
min_count	Words seen fewer times than this in the training text are dropped from the vocabulary.	Smaller, cleaner vocabulary, but more tokens become "unknown" at prediction time.
epochs	Number of passes over the training corpus.	Rare words get more updates; useful for small corpora (we use 20 instead of gensim's default 5), but too many can over-fit.

(Řehůřek & Sojka, 2010; gensim documentation.)

Corpus size, frequency and language.

Corpus size: embeddings need many observed contexts per word. Mikolov et al. (2013a) trained on billions of words; our SMS training set has only about 64,000 tokens. With so little text many vectors are noisy, which is why both models think "free" is close to codes like "mobileupd8".
Word frequency: frequent words get thousands of updates and stable vectors; rare words get a handful, so their vectors stay close to their random initialisation. Words below min_count get no vector at all (only 3,331 of the training words survive min_count=2). Very frequent function words ("the", "me") are down-sampled by gensim because they carry little information.
Language and register: SMS language is full of abbreviations, misspellings and slang ("u", "ur", "2nite", "lor"), so one concept is split across many rare spellings, each with a weak vector. Morphologically rich languages (e.g. Somali, Finnish, Turkish) have the same problem because one word appears in many inflected forms. Subword models such as fastText (Bojanowski et al., 2017) address this by building a word vector from character n-grams, so unseen forms still get a vector.

### 5. Averaging word vectors into a message vector

A classifier needs one fixed-length input per message, but messages have different numbers of words. The simplest solution is to take the vectors of the known words in a message and average them coordinate by coordinate. The result is a single 50-dimensional vector for every SMS, whatever its length (Shen et al., 2018 call this SWEM-aver).

Example of what averaging loses (my own). Suppose a 2-D model gives "not" = (1, 0), "good" = (0, 2), "bad" = (2, −2), "very" = (1, 1).

"not good, very bad" → mean of (1,0), (0,2), (1,1), (2,−2) = (4, 1)/4 = (1.0, 0.25)
"not bad, very good" → the same four vectors → (1.0, 0.25)

The two messages have opposite meanings but identical features. Averaging loses:

Word order and negation scope – what "not" applies to.
Emphasis – one strong spam word ("prize") in a long chatty message is diluted by all the ordinary words.
Frequency information about rare-but-important words – a word with no vector (e.g. a new phone number) simply disappears.

## Part B confirms the first point: 
"call me now not later" and "call me later not now" produce identical mean vectors (np.allclose = True).

Messages with no known words. If every token is unknown (e.g. ":)" or an unseen URL), there is nothing to average. Common choices are: (a) use an all-zero vector (what we do, and what the class script does) – simple, but the classifier then has to decide what "no information" means; (b) fall back to another representation (e.g. character n-grams or TF-IDF) for such messages; (c) assign the majority class or a "needs review" flag; or (d) use subword embeddings such as fastText so almost no message is fully unknown. In Part B the zero vector turned out to be harmful: the Random Forest gave it p(spam) = 0.711, so all five empty-vector test messages became false alarms. A safer rule for a phone would be "no known words → do not flag as spam".

### 6. Fitting on training text and designing a fair comparison

Why fit Word2Vec and TF-IDF on training text only. Both representations learn from the text even though they do not see labels: TF-IDF learns the vocabulary and the document frequencies (IDF), and Word2Vec learns the vocabulary and the vectors themselves. If test messages are included, the test vocabulary gets vectors that a real deployed system would not have, IDF weights reflect the test distribution, and test words shape the geometry of the space. The test set no longer represents unseen data and the scores become optimistic – this is data leakage (Kaufman et al., 2012; Kapoor & Narayanan, 2023). Fitting on training text also gives an honest measure of the unknown-word problem: in Part B, five test messages had no known words, which only shows up because the test text was excluded from training.

Designing a controlled comparison. To measure the effect of the representation alone, change one thing and hold everything else fixed:

Use exactly the same train/test split (same file, random_state, stratification).
Use the same classifier type with the same hyperparameters, class_weight and random_state (in Part B: Logistic Regression, max_iter=1000, balanced, random_state=7).
Fit each representation only on the training text.
Evaluate on the same test messages with the same metrics, including the confusion matrix.
Ideally, repeat over several random splits or use cross-validation and report the spread, so that a difference of one or two messages is not over-interpreted.

In Part B, models 2 and 3 form this controlled pair (mean CBOW vs TF-IDF, both with the same Logistic Regression). Comparing model 1 with model 3 is not controlled, because both the representation and the classifier change.

### 7. Case study – Shen et al. (2018), "Baseline Needs More Love"

Question. Do text classifiers really need complex compositional networks (CNNs, LSTMs), or can simple pooling of word embeddings do as well?

Datasets. 17 datasets across document classification, sentence matching and short-text tasks. The document classification benchmarks are Yahoo! Answers and AG News (topic), Yelp Polarity and Yelp Full (sentiment) and DBpedia (ontology), each with tens of thousands to hundreds of thousands of examples.

Embedding method. All models start from 300-dimensional pre-trained GloVe embeddings (Pennington et al., 2014), which are refined during training. The Simple Word-Embedding-based Models (SWEMs) then combine the word vectors with parameter-free pooling: SWEM-aver (average, the same idea as our Part B), SWEM-max (maximum of each coordinate), SWEM-concat (both) and SWEM-hier (average over local windows, then max, which keeps some word order). The pooled vector is fed to a small MLP classifier.

Baselines. CNNs and LSTMs from earlier work, a 29-layer deep CNN, fastText, and an older "bag-of-means" model that averages word2vec vectors with a linear classifier.

Results (test accuracy %, selected).

Model	Yahoo! Ans.	AG News	Yelp P.	DBpedia
Bag-of-means	60.55	83.09	87.33	90.45
LSTM	70.84	86.06	94.74	98.55
Deep CNN (29 layers)	73.43	91.27	95.72	98.71
SWEM-aver	73.14	91.71	93.59	98.42
SWEM-hier	73.48	92.48	95.81	98.54

On topic classification the simple averaged model matched or beat the deep models while using far fewer parameters (61K vs 1.8M for the LSTM on Yahoo, excluding embeddings) and training faster. On sentiment, averaging fell behind (e.g. Yelp Polarity 93.59 vs 95.72), and on short sentiment sentences (MR, SST) SWEM-aver was 2–4 points below a CNN. The authors conclude that sentiment is more sensitive to word order than topic classification – exactly the information our averaging test in Part B shows is lost. SWEM-hier, which keeps local order, closes most of that gap.

One limitation of the comparison. The baseline numbers are copied from other papers (Zhang et al., 2015; Conneau et al., 2017; Joulin et al., 2017) rather than re-run under the same conditions. The SWEMs use fine-tuned 300-d GloVe vectors pre-trained on a huge external corpus, a tuned MLP and per-dataset choices made on validation data, while the baselines had different embeddings, preprocessing and tuning budgets, and all results are single runs without variance. So differences of a few tenths of a point cannot be attributed to the pooling method alone – the very "change one thing at a time" design described in Section 6 is not fully followed.

## Part B – Practical

All results below come from output.txt, produced by word_embeddings_practice.py on dataset/clean_sms_spam.csv (created by the course script code/sms-data-processing.py). Split: test_size=0.2, random_state=7, stratified; Word2Vec: vector_size=50, window=3, min_count=2, epochs=20, workers=1, seed=7.

Reproducibility note: gensim seeds each word's starting vector with Python's hash(), which changes from run to run unless PYTHONHASHSEED is fixed. The script therefore restarts itself once with PYTHONHASHSEED=7; two runs produced byte-identical output.txt files.

#### Task 1 – Explore and split

There are 5,140 cleaned messages: 4,498 ham and 642 spam (12.49% spam). The training set has 4,112 messages (514 spam, 12.50%) and the test set 1,028 messages (128 spam, 12.45%). Stratification preserves the class proportions: it splits ham and spam separately in the same 80/20 ratio, so both sets keep almost exactly the 12.5% spam share of the full data. Without it, the small spam class could by chance be over- or under-represented in the test set, making spam precision and recall unreliable.

#### Task 2 – Tokenize

My rule is: lowercase the message, split it with NLTK's word_tokenize(), then keep only tokens that contain at least one letter or digit.

Original: Urgent! call 09061749602 from Landline. Your complimentary 4* Tenerife Holiday or å£10,000 cash await collection SAE T&Cs BOX 528 HP20 1YF 150ppm 18+
After preprocessing: ['urgent', 'call', '09061749602', 'from', 'landline', 'your', 'complimentary', '4', 'tenerife', 'holiday', 'or', 'å£10,000', 'cash', 'await', 'collection', 'sae', 't', 'cs', 'box', '528', 'hp20', '1yf', '150ppm', '18+']

Case: lowercasing makes "Urgent", "URGENT" and "urgent" one token, so each gets more training contexts – but it also throws away the ALL-CAPS signal that is typical of spam. Punctuation: word_tokenize splits punctuation into separate tokens ("Urgent", "!"), and my filter then drops tokens made only of punctuation ("!", ".", "*", "&"). Punctuation attached to letters or digits is kept ("18+", "å£10,000"), and "T&Cs" becomes "t" and "cs". Note also "å£10,000": the pound sign was stored with a broken encoding in the dataset, so it survives as an odd token.

#### Task 3 – Train CBOW and skip-gram

Both models were trained on the same 63,649 training tokens; only sg differs (0 = CBOW, 1 = skip-gram).

Model	Vocabulary size	First five coordinates of "free"
CBOW	3,331	[1.182, 0.663, −0.320, −1.536, −1.849]
Skip-gram	3,331	[1.008, 0.073, 0.113, −0.700, −0.883]

The vocabularies are the same size because min_count=2 is applied to the same tokens before training; the coordinates differ because the two architectures learn different spaces.

#### Task 4 – Inspect the embeddings

Five nearest neighbours of "free":

CBOW: mins (0.940), tone (0.927), mobileupd8 (0.927), nokia (0.923), rental (0.920)
Skip-gram: unlimited (0.752), camcorder (0.745), wap (0.735), bluetooth (0.719), 100 (0.718)

Cosine similarities:

Pair	CBOW	Skip-gram
call – phone	0.6723	0.3024
free – love	−0.0136	0.0777

Manual cosine calculation (CBOW, "call" vs "phone"):

dot product a · b = 16.4649
‖a‖ = 6.5928, ‖b‖ = 3.7145
cosine = 16.4649 / (6.5928 × 3.7145) = 16.4649 / 24.4891 = 0.6723
gensim similarity() = 0.6723 → match: True

One association. Neither model places "free" near a synonym such as "gratis"; instead its neighbours are the products and terms of phone-contract spam: mins, nokia, line rental, camcorder, bluetooth, unlimited. This shows that the vectors encode the contexts of this corpus – in SMS spam "free" almost always appears in offers like "FREE camcorder… unlimited mins… line rental" – rather than general English meaning. For spam detection that is actually useful: "free" sits in a "spam offer" region of the space, far from everyday words like "love" (cosine ≈ 0).

#### Task 5 – Build message vectors

Using CBOW and averaging the known word vectors gives a training matrix of shape (4112, 50) and a test matrix of shape (1028, 50). Five test messages need a zero vector because none of their tokens is in the vocabulary: :), hanks lotsly!, \ER, a university URL, and Beerage? – all of them ham.

#### Task 6 – Train three models

All three use the same 4,112 training and 1,028 test messages with class_weight="balanced" and random_state=7: (1) mean CBOW + Random Forest (200 trees), (2) mean CBOW + Logistic Regression, (3) TF-IDF (stop_words="english", ngram_range=(1, 2), fitted on training text, 30,789 features) + Logistic Regression.

#### Task 7 – Evaluate and compare
Model	Accuracy	Spam precision	Spam recall	Spam F1	False alarms
1. Mean CBOW + Random Forest	0.9728	0.8906	0.8906	0.8906	14
2. Mean CBOW + Logistic Regression	0.9436	0.7108	0.9219	0.8027	48
3. TF-IDF + Logistic Regression	0.9767	0.9000	0.9141	0.9070	13

Confusion matrix – model 2 (Mean CBOW + Logistic Regression)

	Pred: spam	Pred: ham
Actual: spam	118 (TP)	10 (FN)
Actual: ham	48 (FP)	852 (TN)

Confusion matrix – model 3 (TF-IDF + Logistic Regression)

	Pred: spam	Pred: ham
Actual: spam	117 (TP)	11 (FN)
Actual: ham	13 (FP)	887 (TN)

What changed when only the representation changed (models 2 → 3). The amount of spam caught stayed almost the same (118 → 117), but false alarms fell from 48 to 13, so spam precision rose from 0.71 to 0.90 and F1 from 0.80 to 0.91. With averaged 50-dimensional vectors, spam and ham messages overlap heavily, so a linear boundary that catches most spam (pushed towards ham by the balanced weights) also cuts through many ham messages. TF-IDF keeps each informative word and bigram ("claim", "txt", "150p", "call now") as a separate feature, so the same linear classifier can separate the classes much more cleanly. The Random Forest (model 1) can draw non-linear boundaries in the averaged space and so gets far fewer false alarms than model 2, but it still does not beat TF-IDF.

#### Task 8 – Analyze mistakes (model 1)

Model 1 missed 14 spam messages and raised 14 false alarms.

Missed spam – examples: "I don't know u and u don't know me. Send CHAT to 86688 now… 150p/Msg" (p = 0.000), "CLAIRE here am havin borin time… Chat now 09099725823", "You will be receiving this week's Triple Echo ringtone shortly", a "Babe: U want me…" dating message. Pattern: these spam messages are written in a personal, chatty voice ("I", "u", "me", "babe"). After averaging, the many everyday words outweigh the few spam signals (the short code, "150p", "chat"), so the mean vector sits in the ham region. Phone numbers and short codes are often unknown words and simply disappear.

False alarms – examples: a list of phone instructions "1) Go to write msg 2) Put on Dictionary mode… 4)Press <#>", a "face test ( 1 2 3 4 5 6 7 8 9 <#> )" chain message, a forwarded "cute thought for friendship", and the very short messages ":)" and "\ER". Pattern: two kinds of error. (a) Forwarded chain messages and instructions full of numbers and imperatives look like spam templates when averaged. (b) All five zero-vector messages became false alarms – the Random Forest gives the all-zero vector p(spam) = 0.711, so 5 of the 14 false alarms are caused purely by how we handle messages with no known words, not by their content.

#### Task 9 – Effect of averaging

"call me now not later" and "call me later not now" contain the same five known tokens in different orders. Their printed mean vectors are identical and np.allclose() returns True. This shows that the classifier receives no information about word order: any two messages with the same known words (and counts) look exactly the same to it, even when their meanings differ ("now, not later" vs "later, not now"). Negation, emphasis and structure are invisible to an averaged-embedding classifier.

#### Task 10 – Predict new messages (model 1)

Expected	Predicted	p(spam)	Unknown tokens	Message
spam	spam	0.990	09061234567	Congratulations! You have won a free holiday. Call 09061234567 now to claim your prize
spam	ham	0.455	suspended, verify	URGENT: your account has been suspended. Verify your details at the link to avoid charges
spam	spam	1.000	–	Txt WIN to 80082 for a chance to get 500 pounds cash this week
ham	ham	0.005	–	Hey, are we still meeting for lunch tomorrow? I'll be a bit late
ham	ham	0.010	–	Can you call me when you get home? Mum wants to talk about the weekend

The prediction that surprised me most is the account-suspension phishing message, which was classified as ham (p = 0.455). It begins with "URGENT", a strong spam word, yet the two words that make it phishing – "suspended" and "verify" – are not in the vocabulary and are silently dropped. What remains ("your account has been… your details at the link to avoid charges") is averaged into a fairly neutral vector. It shows two weaknesses at once: the model only knows the 2010-era spam vocabulary of this corpus, and averaging lets ordinary words dilute the one strong signal.

Which model for a phone's spam filter?

I would choose model 3, TF-IDF + Logistic Regression. On the same 1,028 test messages it has the best accuracy (0.977), spam precision (0.900) and spam F1 (0.907), and the fewest false alarms (13 of 900 ham messages), while still catching 117 of 128 spam (recall 0.914). For a phone filter the most costly mistake is a false alarm: a hidden real message – a verification code, a delivery notice, a family member's ":)" – may never be seen, whereas a missed spam is only an annoyance. Model 2 catches one extra spam but raises 48 false alarms, which would be unacceptable. Model 1 is close to model 3 on paper (14 false alarms, recall 0.891), but its errors are worrying: every message with no known words (short replies like ":)" or "\ER") is flagged as spam, and it missed the phishing message I wrote. TF-IDF + Logistic Regression is also cheap to run and its word weights can be inspected. Before deploying it I would choose the decision threshold on validation data to keep false alarms very low, and retrain regularly on newer messages so that modern phishing vocabulary ("verify", "suspended") is covered.

## References

Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching word vectors with subword information. Transactions of the Association for Computational Linguistics, 5, 135–146. https://doi.org/10.1162/tacl_a_00051

Conneau, A., Schwenk, H., Barrault, L., & Lecun, Y. (2017). Very deep convolutional networks for text classification. In Proceedings of EACL 2017 (pp. 1107–1116).

Firth, J. R. (1957). A synopsis of linguistic theory, 1930–1955. In Studies in Linguistic Analysis (pp. 1–32). Blackwell.

Harris, Z. S. (1954). Distributional structure. Word, 10(2–3), 146–162.

Joulin, A., Grave, E., Bojanowski, P., & Mikolov, T. (2017). Bag of tricks for efficient text classification. In Proceedings of EACL 2017 (pp. 427–431).

Jurafsky, D., & Martin, J. H. (2024). Speech and language processing (3rd ed. draft), chapter 6: Vector semantics and embeddings. https://web.stanford.edu/~jurafsky/slp3/

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4), 1–21.

Levy, O., & Goldberg, Y. (2014). Dependency-based word embeddings. In Proceedings of ACL 2014 (Volume 2: Short Papers) (pp. 302–308).

Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to information retrieval. Cambridge University Press.

Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013a). Efficient estimation of word representations in vector space. arXiv:1301.3781. https://doi.org/10.48550/arXiv.1301.3781

Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013b). Distributed representations of words and phrases and their compositionality. In Advances in Neural Information Processing Systems 26 (pp. 3111–3119).

Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. In Proceedings of EMNLP 2014 (pp. 1532–1543).

Řehůřek, R., & Sojka, P. (2010). Software framework for topic modelling with large corpora. In Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks (pp. 45–50). (gensim)

Shen, D., Wang, G., Wang, W., Min, M. R., Su, Q., Zhang, Y., Li, C., Henao, R., & Carin, L. (2018). Baseline needs more love: On simple word-embedding-based models and associated pooling mechanisms. In Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (pp. 440–450). https://doi.org/10.18653/v1/P18-1041

Zhang, X., Zhao, J., & LeCun, Y. (2015). Character-level convolutional networks for text classification. In Advances in Neural Information Processing Systems 28 (pp. 649–657).