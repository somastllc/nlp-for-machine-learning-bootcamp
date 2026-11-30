# **Part A – Research: Supervised Text Classification**

## **Introduction**

Supervised text classification is an important Natural Language Processing (NLP) task used to automatically organize and interpret textual information. It is applied in email filtering, SMS spam detection, sentiment analysis, news categorization, customer support, and document management.

The central idea is to train a machine-learning model using text that has already been assigned correct labels. The model learns patterns from these examples and uses the learned patterns to classify new, previously unseen text.

This research examines the main types of text classification, proper dataset preparation, two widely used classification algorithms, evaluation metrics, methods for handling imbalanced data, and a published SMS spam-detection case study.

## **1. Definition of Supervised Text Classification**

Supervised text classification is a machine-learning process in which a model learns to assign predefined categories or labels to text using examples that have already been labeled by humans or another reliable process.

The training dataset contains two important components:

- **Input (X):** The text documents, sentences, emails, or messages.
- **Target (y):** The correct category or label associated with each text.

The model learns the relationship between the input text and its corresponding label. After training, it can predict labels for new text.

For example, an SMS spam classifier can learn from messages labeled `spam` and `ham` (legitimate messages). When it receives a new message, it predicts which category is most appropriate.

A general mathematical representation is:

\\[ f(X;\theta)\rightarrow y \\]

Where:

- \\(X\\) represents the input text or its numerical representation.
- \\(\theta\\) represents the learned model parameters.
- \\(f\\) represents the classification model.
- \\(y\\) represents the predicted class.

Kadhim (2019) describes text classification as the automatic categorization of documents into predefined classes. The classification task can be organized into binary, multiclass, and multilabel settings.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

DOI+1



### **1.1 Binary Classification**

Binary classification assigns each text document to exactly one of two possible categories.

**Real-life example: SMS spam detection**

A mobile messaging application can classify incoming messages into:

- Spam: unwanted advertisements, fraudulent offers, or suspicious messages.
- Ham: legitimate personal or business messages.

| SMS message                                         | Actual category |
| --------------------------------------------------- | --------------- |
| "Congratulations! You won a free prize. Claim now!" | Spam            |
| "Are you coming to class tomorrow?"                 | Ham             |
| "Your bank appointment is confirmed."               | Ham             |
| "Claim your cash reward by clicking this link."     | Spam            |

The model learns the differences between spam and legitimate messages using labeled training examples.

Binary classification is particularly useful when the decision involves two mutually exclusive outcomes, such as fraud/not fraud, positive/negative, or spam/ham.

### **1.2 Multiclass Classification**

Multiclass classification assigns each document to exactly one category from three or more possible categories.

**Real-life example: News article categorization**

A news website may automatically classify articles into:

- Politics
- Sports
- Business
- Technology
- Health

For example:

| News headline                                | Predicted category |
| -------------------------------------------- | ------------------ |
| Government announces new education policy    | Politics           |
| National team wins the football championship | Sports             |
| Stock market records significant growth      | Business           |
| New artificial intelligence system released  | Technology         |

Unlike binary classification, the model must distinguish between more than two possible classes. However, each article receives only one category in this example.

### **1.3 Multilabel Classification**

Multilabel classification allows one document to receive several labels simultaneously. This is useful when a single text document discusses multiple subjects.

**Real-life example: News article tagging**

Consider an article discussing how artificial intelligence is changing healthcare investment.

It could receive three labels:

- Technology
- Health
- Business

| Article                                    | Assigned labels                 |
| ------------------------------------------ | ------------------------------- |
| Artificial intelligence in hospitals       | Technology, Health              |
| Football tournament financial analysis     | Sports, Business                |
| Government investment in digital education | Politics, Technology, Education |

The categories are not mutually exclusive. A document can belong to one, several, or potentially none of the available categories.

### **Comparison of the three classification types**

| Classification type | Number of possible labels | Labels assigned to one document | Example                       |
| ------------------- | ------------------------- | ------------------------------- | ----------------------------- |
| Binary              | Two                       | Exactly one                     | Spam or ham                   |
| Multiclass          | Three or more             | Exactly one                     | Sports, politics, or business |
| Multilabel          | Two or more               | One or multiple                 | Technology and health         |

**Key distinction:** Multiclass classification chooses one category from several alternatives, whereas multilabel classification can assign several independent categories to the same document.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



## **2. Train/Test Split and Stratification**

### **2.1 What is a Train/Test Split?**

A train/test split is a dataset preparation technique that separates available labeled data into two independent subsets.

The purpose is to train a model on one portion of the data and evaluate its ability to classify examples it has not previously encountered.

**Training set:** Used to teach the model patterns and relationships between text features and labels.

**Testing set:** Used to measure how accurately the trained model classifies previously unseen examples.

For example, suppose a dataset contains 5,000 labeled SMS messages. An 80/20 split produces:

| Dataset portion | Percentage | Number of messages | Purpose          |
| --------------- | ---------- | ------------------ | ---------------- |
| Training set    | 80%        | 4,000              | Model training   |
| Testing set     | 20%        | 1,000              | Final evaluation |
| Total           | 100%       | 5,000              | Complete dataset |

The model learns from the 4,000 training messages. After training, its predictions are compared with the actual labels of the 1,000 testing messages.

**Illustration: 80/20 dataset division**

80%

**Training data**

Learn patterns and model parameters

20%

**Testing data**

Evaluate final performance

The separation is important because evaluating a model using the same examples it learned from does not provide a reliable indication of its performance on new messages.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://scikit-learn.org\&sz=32)

scikit-learn 1.9.1 documentation+1



### **2.2 What is Stratification?**

Stratification is a sampling technique that preserves approximately the same class proportions in the training and testing sets as those in the original dataset.

It is especially important when a dataset contains an unequal number of examples from different classes.

**Example:**

Suppose an SMS dataset contains 1,000 messages:

- 900 ham messages (90%).
- 100 spam messages (10%).

If the dataset is divided randomly without stratification, the training and testing sets might contain noticeably different spam proportions.

Stratification attempts to maintain the original distribution:

| Class | Original dataset | Training set (80%) | Testing set (20%) |
| ----- | ---------------- | ------------------ | ----------------- |
| Ham   | 900              | 720                | 180               |
| Spam  | 100              | 80                 | 20                |
| Total | 1,000            | 800                | 200               |

The model therefore receives a representative proportion of both categories during training and evaluation.

Stratification does not guarantee identical proportions in every possible split, but it helps preserve class representation. Scikit-learn provides stratified splitting methods for this purpose.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://scikit-learn.org\&sz=32)

scikit-learn 1.9.1 documentation



### **2.3 Why Should Duplicates Be Removed Before Splitting?**

Duplicate removal is important because identical or nearly identical messages appearing in both training and testing sets can produce misleading evaluation results.

Consider these two records:

| Dataset  | Message                                             | Label |
| -------- | --------------------------------------------------- | ----- |
| Training | "Congratulations! You won a free prize. Claim now!" | Spam  |
| Testing  | "Congratulations! You won a free prize. Claim now!" | Spam  |

If the same message appears in both subsets, the model may recognize a pattern it has already encountered during training.

This can make the test results appear better than the model's ability to recognize genuinely new messages.

This problem is related to **data leakage**, which occurs when information from the evaluation data improperly influences the model-building process.

Almeida, Hidalgo, and Silva (2013) specifically examined duplication and near-duplication in SMS spam datasets, explaining that repeated messages can make classification easier and compromise the evaluation of classification methods.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://dergipark.org.tr\&sz=32)

DergiPark+1



Therefore, duplicate removal should be performed before splitting, with additional checks for near-duplicates where appropriate.

If two identical messages have conflicting labels, they should be investigated rather than automatically assigning one label.

### **2.4 Why Must the Test Set Never Influence Model Choices?**

The test set must remain independent because its purpose is to provide an unbiased final evaluation.

If a developer repeatedly examines test results and changes the algorithm, features, parameters, or preprocessing methods to improve those results, the model gradually becomes adapted to the test set.

Consequently, the test set is no longer a truly independent measure of performance.

A more reliable approach uses three stages:

1. **Training set:** Learn the model parameters.
2. **Validation set or cross-validation:** Select algorithms, features, and hyperparameters.
3. **Test set:** Evaluate the final selected model once, or as part of a carefully controlled final evaluation.

For example, if a developer compares Multinomial Naive Bayes and Logistic Regression, the validation data should guide the selection. The final test data should not be used to decide which model wins.

The scikit-learn documentation identifies using held-out test information during model selection or preprocessing as a common cause of data leakage and overly optimistic evaluation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://scikit-learn.org\&sz=32)

scikit-learn 1.9.1 documentation+1



**Conclusion:** Proper splitting, stratification, duplicate removal, and separation of model selection from final testing help produce more trustworthy classification results.

## **3. Multinomial Naive Bayes**

### **3.1 Definition**

Multinomial Naive Bayes (MNB) is a probabilistic machine-learning algorithm commonly used for text classification. It predicts the category of a document by calculating the probability that the document belongs to each possible class.

It is particularly suitable for text represented through word counts or term-frequency features.

For example, in SMS spam detection, MNB learns how frequently words such as "free", "win", "claim", and "prize" occur in spam and legitimate messages.

The model uses Bayes' theorem:

\\[ P(C\mid D)=\frac{P(D\mid C)P(C)}{P(D)} \\]

Where:

- \\(P(C\mid D)\\): Probability that document \\(D\\) belongs to class \\(C\\).
- \\(P(D\mid C)\\): Probability of observing the document given that class.
- \\(P(C)\\): Prior probability of the class.
- \\(P(D)\\): Overall probability of observing the document.

\\(P(A|B) = \frac{P(B|A)P(A)}{P(B)}\\)

\\(P(A\mid B)=\frac{0.53(0.46)}{0.30}=0.82\\)

\\(P(A)\\)

\\(P(B\mid A)\\)

\\(P(B\mid \neg A)\\)

\\(P(B)\\)= 0.30

\\(P(B\cap A)\\)= 0.24

\\(P(B\cap \neg A)\\)= 0.05

Give feedback

### **3.2 How Does Multinomial Naive Bayes Classify Text?**

The classification process can be understood through five main steps.

**Step 1: Prepare labeled text**

The model receives a training dataset containing text and its correct class labels.

Example:

| Message                 | Label |
| ----------------------- | ----- |
| Win a free prize now    | Spam  |
| Claim your cash reward  | Spam  |
| Are you coming home?    | Ham   |
| Meeting starts tomorrow | Ham   |

**Step 2: Convert text into numerical features**

The messages are transformed into numerical word-count vectors.

For example, consider the vocabulary:

`free, win, claim, meeting`

The sentence "Win a free prize" could be represented as:

\\[ [1,1,0,0] \\]

The numbers indicate how many times each vocabulary word appears in the message.

**Step 3: Calculate class probabilities**

The algorithm calculates the probability of each word appearing in each class.

For example:

- "Free" may have a higher probability in spam messages.
- "Meeting" may have a higher probability in legitimate messages.

**Step 4: Calculate the class probability**

For each possible class, the algorithm combines the class prior probability with the probabilities of the observed words.

For a multinomial text model:

\\[ P(C\mid D)\propto P(C)\prod\_{i=1}^{n}P(w_i\mid C)^{x_i} \\]

Where:

- \\(C\\) is the candidate class.
- \\(w_i\\) is a vocabulary term.
- \\(x_i\\) is the number of times that term appears.
- \\(n\\) is the vocabulary size.

In practice, the model commonly uses logarithms to avoid numerical underflow when multiplying many small probabilities.

**Step 5: Select the most probable class**

The model compares the calculated class scores and predicts the class with the highest probability.

For example, if a new message contains several words strongly associated with spam, the spam class may receive the higher score.

### **3.3 What Is the Naive Assumption?**

The term *naive* refers to the assumption that words are conditionally independent of one another when the class is known.

In simple terms, the model treats the contribution of each word as independent evidence after the category has been specified.

For example, when classifying:

"Win a free prize"

the model estimates the contribution of "win", "free", and "prize" separately, rather than modeling all relationships between these words.

This assumption is not fully realistic because words naturally depend on their surrounding context.

For example:

- "Not interested in winning a prize."
- "You have won a prize."

Both contain similar vocabulary, but their meanings are different.

Naive Bayes does not fully understand this contextual difference.

### **3.4 Why Does It Still Work Well for Text Classification?**

Despite its simplifying assumption, Multinomial Naive Bayes can perform effectively in text classification for several reasons.

1. **High-dimensional text data:** Text datasets can contain thousands of different words. Naive Bayes handles these features efficiently.
2. **Sparse representation:** Most documents contain only a small proportion of the complete vocabulary. The algorithm works well with this type of data.
3. **Simple probability estimation:** It learns word frequencies from labeled training examples.
4. **Computational efficiency:** Training and prediction are relatively fast.
5. **Useful word associations:** Even though words are not truly independent, individual word frequencies can provide strong evidence about a document's category.

Another important technique is **Laplace smoothing**. It prevents a word that was never observed in a particular class during training from receiving a zero probability.

The smoothed probability is:

\\[ P(w_i\mid C)= \frac{N\_{i,C}+\alpha}{N_C+\alpha V} \\]

Where:

- \\(N\_{i,C}\\) is the count of word \\(i\\) in class \\(C\\).
- \\(N_C\\) is the total word count in class \\(C\\).
- \\(V\\) is the vocabulary size.
- \\(\alpha\\) is the smoothing parameter.

When \\(\alpha=1\\), the method is called Laplace smoothing.

Manning, Raghavan, and Schütze (2008) describe Multinomial Naive Bayes as a classic probabilistic method for text classification. Scikit-learn also identifies word-count and TF-IDF representations as common applications of this classifier.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://nlp.stanford.edu\&sz=32)

nlp.stanford.edu+2



## **4. Logistic Regression for Text Classification**

### **4.1 Definition**

Logistic Regression is a supervised machine-learning algorithm used to predict the probability that an observation belongs to a particular category.

Although its name contains the word *regression*, it is commonly used for classification tasks.

In text classification, the algorithm first converts messages into numerical features using techniques such as:

- Bag of Words (BoW)
- Term Frequency–Inverse Document Frequency (TF-IDF)
- Word or character n-grams

It then learns a weight for each feature and uses these weights to calculate a classification score.

For binary classification, the probability is calculated using the sigmoid function:

\\[ P(y=1\mid X)=\frac{1}{1+e^{-z}} \\]

Where:

\\[ z=b+w_1x_1+w_2x_2+\cdots+w_nx_n \\]

Here:

- \\(b\\) is the intercept.
- \\(w_i\\) is the learned weight of feature \\(i\\).
- \\(x_i\\) is the numerical value of feature \\(i\\).
- \\(z\\) is the linear classification score.

The sigmoid function converts the score into a value between 0 and 1, which can be interpreted as the estimated probability of the positive class.

### **4.2 How Does Logistic Regression Classify Text?**

Consider an SMS spam-detection system.

**Step 1: Prepare the training messages**

The model receives examples labeled as spam or ham.

**Step 2: Convert messages into numerical features**

A vectorizer transforms the messages into numerical representations.

For example:

| Word     | Message feature |
| -------- | --------------- |
| free     | 1               |
| win      | 1               |
| meeting  | 0               |
| tomorrow | 0               |

**Step 3: Learn feature weights**

During training, Logistic Regression learns the weights associated with each feature.

For an illustrative model:

| Feature  | Example weight | Interpretation                    |
| -------- | -------------- | --------------------------------- |
| free     | +1.8           | Pushes the prediction toward spam |
| win      | +1.4           | Pushes the prediction toward spam |
| meeting  | -1.5           | Pushes the prediction toward ham  |
| tomorrow | -0.8           | Pushes the prediction toward ham  |

These are illustrative values, not measured experimental results.

**Step 4: Calculate the probability**

The model combines the feature values with their learned weights and applies the sigmoid function.

**Step 5: Assign the category**

If the probability exceeds the chosen decision threshold, the message is classified as spam. Otherwise, it is classified as ham.

The default binary probability threshold in scikit-learn is generally 0.5, although it can be adjusted for a particular application.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://scikit-learn.org\&sz=32)

scikit-learn 1.9.1 documentation+1



### **4.3 What Do Feature Weights Mean?**

Feature weights describe how individual features influence the model's prediction.

In a binary Logistic Regression model where spam is the positive class:

- **Positive weight:** The feature increases the spam score.
- **Negative weight:** The feature decreases the spam score and pushes the prediction toward ham.
- **Weight near zero:** The feature has relatively little direct influence on the classification score.

The magnitude indicates the strength of the feature's contribution, given the feature representation and the other learned coefficients.

However, a large weight does not prove that a word causes a message to be spam. It indicates an association learned from the training data.

### **4.4 How Can Feature Weights Be Used to Inspect What the Model Learned?**

Feature weights provide a useful way to interpret the learned behavior of Logistic Regression.

A developer can inspect the largest positive and negative coefficients.

For example:

| Features associated with spam | Features associated with ham |
| ----------------------------- | ---------------------------- |
| free                          | meeting                      |
| claim                         | tomorrow                     |
| winner                        | thanks                       |
| cash                          | see                          |
| prize                         | home                         |

These examples are illustrative. Actual learned features depend on the training dataset.

For a scikit-learn model using TF-IDF:

```
# Get feature names from the TF-IDF vectorizerfeature_names = tfidf_vectorizer.get_feature_names_out()# Get learned Logistic Regression coefficientsweights = logistic_model.coef_[0]# Find the strongest featurestop_spam = weights.argsort()[-10:][::-1]top_ham = weights.argsort()[:10]print("Features associated with spam:")for index in top_spam:    print(feature_names[index], weights[index])print("\nFeatures associated with ham:")for index in top_ham:    print(feature_names[index], weights[index])
```

This allows researchers to investigate whether the classifier learned meaningful language patterns or relied on unexpected features.

For instance, if words such as "free", "cash", and "claim" have large positive weights, this may indicate that they are strongly associated with spam in the training dataset.

Scikit-learn stores the learned coefficients in the `coef_` attribute and the intercept in `intercept_`.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://scikit-learn.org\&sz=32)

scikit-learn 1.9.1 documentation+1



**Important limitation:** Coefficients should be interpreted in relation to the feature representation, feature scaling, regularization, and correlations between words. They do not establish causation.

## **5. Accuracy, Precision, Recall, and F1-Score**

Classification models must be evaluated to determine how reliably they predict the correct categories.

The confusion matrix is a fundamental evaluation tool because it summarizes correct and incorrect predictions.

### **5.1 Understanding the Confusion Matrix**

For binary classification, consider spam as the positive class and ham as the negative class.

| Actual / Predicted | Predicted spam      | Predicted ham       |
| ------------------ | ------------------- | ------------------- |
| Actual spam        | True Positive (TP)  | False Negative (FN) |
| Actual ham         | False Positive (FP) | True Negative (TN)  |

The four outcomes have different meanings:

- **True Positive (TP):** A spam message correctly identified as spam.
- **True Negative (TN):** A legitimate message correctly identified as ham.
- **False Positive (FP):** A legitimate message incorrectly classified as spam.
- **False Negative (FN):** A spam message incorrectly classified as ham.

### **5.2 Accuracy**

Accuracy measures the proportion of all predictions that are correct.

\\[ Accuracy=\frac{TP+TN}{TP+TN+FP+FN} \\]

For example, if a classifier correctly predicts 950 messages out of 1,000:

\\[ Accuracy=\frac{950}{1000}=0.95=95\\% \\]

Accuracy is useful for understanding overall correctness, but it does not explain which class the model predicts incorrectly.

### **5.3 Precision**

Precision measures how many messages predicted as spam are actually spam.

\\[ Precision=\frac{TP}{TP+FP} \\]

For example, if the model predicts 100 messages as spam and 90 are genuinely spam:

\\[ Precision=\frac{90}{100}=90\\% \\]

High precision means the model makes relatively few false spam predictions.

In a real SMS filtering application, this is important because legitimate messages should not be unnecessarily blocked.

### **5.4 Recall**

Recall measures how many actual spam messages the model successfully identifies.

\\[ Recall=\frac{TP}{TP+FN} \\]

For example, if the dataset contains 100 spam messages and the model detects 80:

\\[ Recall=\frac{80}{100}=80\\% \\]

High recall means the model detects a large proportion of the actual spam messages.

### **5.5 F1-Score**

The F1-score is the harmonic mean of precision and recall.

\\[ F1=2\times\frac{Precision\times Recall} {Precision+Recall} \\]

For example, if precision is 90% and recall is 80%:

\\[ F1=2\times\frac{0.90\times0.80}{0.90+0.80} \\]

\\[ F1\approx0.8471=84.71\\% \\]

The F1-score is useful when both false positives and false negatives matter.

### **5.6 Why Can Accuracy Be Misleading on an Imbalanced Dataset?**

An imbalanced dataset contains significantly more examples of one class than another.

Consider a dataset of 1,000 SMS messages:

- 950 ham messages.
- 50 spam messages.

Suppose a model predicts every message as ham.

Its results would be:

| Evaluation result | Number |
| ----------------- | ------ |
| True Positive     | 0      |
| True Negative     | 950    |
| False Positive    | 0      |
| False Negative    | 50     |

The accuracy would be:

\\[ Accuracy=\frac{0+950}{1000}=95\\% \\]

Although the model achieves 95% accuracy, it detects none of the spam messages.

Its spam recall is:

\\[ Recall=\frac{0}{0+50}=0\\% \\]

This demonstrates why accuracy alone is not sufficient for evaluating imbalanced classification problems.

A reliable evaluation should also examine precision, recall, F1-score, and the confusion matrix. Depending on the application, balanced accuracy and the precision-recall curve can provide additional information.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://scikit-learn.org\&sz=32)

scikit-learn 1.9.1 documentation+2



## **6. Methods for Handling Class Imbalance**

Class imbalance occurs when one category has significantly more examples than another.

In SMS spam detection, legitimate messages are commonly the majority class, while spam messages represent a smaller proportion.

If a model learns mainly from the majority class, it may become less effective at identifying minority-class examples.

Several techniques can address this problem.

### **6.1 Class Weighting**

Class weighting changes the importance assigned to each class during model training.

Instead of treating all examples equally, the algorithm gives greater importance to examples belonging to the minority class.

For example, if a dataset contains:

- 900 ham messages.
- 100 spam messages.

The model can assign a greater penalty to incorrectly classifying spam messages.

In scikit-learn, this can be implemented using:

```
from sklearn.linear_model import LogisticRegressionmodel = LogisticRegression(    class_weight="balanced",    max_iter=1000)
```

The balanced weighting strategy calculates weights inversely proportional to class frequencies:

\\[ w_c=\frac{N}{K\times N_c} \\]

Where:

- \\(N\\) is the total number of training examples.
- \\(K\\) is the number of classes.
- \\(N_c\\) is the number of training examples in class \\(c\\).

**Advantages:**

- Does not require creating or deleting training examples.
- Gives greater importance to minority-class errors.
- Relatively simple to implement.

**Trade-off:**

Giving more importance to spam detection may increase recall, but it can also increase false positives and reduce precision. The weights should be selected based on the application's requirements.

Scikit-learn supports automatic class weighting through the `balanced` option.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://scikit-learn.org\&sz=32)

scikit-learn 1.9.1 documentation+1



### **6.2 Random Oversampling**

Random oversampling increases the number of minority-class examples by selecting existing examples repeatedly.

For example:

Original dataset:

| Class | Messages |
| ----- | -------- |
| Ham   | 900      |
| Spam  | 100      |

After oversampling:

| Class | Messages |
| ----- | -------- |
| Ham   | 900      |
| Spam  | 900      |

The spam examples are duplicated until the classes reach the desired distribution.

**Advantages:**

- Simple to implement.
- Preserves the original minority-class examples.
- Does not discard majority-class information.

**Trade-off:**

Because the same minority examples are repeated, the model may memorize particular spam messages instead of learning general patterns. This can increase overfitting and training time.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



### **6.3 Random Undersampling**

Random undersampling reduces the number of majority-class examples.

For example:

Original dataset:

| Class | Messages |
| ----- | -------- |
| Ham   | 900      |
| Spam  | 100      |

After undersampling:

| Class | Messages |
| ----- | -------- |
| Ham   | 100      |
| Spam  | 100      |

Some ham examples are removed to produce a balanced training dataset.

**Advantages:**

- Reduces the size of the training dataset.
- Can reduce computational cost.
- Gives minority examples a more balanced representation.

**Trade-off:**

Removing majority-class examples can result in losing useful information about legitimate messages. The model may consequently perform less effectively on different types of ham messages.

### **6.4 Synthetic Minority Oversampling Technique (SMOTE)**

SMOTE is an oversampling technique that generates synthetic minority-class examples rather than simply duplicating existing observations.

It uses nearby minority-class examples and interpolates between their numerical feature representations to generate additional samples.

A simplified representation is:

\\[ X\_{new}=X_i+\lambda(X\_{neighbor}-X_i) \\]

Where:

- \\(X_i\\) is an existing minority-class example.
- \\(X\_{neighbor}\\) is one of its minority-class neighbors.
- \\(\lambda\\) is a random value between 0 and 1.

**Advantages:**

- Generates new numerical examples.
- Reduces dependence on exact duplication.
- Can improve minority-class representation.

**Trade-off:**

Synthetic examples may not represent realistic observations, particularly when classes overlap. Applying SMOTE to sparse text vectors also requires care because interpolated numerical features may not correspond to natural language messages.

SMOTE is most suitable when the numerical feature representation supports meaningful interpolation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://imbalanced-learn.org\&sz=32)

Version 0.14.2+2



### **6.5 Changing the Decision Threshold**

A classification threshold determines how confident a model must be before assigning a message to the positive class.

For binary classification, a common default is 0.5.

However, this value can be adjusted according to the application's priorities.

For example:

- Lower threshold: More messages are classified as spam, potentially increasing recall but also increasing false positives.
- Higher threshold: Fewer messages are classified as spam, potentially increasing precision but missing more spam messages.

Consider the following illustrative predictions:

| Spam probability | Threshold 0.50 | Threshold 0.30 |
| ---------------- | -------------- | -------------- |
| 0.90             | Spam           | Spam           |
| 0.70             | Spam           | Spam           |
| 0.45             | Ham            | Spam           |
| 0.35             | Ham            | Spam           |
| 0.10             | Ham            | Ham            |

Changing the threshold changes the final classification decisions even though the underlying model has not been retrained.

Threshold 0.50

Actual Positive

Actual Negative

| TPTrue positive  | 3 |
| ---------------- | - |
| FPFalse positive | 3 |
| TNTrue negative  | 2 |
| FNFalse negative | 2 |

\\(\text{Precision}=\frac{TP}{TP+FP}=\frac{3}{3+3}=50\\%\\)

\\(\text{Recall}=\frac{TP}{TP+FN}=\frac{3}{3+2}=60\\%\\)

Threshold

Give feedback

**Advantages:**

- Allows the model to reflect real-world error costs.
- Does not require changing the training dataset.
- Can improve recall or precision according to the selected objective.

**Trade-off:**

Increasing spam detection sensitivity can cause legitimate messages to be incorrectly marked as spam. The threshold should be selected using validation data, not the final test set.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://scikit-learn.org\&sz=32)

scikit-learn 1.9.1 documentation+1



### **6.6 Comparison of Imbalance-Handling Methods**

| Method               | How it works                          | Main advantage                      | Main limitation                                 |
| -------------------- | ------------------------------------- | ----------------------------------- | ----------------------------------------------- |
| Class weighting      | Changes the penalty for class errors  | No data duplication or deletion     | May increase false positives                    |
| Random oversampling  | Duplicates minority examples          | Preserves existing data             | Can cause overfitting                           |
| Random undersampling | Removes majority examples             | Reduces dataset size                | Loses useful information                        |
| SMOTE                | Generates synthetic minority examples | Adds new numerical examples         | Synthetic text features may be unrealistic      |
| Threshold adjustment | Changes the decision boundary         | Controls precision/recall trade-off | Does not create additional training information |

**Important experimental rule:** Oversampling, undersampling, and SMOTE should only be applied to the training data. The test set should retain its original class distribution. Resampling the entire dataset before splitting can cause data leakage and produce overly optimistic results.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://imbalanced-learn.org\&sz=32)

Version 0.14.2+1



## **7. Case Study: SMS Spam Detection Using Classical Machine-Learning Models**

### **7.1 Research Paper**

A relevant recent case study is:

**Soysaldı Şahin, M., Şahin, D. Ö., and Salah, A. F. (2026). "Revisiting SMS Spam Detection: The Impact of Feature Representation on Classical Machine Learning Models." Electronics, 15(4), 894.**

The study investigates how different text representation techniques influence the performance of classical machine-learning algorithms in SMS spam detection.

Its main research question is whether the representation of text has a greater effect on classification performance than the choice of classifier itself.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.mdpi.com\&sz=32)

MDPI+1



### **7.2 Dataset**

The researchers used the publicly available SMSSpamCollection dataset from the UCI Machine Learning Repository.

The dataset contains 5,574 English SMS messages divided into two categories:

**Dataset distribution**

# **5,574**

Total SMS messages

**Ham messages**

**4,827 (86.6%)**

**Spam messages**

**747 (13.4%)**

Source: Soysaldı Şahin et al. (2026).

The dataset was collected from several sources, including the Grumbletext website, the NUS SMS Corpus, and contributions from research at the National University of Singapore.

The researchers describe the dataset as containing manually labeled messages and note that it has a pronounced class imbalance.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.mdpi.com\&sz=32)

MDPI



### **7.3 Text Preprocessing**

The study applied several preprocessing operations before extracting numerical features.

These included:

1. Converting messages to lowercase.
2. Removing or normalizing numerical and special-character patterns.
3. Removing HTML markup.
4. Replacing punctuation with spaces.
5. Removing extra whitespace.
6. Tokenizing messages.
7. Removing common stop words.
8. Applying lemmatization where available.

These operations were intended to reduce unnecessary variations and make the text more consistent for classification.

An important consideration is that preprocessing should preserve useful spam indicators. For example, removing every number, currency symbol, or URL without considering its significance may eliminate information that could help identify fraudulent messages.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.mdpi.com\&sz=32)

MDPI



### **7.4 Features Compared**

The researchers evaluated seven feature representation techniques.

| Feature representation | Description                                         |
| ---------------------- | --------------------------------------------------- |
| Count Vectorization    | Represents words through their occurrence counts    |
| Binary Bag of Words    | Records whether a word appears or does not appear   |
| TF-IDF                 | Gives greater weight to informative words           |
| Word N-grams           | Captures sequences of consecutive words             |
| Character N-grams      | Captures sequences of characters within words       |
| Enhanced TF-IDF        | Combines TF-IDF with additional message information |
| Hybrid representation  | Combines word-level and character-level features    |

One particularly important technique was character-level N-grams. Unlike word-based features, character N-grams can capture partial word patterns, spelling variations, abbreviations, and attempts to disguise suspicious terms.

The enhanced TF-IDF representation also incorporated six additional metadata features:

- Message length.
- Number of capital letters.
- Capital-letter ratio.
- Number of digits.
- Number of special characters.
- Presence of a URL.

These additional features provide information about the structure of a message, not just the words it contains.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.mdpi.com\&sz=32)

MDPI+1



### **7.5 Classification Models Compared**

The study evaluated six classical machine-learning classifiers:

| Classifier                    | Main purpose                                                |
| ----------------------------- | ----------------------------------------------------------- |
| Naive Bayes                   | Probabilistic text classification                           |
| Linear Support Vector Machine | Finds a separating boundary between classes                 |
| RBF Support Vector Machine    | Uses a nonlinear decision boundary                          |
| Random Forest                 | Combines multiple decision trees                            |
| K-Nearest Neighbors           | Classifies based on nearby training examples                |
| Logistic Regression           | Estimates class probabilities using learned feature weights |

By combining seven feature representations with six classifiers, the researchers conducted 42 experimental configurations.

This approach allowed them to investigate whether the effectiveness of a model depended on the way the text was represented.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.mdpi.com\&sz=32)

MDPI



### **7.6 Experimental Method**

The researchers used stratified 10-fold cross-validation.

The complete dataset was divided into ten subsets while preserving approximately the original spam and ham proportions.

In each experiment:

- Nine folds were used for training.
- One fold was used for evaluation.
- Each fold was used once as the evaluation fold.

The same partitions were reused across all 42 configurations to make the comparison fair.

Feature extraction was fitted separately on each training fold before being applied to its evaluation fold. This helped prevent data leakage.

The study evaluated accuracy, precision, recall, F1-score, specificity, and area under the ROC curve (AUC).&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.mdpi.com\&sz=32)

MDPI+1



### **7.7 Main Results**

The best-performing configuration was:

Best reported configuration

**Character-level 3-grams + Logistic Regression**

| Evaluation metric | Reported result |
| ----------------- | --------------- |
| Accuracy          | 98.55%          |
| Spam precision    | 98.55%          |
| Spam recall       | 90.50%          |
| Spam F1-score     | 94.32%          |
| Specificity       | 99.79%          |
| AUC               | 0.9893          |

These results demonstrate that character-level features combined with Logistic Regression achieved strong performance on this dataset.

The researchers also found that Linear SVM performed comparably, while character-based representations generally outperformed the word-based representations in their experiments.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.mdpi.com\&sz=32)

MDPI+1



### **7.8 Understanding the Confusion Matrix**

The study also presented a confusion matrix for its best-performing configuration.

| Actual / Predicted | Spam | Ham   |
| ------------------ | ---- | ----- |
| Actual spam        | 676  | 71    |
| Actual ham         | 10   | 4,817 |

The results can be interpreted as follows:

- 676 spam messages were correctly detected.
- 71 spam messages were incorrectly classified as ham.
- 10 legitimate messages were incorrectly classified as spam.
- 4,817 legitimate messages were correctly classified.

This indicates that the classifier was particularly effective at preserving legitimate messages while detecting most spam messages.

However, the 71 false negatives show that some spam messages remained difficult to recognize.

The paper reports cross-validation averages for its evaluation metrics, so the displayed confusion-matrix counts should be interpreted as its reported classification outcomes rather than assuming every rounded metric can be reproduced exactly from those counts.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.mdpi.com\&sz=32)

MDPI+1



### **7.9 Critical Discussion and Limitations**

The study provides useful evidence about the importance of feature representation in SMS spam classification. Nevertheless, several limitations should be considered.

**First, the dataset is relatively old.** The SMSSpamCollection represents SMS messages collected around the early 2010s. Modern spam messages may contain URL shorteners, emoji substitutions, multilingual text, and more sophisticated attempts to imitate legitimate communication.

**Second, the dataset is English-only.** The results cannot automatically be generalized to other languages or multilingual SMS environments.

**Third, the study did not apply explicit class-imbalance correction.** It relied on stratified cross-validation and minority-class evaluation metrics rather than methods such as class weighting, SMOTE, or undersampling.

**Fourth, the study did not perform formal statistical significance testing.** The authors state that small performance differences between configurations should be interpreted as comparable rather than definitive evidence that one model is statistically superior.

**Fifth, strong benchmark results do not guarantee real-world performance.** A model may perform very well on an established dataset but become less effective when spam patterns change over time.

The researchers themselves recommend further testing on larger, newer, and multilingual SMS datasets.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.mdpi.com\&sz=32)

MDPI+1



### **7.10 Lessons from the Case Study**

The case study provides several important lessons for developing SMS spam classifiers:

1. Feature representation has a major influence on classification performance.
2. Character N-grams can help recognize spelling variations and disguised words.
3. Logistic Regression and Linear SVM can be highly effective for text classification.
4. Accuracy should not be used as the only evaluation measure when the dataset is imbalanced.
5. Precision and recall must be considered together because false spam alarms and missed spam messages have different consequences.
6. Models should be evaluated on newer and independent datasets before real-world deployment.

## **Conclusion**

Supervised text classification allows computers to automatically categorize text by learning from previously labeled examples. Binary, multiclass, and multilabel classification provide different approaches depending on how many categories are available and whether multiple labels can be assigned to one document.

Reliable model development requires careful dataset preparation. Train/test splitting separates learning from evaluation, stratification helps preserve class proportions, duplicate removal reduces the risk of misleading results, and keeping the test set independent prevents data leakage.

Multinomial Naive Bayes and Logistic Regression are two important algorithms for text classification. Naive Bayes uses probability and conditional word independence, while Logistic Regression learns feature weights to estimate class probabilities. Both can perform effectively when paired with appropriate text representations.

Evaluation metrics are equally important. Accuracy measures overall correctness, while precision, recall, and F1-score provide more detailed information about classification errors. This is especially important for imbalanced datasets, where a model can achieve high accuracy while failing to detect the minority class.

Finally, the 2026 SMS spam-detection case study demonstrates that the choice of text representation can significantly influence model performance. Its findings show that character-level 3-grams combined with Logistic Regression achieved strong results on the SMSSpamCollection dataset. However, additional evaluation on contemporary and multilingual data is necessary before assuming similar performance in real-world environments.

## **References**

1\. Kadhim, A. I. (2019). Survey on supervised machine learning techniques for automatic text classification. *Artificial Intelligence Review, 52*, 273–292. [https://doi.org/10.1007/s10462-018-09677-1](https://doi.org/10.1007/s10462-018-09677-1?utm_source=chatgpt.com)

2\. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. Chapter 13: Text Classification and Naive Bayes. [https://nlp.stanford.edu/IR-book/](https://nlp.stanford.edu/IR-book/?utm_source=chatgpt.com)

3\. Soysaldı Şahin, M., Şahin, D. Ö., & Salah, A. F. (2026). Revisiting SMS spam detection: The impact of feature representation on classical machine learning models. *Electronics, 15*(4), 894. [https://doi.org/10.3390/electronics15040894](https://doi.org/10.3390/electronics15040894?utm_source=chatgpt.com)

4\. Almeida, T., Hidalgo, J. M., & Silva, T. (2013). Towards SMS spam filtering: Results under a new dataset. *International Journal of Information Security Science, 2*(1). [https://dergipark.org.tr/en/pub/ijiss/article/167834](https://dergipark.org.tr/en/pub/ijiss/article/167834?utm_source=chatgpt.com)

5\. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357. [https://doi.org/10.1613/jair.953](https://doi.org/10.1613/jair.953?utm_source=chatgpt.com)

6\. Scikit-learn Developers. (2026). *Naive Bayes*. Scikit-learn documentation. [https://scikit-learn.org/stable/modules/naive_bayes.html](https://scikit-learn.org/stable/modules/naive_bayes.html?utm_source=chatgpt.com)

7\. Scikit-learn Developers. (2026). *Linear Models: Logistic Regression*. Scikit-learn documentation. [https://scikit-learn.org/stable/modules/linear_model.html](https://scikit-learn.org/stable/modules/linear_model.html?utm_source=chatgpt.com)

8\. Scikit-learn Developers. (2026). *Common Pitfalls and Recommended Practices: Data Leakage*. [https://scikit-learn.org/stable/common_pitfalls.html](https://scikit-learn.org/stable/common_pitfalls.html?utm_source=chatgpt.com)

9\. Scikit-learn Developers. (2026). *Tuning the Decision Threshold for Class Prediction*. [https://scikit-learn.org/stable/modules/classification_threshold.html](https://scikit-learn.org/stable/modules/classification_threshold.html?utm_source=chatgpt.com)

10\. Imbalanced-learn Developers. (2026). *Over-sampling*. Imbalanced-learn documentation. [https://imbalanced-learn.org/stable/over_sampling.html](https://imbalanced-learn.org/stable/over_sampling.html?utm_source=chatgpt.com)

## **Important points to understand before submission**

1. **Naive Bayes:** Understand Bayes' theorem, word probabilities, conditional independence, and Laplace smoothing.
2. **Logistic Regression:** Understand the sigmoid function and how positive and negative feature weights influence predictions.
3. **Data preparation:** Be able to explain why duplicates must be removed and why the test set must remain independent.
4. **Evaluation:** Know the difference between precision, recall, F1-score, and accuracy.
5. **Class imbalance:** Understand why high accuracy does not necessarily mean good spam detection.
6. **Case study:** Remember the main result: character 3-grams + Logistic Regression achieved 98.55% accuracy and 94.32% spam F1-score in the reported study.

**Recommended next step:** Save this research as your Part A draft, then review each section against the original papers and make sure you can explain the formulas and the case-study results in your own words.