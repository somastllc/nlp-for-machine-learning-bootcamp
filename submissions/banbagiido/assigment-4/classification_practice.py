import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# If your cleaned CSV uses other column names, change these two lines.
TEXT_COL = 'text'
LABEL_COL = 'label'


def heading(title):
    print()
    print('=' * 60)
    print(title)
    print('=' * 60)


# ---------- Task 2b: load and split ----------
heading('TASK 2b: Load cleaned data and split')
df = pd.read_csv('dataset/clean_sms_spam_practice.csv')
X = df[TEXT_COL]
y = df[LABEL_COL]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7, stratify=y)
print('Train size:', len(X_train), '| spam share:', round((y_train == 'spam').mean(), 4))
print('Test size: ', len(X_test), '| spam share:', round((y_test == 'spam').mean(), 4))

# ---------- Task 3: five pipelines ----------
heading('TASK 3: Train five pipelines')
models = {
    '1 Count + NB': Pipeline([('vec', CountVectorizer()), ('clf', MultinomialNB())]),
    '2 TF-IDF + NB': Pipeline([('vec', TfidfVectorizer()), ('clf', MultinomialNB())]),
    '3 TF-IDF + LR': Pipeline([('vec', TfidfVectorizer()),
                               ('clf', LogisticRegression(max_iter=1000))]),
    '4 TF-IDF + LR balanced': Pipeline([('vec', TfidfVectorizer()),
                                        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))]),
    '5 TF-IDF stopwords + LR balanced': Pipeline([('vec', TfidfVectorizer(stop_words='english')),
                                                  ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))]),
}

preds = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds[name] = model.predict(X_test)
    print()
    print('--- Model', name, '---')
    print(classification_report(y_test, preds[name], digits=4))

# ---------- Task 4: comparison table ----------
heading('TASK 4: Comparison table')
rows = []
for name, p in preds.items():
    rows.append({
        'model': name,
        'accuracy': accuracy_score(y_test, p),
        'spam_precision': precision_score(y_test, p, pos_label='spam'),
        'spam_recall': recall_score(y_test, p, pos_label='spam'),
        'spam_f1': f1_score(y_test, p, pos_label='spam'),
    })
table = pd.DataFrame(rows).round(4)
print(table.to_string(index=False))
print('Best spam recall:', table.loc[table['spam_recall'].idxmax(), 'model'])

# ---------- Task 5: confusion matrices ----------
heading('TASK 5: Confusion matrices (rows=actual, cols=predicted; order ham, spam)')
labels = ['ham', 'spam']
cms = {}
for name in ['3 TF-IDF + LR', '4 TF-IDF + LR balanced']:
    cm = confusion_matrix(y_test, preds[name], labels=labels)
    cms[name] = cm
    tn, fp, fn, tp = cm.ravel()
    print()
    print('Model', name)
    print(cm)
    print(f'TP={tp}  FP={fp}  FN={fn}  TN={tn}')

# ---------- Task 6: metrics by hand ----------
heading('TASK 6: Metrics by hand (model 4)')
tn, fp, fn, tp = cms['4 TF-IDF + LR balanced'].ravel()
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print(f'Precision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {precision:.4f}')
print(f'Recall    = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {recall:.4f}')
print(f'F1 = 2*P*R / (P+R) = 2*{precision:.4f}*{recall:.4f} / ({precision:.4f}+{recall:.4f}) = {f1:.4f}')
print('Compare with the classification report of model 4 above.')

# ---------- Task 7: class imbalance ----------
heading('TASK 7: Class imbalance (model 3 vs model 4)')
tn3, fp3, fn3, tp3 = cms['3 TF-IDF + LR'].ravel()
print('Extra spam caught (TP4 - TP3):', tp - tp3)
print('Extra false alarms (FP4 - FP3):', fp - fp3)

# ---------- Task 8: what the model learned ----------
heading('TASK 8: Top words in model 4')
m4 = models['4 TF-IDF + LR balanced']
words = m4.named_steps['vec'].get_feature_names_out()
weights = m4.named_steps['clf'].coef_[0]
order = weights.argsort()
print('Top 10 SPAM words (largest positive weights):')
for i in order[::-1][:10]:
    print(f'  {words[i]:15s} {weights[i]:+.4f}')
print('Top 10 HAM words (most negative weights):')
for i in order[:10]:
    print(f'  {words[i]:15s} {weights[i]:+.4f}')

# ---------- Task 9: error analysis ----------
heading('TASK 9: Error analysis (model 4)')
results = pd.DataFrame({'text': X_test.values, 'actual': y_test.values,
                        'pred': preds['4 TF-IDF + LR balanced']})
missed = results[(results.actual == 'spam') & (results.pred == 'ham')]
false_alarms = results[(results.actual == 'ham') & (results.pred == 'spam')]
print('Missed spam (up to 5):')
for t in missed.head(5).text:
    print('  -', t)
print('False alarms (up to 5):')
for t in false_alarms.head(5).text:
    print('  -', t)

# ---------- Task 10: new messages ----------
heading('TASK 10: New messages (model 4)')
new_messages = [
    'WINNER! You have won a free prize. Call 0800 123456 now to claim your reward',
    'Urgent: your account is blocked. Click the link to verify and get 500 free credit',
    'Hey, are you coming to class tomorrow? Bring the notes please',
    'Mom said dinner is at 8, do not be late',
    'Free entry to our weekend draw, reply YES to join',
]
probs = m4.predict_proba(new_messages)[:, list(m4.classes_).index('spam')]
labels_pred = m4.predict(new_messages)
for msg, lab, pr in zip(new_messages, labels_pred, probs):
    print(f'[{lab}] P(spam)={pr:.3f} | {msg}')
