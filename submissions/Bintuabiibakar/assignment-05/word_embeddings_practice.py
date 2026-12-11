from pathlib import Path
import numpy as np,pandas as pd
from nltk import word_tokenize
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
D=pd.read_csv(Path(__file__).resolve().parents[1]/'dataset/clean_sms_spam.csv'); X,Z,y,t=train_test_split(D.text,D.label,test_size=.2,random_state=7,stratify=D.label); print('1 explore',len(D),D.label.value_counts(),len(X),len(Z),(y=='spam').mean(),(t=='spam').mean());
def tok(s): return [w for w in word_tokenize(s.lower(),preserve_line=True) if w.isalnum()]
A=[tok(s) for s in X]; B=[tok(s) for s in Z]; print('2 tokenize',X.iloc[0],A[0]); models=[Word2Vec(A,vector_size=50,window=3,min_count=2,epochs=20,workers=1,seed=7,sg=i) for i in [0,1]]; word='free'; pairs=[('free','cash'),('call','phone')]
for m in models:
 print('3 embedding',m.sg,len(m.wv),m.wv[word][:5]); print('4 neighbors',m.wv.most_similar(word,topn=5)); print([(a,b,m.wv.similarity(a,b)) for a,b in pairs])
m=models[0]; a,b=[m.wv[w] for w in pairs[0]]; print('manual cosine',np.dot(a,b),np.linalg.norm(a),np.linalg.norm(b),np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),m.wv.similarity(*pairs[0]));
def avg(s):
 v=[m.wv[w] for w in s if w in m.wv]; return np.mean(v,axis=0) if v else np.zeros(50)
U=np.array([avg(s) for s in A]); V=np.array([avg(s) for s in B]); print('5 matrices',U.shape,V.shape,sum(not any(w in m.wv for w in s) for s in B)); tf=TfidfVectorizer(stop_words='english',ngram_range=(1,2)); F=tf.fit_transform(X); G=tf.transform(Z); clf=[RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=7),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=7),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=7)]; rows=[]; preds=[]
for i,(c,u,v) in enumerate(zip(clf,[U,U,F],[V,V,G]),1):
 c.fit(u,y); p=c.predict(v); preds.append(p); cm=confusion_matrix(t,p,labels=['ham','spam']); rows.append([i,accuracy_score(t,p),precision_score(t,p,pos_label='spam'),recall_score(t,p,pos_label='spam'),f1_score(t,p,pos_label='spam'),cm[0,1]]); print('6/7 model',i,'rows actual ham/spam, columns predicted ham/spam',cm)
print(pd.DataFrame(rows,columns=['model','accuracy','precision','recall','F1','false alarms']).to_string(index=False)); p=preds[0]; print('8 missed',Z[(t=='spam')&(p=='ham')].head().to_string(index=False)); print('false alarms',Z[(t=='ham')&(p=='spam')].head().to_string(index=False)); a,b=avg(tok('call me now')),avg(tok('now call me')); print('9 order',a,b,np.allclose(a,b)); s=['Claim your cash prize now','Win a free voucher today','Meet me after class','Please call your sister','Free lunch at work']; print('10 new',list(zip(s,clf[0].predict([avg(tok(x)) for x in s]))))
