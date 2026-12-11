from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import *
d=pd.read_csv(Path(__file__).resolve().parents[1]/'dataset/clean_sms_spam_practice.csv'); X,Z,y,t=train_test_split(d.text,d.label,test_size=.2,random_state=7,stratify=d.label); print('2 Split',len(X),len(Z),(y=='spam').mean(),(t=='spam').mean()); models=[make_pipeline(CountVectorizer(),MultinomialNB()),make_pipeline(TfidfVectorizer(),MultinomialNB()),make_pipeline(TfidfVectorizer(),LogisticRegression(max_iter=1000)),make_pipeline(TfidfVectorizer(),LogisticRegression(max_iter=1000,class_weight='balanced')),make_pipeline(TfidfVectorizer(stop_words='english'),LogisticRegression(max_iter=1000,class_weight='balanced'))]; rows=[]; preds=[]
for i,m in enumerate(models,1):
 m.fit(X,y); p=m.predict(Z); preds.append(p); print('3 Model',i,classification_report(t,p,zero_division=0)); rows.append([i,accuracy_score(t,p),precision_score(t,p,pos_label='spam'),recall_score(t,p,pos_label='spam'),f1_score(t,p,pos_label='spam')])
print('4 Comparison',pd.DataFrame(rows,columns=['model','accuracy','precision','recall','F1']).to_string(index=False)); C=[confusion_matrix(t,p,labels=['ham','spam']) for p in preds]; print('5 matrices',C[2],C[3]); tn,fp,fn,tp=C[3].ravel(); print('6 manual',tp,fp,fn,tn,tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn)); print('7 extra caught / alarms',tp-C[2][1,1],fp-C[2][0,1]); m=models[3]; w=m[-1].coef_[0]; n=m[0].get_feature_names_out(); print('8 weights',list(zip(n[np.argsort(w)[:10]],np.sort(w)[:10])),list(zip(n[np.argsort(w)[-10:]],np.sort(w)[-10:]))); p=preds[3]; print('9 missed',Z[(t=='spam')&(p=='ham')].head().to_string(index=False)); print('false alarms',Z[(t=='ham')&(p=='spam')].head().to_string(index=False)); s=['Claim your cash reward now','Urgent free voucher reply WIN','Meet me at the library','Please bring my notebook','Free lunch at our office tomorrow']; print('10 new',list(zip(s,m.predict(s),m.predict_proba(s)[:,1])))
