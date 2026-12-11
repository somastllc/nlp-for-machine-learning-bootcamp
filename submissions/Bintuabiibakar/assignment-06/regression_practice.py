from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error as mae,root_mean_squared_error as rmse,r2_score
D=pd.read_csv(Path(__file__).resolve().parents[1]/'dataset/clean_hotel_reviews_practice.csv'); X,Z,y,t=train_test_split(D.text,D.Reviewer_Score,test_size=.2,random_state=7); print('2 split',len(X),len(Z),y.mean(),t.mean());
for k in [y.mean(),y.median()]: print('3 baseline',k,mae(t,np.full(len(t),k)),rmse(t,np.full(len(t),k)))
M=[]; rows=[]
for i,r in enumerate([LinearRegression(),Ridge(alpha=.1),Ridge(alpha=1),Ridge(alpha=10),Ridge(alpha=1)],1):
 m=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,stop_words='english' if i==5 else None),r); m.fit(X,y); p=m.predict(Z); row=[i,mae(y,m.predict(X)),mae(t,p),rmse(t,p),r2_score(t,p)]; print('4 model',row,flush=True); rows.append(row); M.append(m)
print('5 comparison',pd.DataFrame(rows,columns=['model','train MAE','test MAE','RMSE','R2']).to_string(index=False)); m=M[2]; p=m.predict(Z); e=p[:5]-t.iloc[:5].to_numpy(); print('6 manual',list(zip(t.iloc[:5],p[:5],e)),np.abs(e).mean(),np.sqrt(np.mean(e**2)),mae(t.iloc[:5],p[:5]),rmse(t.iloc[:5],p[:5])); q=np.clip(p,2.5,10); print('7 clip',p.min(),p.max(),mae(t,q),rmse(t,q),r2_score(t,q),np.mean(abs(q-t)<=1)); s=['The room was not clean','The staff were not rude','The bed was not comfortable']; print('8 negation',list(zip(s,m.predict(s),M[4].predict(s)))); w=m[-1].coef_; n=m[0].get_feature_names_out(); print('9 weights',list(zip(n[np.argsort(w)[:10]],np.sort(w)[:10])),list(zip(n[np.argsort(w)[-10:]],np.sort(w)[-10:]))); word=n[np.argsort(w)[-1]]; print('example feature',word,X[X.str.contains(word,regex=False,case=False)].head(3).to_string(index=False)); a=pd.DataFrame({'text':Z,'true':t,'pred':q}); a['error']=a.pred-a.true; print('10 bands',a.groupby(a.true.round()).pred.mean()); print(a.nlargest(5,'error').to_string(index=False),a.nsmallest(5,'error').to_string(index=False)); s=['Wonderful clean room and helpful staff','Excellent location and comfortable bed','Dirty bathroom and rude staff','No hot water and terrible noise','Nice room but breakfast was poor']; print('11 new',list(zip(s,np.clip(m.predict(s),2.5,10))))
