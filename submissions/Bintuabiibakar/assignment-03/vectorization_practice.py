import numpy as np
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
D=['Win a FREE phone now! Reply WIN to claim.','Free entry: win cash prizes today. Call now.','Are we still meeting for lunch today?','Please send me the lecture notes before class.','The lecture was not good, but the notes were great.']
N=['Claim your free prize now','Is the lunch meeting moved to tomorrow?']; R=['the food was tasty','the food was delicious','the food was terrible']
def h(n): print('\nTASK',n)
h(1); vocab='cash class free lunch notes win'.split()
for s in ['free cash','win free cash']:
 for w in s.split(): print(w,[int(w==v) for v in vocab])
h(2); v=CountVectorizer(); X=v.fit_transform(D); names=v.get_feature_names_out(); print(names,X.shape,X.toarray(),sep='\n'); print(v.transform(['win free phone','phone free win']).toarray())
h(3); df=np.asarray((X>0).sum(axis=0)).ravel(); print(X.sum(),len(names),names[df>1])
h(4)
for opts in [{},{'lowercase':False},{'stop_words':'english'}]: print(opts,CountVectorizer(**opts).fit(D[:1]).get_feature_names_out())
print('not retained:', 'not' in CountVectorizer(stop_words='english').fit(D).vocabulary_)
h(5)
for opts in [{'min_df':2},{'max_features':5}]:
 a=CountVectorizer(**opts).fit(D).get_feature_names_out(); print(opts,len(a),a)
h(6)
for n in [1,2]: print(CountVectorizer(ngram_range=(1,n)).fit(D[4:]).get_feature_names_out())
for n in [1,2,3]: print(n,len(CountVectorizer(ngram_range=(1,n)).fit(D).vocabulary_))
h(7); T=TfidfVectorizer().fit_transform(D); print(T.toarray().round(2))
for i in [0,1]:
 for j in X[i].indices: print(i+1,names[j],X[i,j],T[i,j])
h(8)
for w in ['cash','today']:
 j=v.vocabulary_[w]; tf=X[1,j]/X[1].sum(); idf=np.log(len(D)/df[j]); print(w,'count',X[1,j],'tokens',X[1].sum(),'df',df[j],'TF',tf,'IDF',idf,'TFIDF',tf*idf)
h(9); total=np.prod(X.shape); print(total,X.nnz,total-X.nnz,100*(total-X.nnz)/total)
h(10); a=CountVectorizer().fit(D[:4]); print(a.get_feature_names_out(),a.transform(N).toarray()); print([sorted(set(a.build_analyzer()(s))-set(a.vocabulary_)) for s in N])
h(11); b=CountVectorizer().fit(D[:4]+N); print(a.get_feature_names_out(),b.get_feature_names_out(),sorted(set(b.vocabulary_)-set(a.vocabulary_)))
h(12); c=CountVectorizer(); Z=c.fit_transform(R); print(c.get_feature_names_out(),Z.toarray(),cosine_similarity(Z),sep='\n')
