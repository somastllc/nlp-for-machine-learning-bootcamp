from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parents[1]/'dataset'
d=pd.read_csv(P/'sms_spam.csv'); print('1 Explore',len(d),d.text.isna().sum(),d.text.duplicated().sum(),d.label.value_counts(),(d.label=='spam').mean(),sep='\n'); d.label=d.label.str.strip().str.lower().str.rstrip('.'); d=d.dropna(subset=['text']).drop_duplicates('text'); print('2 Clean',len(d)); d.to_csv(P/'clean_sms_spam_practice.csv',index=False); d.to_csv(P/'clean_sms_spam.csv',index=False)
