import html 
import pandas as pd 

raw_path = "dataset/sms_spam_raw.csv"

df = pd.read_csv(raw_path)
print("raw", len(df) , "| columns:", df.columns.tolist())
print(df.head())

#missing value
print("missing value", df.isnull().sum())

#duplicate text
print(df["text"].duplicated().sum())


#lebel count


df["label"]= df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
print(df["label"].value_counts())

#spam share 
print((df["label"] == "spam").mean()* 100)



#Clean and split
before = len(df)
df = df.dropna(subset=["text"])
print("before rows", before , "->" , len(df))

#duplicte 
before = df.shape
df = df.drop_duplicates(subset=["text"])
after = df.shape
print(f"Dropped duplicate: {before},  {after}")

output_path = "dataset/clean_sms.csv"
df.to_csv(output_path, index=False)
print("clean dataset seved sucessfully")
print("dataset", output_path)


