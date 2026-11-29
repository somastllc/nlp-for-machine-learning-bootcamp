import pandas as pd

# If your CSV uses other column names (e.g. v1 / v2), change these two lines.
TEXT_COL = 'text'
LABEL_COL = 'label'


def heading(title):
    print()
    print('=' * 60)
    print(title)
    print('=' * 60)


heading('TASK 1: Explore the raw dataset')
df = pd.read_csv('dataset/sms_spam.csv', encoding='latin-1')
print('Rows:', len(df))
print('Missing text:', df[TEXT_COL].isna().sum())
print('Duplicate text:', df[TEXT_COL].duplicated().sum())
print('Label counts:')
print(df[LABEL_COL].value_counts())
spam_share = (df[LABEL_COL] == 'spam').mean()
print(f'Spam share: {spam_share:.4f} ({spam_share * 100:.2f}%)')

heading('TASK 2a: Clean the dataset')
clean = df.dropna(subset=[TEXT_COL])
print('Rows after removing missing text:', len(clean))
clean = clean.drop_duplicates(subset=[TEXT_COL])
print('Rows after removing duplicates:', len(clean))
print('Label counts after cleaning:')
print(clean[LABEL_COL].value_counts())
clean_share = (clean[LABEL_COL] == 'spam').mean()
print(f'Spam share after cleaning: {clean_share:.4f}')

clean[[LABEL_COL, TEXT_COL]].to_csv('dataset/clean_sms_spam_practice.csv', index=False)
print('Saved dataset/clean_sms_spam_practice.csv')
