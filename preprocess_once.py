import pandas as pd
from app import preprocess_text

df = pd.read_csv("data/Cleaned_Data.csv", encoding='latin-1')
df = df[['label', 'text']].rename(columns={'label':'Label', 'text':'Email'})
df['Processed'] = df['Email'].astype(str).apply(preprocess_text)
df.to_csv("data/Preprocessed_Data.csv", index=False, encoding='latin-1')
print("✅ Saved preprocessed data as data/Preprocessed_Data.csv")
