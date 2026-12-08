
import pandas as pd
import re

df = pd.read_csv("dataset/emails.csv")

print("Before cleaning:", len(df))

df = df.dropna(subset=["text"])
df = df.drop_duplicates()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["text"] = df["text"].apply(clean_text)

df = df[df["text"].str.strip() != ""]

df.to_csv("dataset/cleaned_emails.csv", index=False)

print("After cleaning:", len(df))
print("Missing values:", df.isnull().sum().sum())
print("Cleaned dataset saved successfully!")
