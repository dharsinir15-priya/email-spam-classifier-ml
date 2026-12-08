
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset/cleaned_emails.csv")

sns.set_style("whitegrid")

df["label_name"] = df["label"].map({
    0: "Ham",
    1: "Spam"
})

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="label_name")
plt.title("Spam vs Legitimate Email Distribution")
plt.xlabel("Email Type")
plt.ylabel("Number of Emails")
plt.savefig("graphs/email_distribution.png")
plt.show()

df["email_length"] = df["text"].apply(len)

plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="email_length",
    hue="label_name",
    bins=50,
    kde=True
)
plt.title("Email Length Distribution")
plt.xlabel("Email Length")
plt.ylabel("Frequency")
plt.savefig("graphs/email_length.png")
plt.show()

print("EDA completed successfully!")
print("\nEmail distribution:")
print(df["label_name"].value_counts())

print("\nAverage email length:")
print(df.groupby("label_name")["email_length"].mean())
