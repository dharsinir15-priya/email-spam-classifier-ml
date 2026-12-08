
import os
import pandas as pd
from email import policy
from email.parser import BytesParser

def extract_email(file_path):
    try:
        with open(file_path, "rb") as file:
            msg = BytesParser(policy=policy.default).parse(file)

        subject = str(msg.get("subject", ""))
        body = ""

        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    try:
                        body += str(part.get_content())
                    except Exception:
                        pass
        else:
            try:
                body = str(msg.get_content())
            except Exception:
                body = ""

        return subject + " " + body

    except Exception:
        return ""

emails = []

folders = {
    "easy_ham_2": 0,
    "spam_2": 1
}

for folder, label in folders.items():
    folder_path = os.path.join("dataset", "raw", folder)

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if os.path.isfile(file_path):
            text = extract_email(file_path)

            if text.strip():
                emails.append({
                    "text": text,
                    "label": label
                })

df = pd.DataFrame(emails)
df.to_csv("dataset/emails.csv", index=False)

print("Dataset prepared successfully!")
print("\nEmail distribution:")
print(df["label"].value_counts())
print("\nTotal emails:", len(df))
