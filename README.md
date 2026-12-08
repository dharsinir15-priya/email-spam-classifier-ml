
# Email Spam Classifier Using Machine Learning

## Internship Details

- **Intern ID:** CT-6925
- **Full Name:** Priya Dharsini R
- **Internship Duration:** 1 Month
- **Project Name:** Email Spam Classifier Using Machine Learning

## Project Scope

The Email Spam Classifier is a machine learning project designed to identify whether an email is legitimate (HAM) or unwanted (SPAM).

The system uses Natural Language Processing (NLP) and machine learning algorithms to analyze email content and classify messages automatically.

## Objectives

- Collect and prepare email datasets.
- Clean and preprocess email text.
- Perform Exploratory Data Analysis.
- Train machine learning classification models.
- Compare model performance.
- Develop an interactive Streamlit dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Streamlit
- TF-IDF Vectorization

## Dataset

The project uses the SpamAssassin Public Mail Corpus.

- HAM emails: Legitimate emails.
- SPAM emails: Unwanted emails.
- Original dataset: 2,799 emails.
- Cleaned dataset: 2,720 emails.

## Machine Learning Algorithms

1. Multinomial Naive Bayes
2. Logistic Regression

## Model Performance

| Algorithm | Accuracy |
|---|---:|
| Naive Bayes | 97.43% |
| Logistic Regression | 97.79% |

The Logistic Regression model achieved the highest accuracy of 97.79%.

## Project Structure

```text
Email-Spam-Classifier/
├── dataset/
├── src/
├── models/
├── dashboard/
├── graphs/
├── screenshots/
├── documentation/
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

1. Clone the repository.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

## Expected Output

The application classifies email messages into:

- HAM – Legitimate Email
- SPAM – Spam Email

It also displays prediction probabilities and model performance.

## Conclusion

This project demonstrates how machine learning and natural language processing can be used to detect unwanted emails. The trained Logistic Regression model achieved 97.79% accuracy on the test dataset.

## Screenshots

Project dashboard and prediction screenshots will be added here.
