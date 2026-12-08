
# PROJECT DOCUMENTATION

# Email Spam Classifier Using Machine Learning

## 1. Internship Details

- Intern ID: CT-6925
- Name: Priya Dharsini R
- Internship Duration: 1 Month
- Project Title: Email Spam Classifier Using Machine Learning

## 2. Introduction

Email is one of the most widely used communication methods. However, unwanted spam emails are a major problem for users. Spam emails may contain advertisements, suspicious links, and misleading messages.

This project uses machine learning to automatically classify emails as Spam or Ham (Legitimate).

## 3. Problem Statement

Manually identifying unwanted emails is time-consuming. Users may accidentally open suspicious emails or miss important legitimate messages.

An automated email classification system is needed to identify spam messages accurately.

## 4. Project Objectives

- Collect an email dataset.
- Clean and preprocess email content.
- Perform exploratory data analysis.
- Convert email text into numerical features.
- Train machine learning models.
- Compare model performance.
- Develop an interactive web dashboard.

## 5. Dataset Description

The project uses the SpamAssassin Public Mail Corpus.

Dataset details:

- Original emails: 2,799
- Cleaned emails: 2,720
- HAM: Legitimate emails
- SPAM: Unwanted emails

The dataset contains email messages used to train and evaluate the classification models.

## 6. Technologies Used

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 7. Methodology

### 7.1 Data Collection

Email messages were collected from the SpamAssassin Public Mail Corpus.

### 7.2 Data Cleaning

The dataset was cleaned by removing invalid and empty email records and handling missing values.

### 7.3 Exploratory Data Analysis

Graphs were created to understand email distribution and email length.

### 7.4 Text Feature Extraction

TF-IDF (Term Frequency-Inverse Document Frequency) was used to convert email text into numerical features.

### 7.5 Model Training

Two machine learning algorithms were trained:

1. Multinomial Naive Bayes
2. Logistic Regression

### 7.6 Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## 8. Model Performance

The following results were obtained:

| Algorithm | Accuracy |
|---|---:|
| Naive Bayes | 97.43% |
| Logistic Regression | 97.79% |

Logistic Regression achieved the highest accuracy of 97.79% and was selected as the final model.

## 9. System Implementation

A web dashboard was developed using Streamlit.

The dashboard allows users to:

- Enter email content.
- Check whether an email is Spam or Ham.
- View prediction probabilities.
- Compare machine learning model performance.

## 10. Expected Output

The system produces two possible classifications:

- HAM: Legitimate email.
- SPAM: Unwanted email.

The dashboard also displays the probability of each classification.

## 11. Advantages

- Automatic email classification.
- Reduces manual effort.
- Interactive dashboard.
- Uses machine learning algorithms.
- Provides prediction probabilities.

## 12. Limitations

- Classification depends on the training dataset.
- Unfamiliar email patterns may lead to incorrect predictions.
- Accuracy may vary with real-world email content.

## 13. Future Enhancements

- Train with a larger and more diverse email dataset.
- Improve text preprocessing.
- Explore additional machine learning algorithms.
- Add email file upload support.
- Improve the dashboard interface.

## 14. Conclusion

The Email Spam Classifier project demonstrates how machine learning and natural language processing can be used to identify unwanted emails.

Two machine learning algorithms were compared, and Logistic Regression achieved 97.79% accuracy on the test dataset.

The project provides an interactive Streamlit dashboard for email classification and demonstrates a practical application of machine learning.

## 15. References

- SpamAssassin Public Mail Corpus
- Scikit-learn Documentation
- Streamlit Documentation
- Pandas Documentation
- Python Documentation
