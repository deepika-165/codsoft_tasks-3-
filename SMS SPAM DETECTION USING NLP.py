```python
# ==========================================================
# SMS SPAM DETECTION USING NLP
# Dataset: SMS Spam Collection Dataset
# Models:
#   1. Naive Bayes
#   2. Logistic Regression
#   3. Linear SVM
# ==========================================================

import pandas as pd
import numpy as np
import re
import string
import joblib
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================================
# DOWNLOAD NLTK DATA
# ==========================================================

nltk.download('stopwords')
nltk.download('wordnet')

# ==========================================================
# LOAD DATASET
# ==========================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

# Change filename if needed
df = pd.read_csv(
    "spam.csv",
    encoding="latin-1"
)

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

# ==========================================================
# CLEAN DATASET
# ==========================================================

df = df[['v1', 'v2']]

df.columns = [
    "label",
    "message"
]

print("\nFirst 5 Rows:")
print(df.head())

# ==========================================================
# CHECK MISSING VALUES
# ==========================================================

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================================
# LABEL ENCODING
# ham = 0
# spam = 1
# ==========================================================

df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# ==========================================================
# DATASET DISTRIBUTION
# ==========================================================

print("\nClass Distribution:")
print(df["label"].value_counts())

plt.figure(figsize=(6,4))

sns.countplot(
    x=df["label"]
)

plt.title("Spam vs Ham Messages")
plt.xticks(
    [0,1],
    ["Ham","Spam"]
)

plt.tight_layout()

plt.savefig(
    "class_distribution.png",
    dpi=300
)

plt.show()

# ==========================================================
# TEXT PREPROCESSING
# ==========================================================

stop_words = set(
    stopwords.words("english")
)

lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r'[^a-zA-Z\s]',
        ' ',
        text
    )

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

print("\nCleaning Messages...")

df["clean_message"] = (
    df["message"]
    .apply(clean_text)
)

# ==========================================================
# TF-IDF VECTORIZATION
# ==========================================================

tfidf = TfidfVectorizer(
    max_features=5000
)

X = tfidf.fit_transform(
    df["clean_message"]
)

y = df["label"]

print("\nTF-IDF Shape:")
print(X.shape)

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# ==========================================================
# MODEL 1
# NAIVE BAYES
# ==========================================================

print("\n" + "=" * 60)
print("NAIVE BAYES")
print("=" * 60)

nb_model = MultinomialNB()

nb_model.fit(
    X_train,
    y_train
)

nb_pred = nb_model.predict(
    X_test
)

nb_acc = accuracy_score(
    y_test,
    nb_pred
)

print(
    "Accuracy:",
    nb_acc
)

# ==========================================================
# MODEL 2
# LOGISTIC REGRESSION
# ==========================================================

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION")
print("=" * 60)

lr_model = LogisticRegression(
    max_iter=1000
)

lr_model.fit(
    X_train,
    y_train
)

lr_pred = lr_model.predict(
    X_test
)

lr_acc = accuracy_score(
    y_test,
    lr_pred
)

print(
    "Accuracy:",
    lr_acc
)

# ==========================================================
# MODEL 3
# LINEAR SVM
# ==========================================================

print("\n" + "=" * 60)
print("LINEAR SVM")
print("=" * 60)

svm_model = LinearSVC()

svm_model.fit(
    X_train,
    y_train
)

svm_pred = svm_model.predict(
    X_test
)

svm_acc = accuracy_score(
    y_test,
    svm_pred
)

print(
    "Accuracy:",
    svm_acc
)

# ==========================================================
# MODEL COMPARISON
# ==========================================================

results = pd.DataFrame({

    "Model": [
        "Naive Bayes",
        "Logistic Regression",
        "Linear SVM"
    ],

    "Accuracy": [
        nb_acc,
        lr_acc,
        svm_acc
    ]
})

print("\nModel Comparison:")
print(results)

# ==========================================================
# ACCURACY GRAPH
# ==========================================================

plt.figure(figsize=(8,5))

plt.bar(
    results["Model"],
    results["Accuracy"]
)

plt.title(
    "Model Accuracy Comparison"
)

plt.ylabel(
    "Accuracy"
)

plt.tight_layout()

plt.savefig(
    "accuracy_comparison.png",
    dpi=300
)

plt.show()

# ==========================================================
# BEST MODEL
# ==========================================================

best_model = svm_model
best_pred = svm_pred

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        best_pred
    )
)

# ==========================================================
# CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    y_test,
    best_pred
)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap="Blues"
)

plt.title(
    "Confusion Matrix"
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300
)

plt.show()

# ==========================================================
# SAVE MODEL
# ==========================================================

joblib.dump(
    best_model,
    "sms_spam_model.pkl"
)

joblib.dump(
    tfidf,
    "tfidf_vectorizer.pkl"
)

print("\nModel Saved Successfully!")

# ==========================================================
# CUSTOM PREDICTION
# ==========================================================

sample_sms = """
Congratulations!
You have won a free iPhone.
Click here to claim your reward.
"""

sample_sms = clean_text(
    sample_sms
)

sample_vector = tfidf.transform(
    [sample_sms]
)

prediction = best_model.predict(
    sample_vector
)

print("\nPrediction Result:")

if prediction[0] == 1:
    print("SPAM MESSAGE")
else:
    print("HAM MESSAGE")

print("\nProject Completed Successfully!")
```
