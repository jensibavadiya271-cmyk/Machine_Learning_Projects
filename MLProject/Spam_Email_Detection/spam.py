import pandas as pd

df = pd.read_csv("E:\\MLProject\\Spam_Email_Detection\\Data\\spam.csv",encoding="latin-1")

# print(df.head())
# print(df.tail())
# print(df.shape)
# print(df.columns)
# print(df.dtypes)
# print(df.info())
# print(df.describe())
# print(df.nunique())

# print(df.isnull().sum())
# print(df.duplicated().sum())

# Data cleaning
print(df.columns)

df = df.rename(
    columns={"v1" : "label",
           "v2" : "message"}
)

print(df)

df.columns = df.columns.str.strip()
X = df.drop(columns=["Unnamed: 2","Unnamed: 3","Unnamed: 4"],errors="ignore")
print(X.columns)
print(X.shape)

# duplicated
print(df.isnull().sum())
print(df.duplicated().sum())
df = df.drop_duplicates()
print(df)

print(df.duplicated().sum())

df["label"].value_counts()
df["label"].value_counts(normalize=True)*100

# import matplotlib.pyplot as plt

# df["label"].value_counts().plot(
#     kind="bar",
#     figsize=(6, 4)
# )

# plt.title("Spam vs Ham Messages")
# plt.xlabel("Message Type")
# plt.ylabel("Count")
# plt.xticks(rotation=0)
# plt.show()

df["message_len"] = df["message"].apply(len)
print(df)

print(df["message_len"].describe())

# # histogram
# df.groupby("label")["message_len"].mean()
# plt.figure(figsize=(8, 5))

# plt.hist(df["message_len"], bins=30)

# plt.title("Message Length Distribution")
# plt.xlabel("Message Length")
# plt.ylabel("Frequency")

# plt.show()

import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))

stemmer = PorterStemmer()

lemmatizer = WordNetLemmatizer()

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation (keep numbers)
    text = re.sub(r'[^\w\s]', '', text)

    # Tokenization
    words = word_tokenize(text)

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Stemming
    words = [stemmer.stem(word) for word in words]

    # Join words
    return " ".join(words)

df['clean_message'] = df['message'].apply(clean_text)
print(df[['message', 'clean_message']].head(10))

# train-test split
X = df["clean_message"]
y = df["label"]

from sklearn.model_selection import train_test_split
X_train , X_test , y_train , y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer

vectorizer = CountVectorizer()
X_train_vect = vectorizer.fit_transform(X_train)
X_test_vect = vectorizer.transform(X_test)
print(vectorizer.get_feature_names_out())

# TF - IDF
tfidf = TfidfVectorizer()
X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)
print(tfidf.get_feature_names_out())

print("BoW Training Shape:", X_train_vect.shape)
print("TF-IDF Training Shape:", X_train_tfidf.shape)

# model training
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# naive bayes
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf,y_train)
nb_prediction = nb_model.predict(X_test_tfidf)

# logisticmodel
lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train_tfidf, y_train)

lr_prediction = lr_model.predict(X_test_tfidf)

# svm
svm_model = LinearSVC()

svm_model.fit(X_train_tfidf, y_train)

svm_prediction = svm_model.predict(X_test_tfidf)

print("Naive Bayes:", nb_prediction[:10])

print("Logistic Regression:", lr_prediction[:10])

print("SVM:", svm_prediction[:10])

# actual vs predicted
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Naive_Bayes": nb_prediction,
    "Logistic_Regression": lr_prediction,
    "SVM": svm_prediction
})

print(comparison.head(10))

# model training
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

results = pd.DataFrame({
    "Model": ["Naive Bayes", "Logistic Regression", "SVM"],

    "Accuracy": [
        accuracy_score(y_test, nb_prediction),
        accuracy_score(y_test, lr_prediction),
        accuracy_score(y_test, svm_prediction)
    ],

    "Precision": [
        precision_score(y_test, nb_prediction, pos_label="spam"),
        precision_score(y_test, lr_prediction, pos_label="spam"),
        precision_score(y_test, svm_prediction, pos_label="spam")
    ],

    "Recall": [
        recall_score(y_test, nb_prediction, pos_label="spam"),
        recall_score(y_test, lr_prediction, pos_label="spam"),
        recall_score(y_test, svm_prediction, pos_label="spam")
    ],

    "F1_Score": [
        f1_score(y_test, nb_prediction, pos_label="spam"),
        f1_score(y_test, lr_prediction, pos_label="spam"),
        f1_score(y_test, svm_prediction, pos_label="spam")
    ]
})

print(results.sort_values(by="F1_Score", ascending=False))

# confusion matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(
    y_test,
    svm_prediction,
    labels=["ham", "spam"]
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["ham", "spam"],
    yticklabels=["ham", "spam"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("SVM Confusion Matrix")
plt.show()

# error analysis
error_df = pd.DataFrame({
    "Actual" : y_test.values,
    "Predicted" : svm_prediction,
    "Message" : X_test.values
})

# false positive
false_positives = error_df[
    (error_df["Actual"] == "ham") &
    (error_df["Predicted"] == "spam")
]

print("False Positives:", len(false_positives))

print(false_positives.head(10))

# false negative
false_negatives = error_df[
    (error_df["Actual"] == "spam") &
    (error_df["Predicted"] == "ham")
]

print("False Negatives:", len(false_negatives))

print(false_negatives.head(10))

# correctly message
correct_predictions = error_df[
    error_df["Actual"] == error_df["Predicted"]
]

print("Correct Predictions:", len(correct_predictions))

# new data prediction
new_messages = [
    "Congratulations! You won a free iPhone. Claim now!",
    "Hey, are you coming to college tomorrow?",
    "URGENT! You have won 50000 cash prize. Call now!",
    "I will meet you at 5 pm.",
    "Your account has been selected for a free reward."
]

cleaned_message = [clean_text(msg) for msg in new_messages]
new_messages_tfidf = tfidf.transform(cleaned_message)
predictions = svm_model.predict(new_messages_tfidf)

for message, prediction in zip(new_messages, predictions):

    if prediction == "spam":
        print("Message:", message)
        print("Prediction: SPAM")

    else:
        print("Message:", message)
        print("Prediction: HAM")

    print("-" * 50)
    
prediction_df = pd.DataFrame({
    "Message": new_messages,
    "Prediction": predictions
})

print(prediction_df)