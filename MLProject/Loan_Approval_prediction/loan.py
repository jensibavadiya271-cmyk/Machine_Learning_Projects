import pandas as pd

df = pd.read_csv("E:\\MLProject\\Loan_Approval_prediction\\Dataset\\loan_approval_dataset.csv")
print(df.head())
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.info())
print(df.describe())
df.columns = df.columns.str.strip()
print(df.columns)

numerical_columns = df.select_dtypes(include="number")
print(numerical_columns.columns)

categorical_columns = df.select_dtypes(include=["object","string"])
print(categorical_columns.columns)

print(df.isnull().sum())
print(df.duplicated().sum())

# EDA
# loan approval vs rejection
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(13,5))
sns.countplot(data=df)
plt.xlabel("Loan status")
plt.ylabel("transaction")
plt.title("Distribution of loan status")
plt.show()

# Analyze applicant income distribution.
plt.hist(df["income_annum"])
plt.xlabel("Applicant Income")
plt.ylabel("Number of Applicants")
plt.title("Applicant Income Distribution")
plt.show()

# Analyze loan amount distribution.
plt.hist(df["loan_amount"])
plt.xlabel("loan amount")
plt.ylabel("Number of loan")
plt.title("loan amount Distribution")
plt.show()

# Analyze credit score distribution.
plt.hist(df["cibil_score"])
plt.xlabel("Credit score")
plt.ylabel("Number of score")
plt.title("Credit score distribution")
plt.show()

# Identify outliers using boxplots.
cols = ["income_annum","loan_amount","loan_term","cibil_score","residential_assets_value","commercial_assets_value",
       "luxury_assets_value","bank_asset_value"]

for col in cols:
       Q1 = df[col].quantile(0.25)
       Q3 = df[col].quantile(0.75)

       IQR = Q3 - Q1

       lower = Q1 - 1.5 * IQR
       upper = Q3 + 1.5 * IQR

       outlier = df[(df[col] < lower) | (df[col] > upper)]

print("Q1 :",Q1)
print("Q3 :",Q3)
print("Lower :",lower)
print("Upper :",upper)
print("IQR :",IQR)
print("Outlier :",outlier)
print(len(outlier))

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(15, 8))

for i, col in enumerate(cols):
    plt.subplot(2, 4, i + 1)
    sns.boxplot(y=df[col])
    plt.title(col)

plt.tight_layout()
plt.show()

# Analyze correlations between numerical features.
cols = ["income_annum","loan_amount","loan_term","cibil_score","residential_assets_value","commercial_assets_value",
       "luxury_assets_value","bank_asset_value"]

correlation = df[cols].corr()
import seaborn as sns
import matplotlib.pyplot as plt
sns.heatmap(correlation,annot=True,cmap="coolwarm")
plt.title("correlation heatmap")
plt.show()

# feature engineering
# unneccesary columns remove
df.drop(columns=["loan_id"],inplace=True)

# # target variable 
X = df.drop(columns=["loan_status"])
y = df["loan_status"]

# verify
print("Features:", X.columns)
print("Target:", y.name)

print("X Shape:", X.shape)
print("y Shape:", y.shape)

cols = ["income_annum","loan_amount","loan_term","cibil_score","residential_assets_value","commercial_assets_value",
       "luxury_assets_value","bank_asset_value"]

correlation = df[cols].corr()
print(correlation)

# heatmap
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(12,8))

sns.heatmap(correlation,annot=True,cmap="coolwarm",fmt=".2f")
plt.title("Loan Approval - Correlation Heatmap")
plt.show()

# handle categorical feature
categorical_columns = df.select_dtypes(include=["object","string"])
print(categorical_columns.columns)

# encoding
X = df.drop(columns=["loan_status"])
y = df["loan_status"]

X = pd.get_dummies(
    X,
    columns=["education","self_employed"],
    dtype=int
)
print(X)

# # handle numeric feature
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

numeric_cols = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value"
]

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

print(y.value_counts())
print(y.value_counts(normalize=True) * 100)

# verify feature columns
print("Target in X:", "loan_status" in X.columns)
print(X.dtypes)
print("X shape:", X.shape)
print("X_train shape:", X_train_scaled.shape)
print("X_test shape:", X_test_scaled.shape)
print(X.select_dtypes(include=["object", "string"]).columns)

# verify target variable
print(y.unique())
print(y.dtype)
print(y.nunique())
print(y.value_counts())
print(y.value_counts(normalize=True) * 100)
print(y.isnull().sum())
print(y.shape)

# Model training
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,classification_report,precision_score,recall_score,f1_score,accuracy_score
import numpy as np

models = {
    "LogisticRegression" : LogisticRegression(max_iter=1000,random_state=42),
    "DecisionTreeClassifier" : DecisionTreeClassifier(random_state=42),
    "RandomForestClassifier" : RandomForestClassifier(random_state=42)
}

result = []

for name,model in models.items():
    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test,y_pred)
    precision = precision_score(y_test,y_pred,average="weighted")
    recall = recall_score(y_test,y_pred,average="weighted")
    f1 = f1_score(y_test,y_pred,average="weighted")
    accuracy = accuracy_score(y_test,y_pred)
    classification = classification_report(y_test,y_pred,output_dict=True)

    result.append({
            "Model": name,
            "Confusion_matrix" : cm,
            "Precision" : precision,
            "Recall" : recall,
            "F1" : f1,
            "Accuracy" : accuracy,
            "Classification_report" : classification
        })
        
        
result_df = pd.DataFrame(result)
print(result_df)

# cross validation
from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="roc_auc"
)

print("CV Scores:", cv_scores)

print("Mean AUC:", cv_scores.mean())

print("Standard Deviation:", cv_scores.std())

# grid search cv
from sklearn.model_selection import GridSearchCV
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)

print("Best CV AUC:", grid_search.best_score_)

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

y_prob = best_model.predict_proba(X_test)[:, 1]

# error analysis
import pandas as pd

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print(results.head(10))

# wrong prediction
wrong_predictions = results[
    results["Actual"] != results["Predicted"]
]

print(wrong_predictions)

# false positive
false_positive = results[
    (results["Actual"] == 0) &
    (results["Predicted"] == 1)
]

print(false_positive)

# false negative
false_negative = results[
    (results["Actual"] == 1) &
    (results["Predicted"] == 0)
]

print(false_negative)

# count error
print("Total Errors:", len(wrong_predictions))
print("False Positives:", len(false_positive))
print("False Negatives:", len(false_negative))

# save model
import joblib

joblib.dump(
    best_model,
    "random_forest.pkl"
)

print("Model saved successfully!")

# load model
import joblib

loaded_model = joblib.load(
    "random_forest.pkl"
)
print("Model loaded successfully!")

# prediction
y_pred_loaded = loaded_model.predict(X_test)

print(y_pred_loaded[:10])

# verify prediction consistancy
import numpy as np

comparison = np.array_equal(y_pred, y_pred_loaded)

print("Predictions Match:", comparison)

# new dataframe
import pandas as pd

new_applicant = pd.DataFrame({
    'no_of_dependents': [2],
    'education': ['Graduate'],
    'self_employed': ['No'],
    'income_annum': [600000],
    'loan_amount': [1500000],
    'loan_term': [12],
    'cibil_score': [750],
    'residential_assets_value': [5000000],
    'commercial_assets_value': [2000000],
    'luxury_assets_value': [3000000],
    'bank_asset_value': [1000000]
})

new_applicant_encoded = pd.get_dummies(
    new_applicant,
    drop_first=False,
    dtype=int
)

new_applicant_encoded = new_applicant_encoded.reindex(
    columns=X_train.columns,
    fill_value=0
)

print(new_applicant_encoded)
prediction = loaded_model.predict(new_applicant_encoded)

print("Prediction:", prediction)

if prediction[0] == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")