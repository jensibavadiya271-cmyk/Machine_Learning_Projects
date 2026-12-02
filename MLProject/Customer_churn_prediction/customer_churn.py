import pandas as pd

df = pd.read_csv("E:\\MLProject\\Customer_churn_prediction\\Dataset\\customer_churn.csv")
print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df["Churn"].value_counts())

print(df.duplicated().sum())

df["Churn"] = df["Churn"].map({
    "Yes" : 1,
    "No" : 0
})
print(df["Churn"].value_counts())

numeric_columns = df.select_dtypes(include="number")
print(numeric_columns.columns)

categorical_columns = df.select_dtypes(include="str")
print(categorical_columns.columns)

X = df.drop("Churn",axis=1)
y = df["Churn"]

from sklearn.model_selection import train_test_split

X_train , X_test , y_train ,y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

numeric_columns = ["Age","Tenure","MonthlyCharges","SupportCalls"]
categorical_columns = ["Contract","InternetService"]

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder

preprocessor = ColumnTransformer([
    ("num",StandardScaler(),numeric_columns),
    ("cat",OneHotEncoder(handle_unknown="ignore"),categorical_columns)
])

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ("preprocessor",preprocessor),
    ("model",LogisticRegression())
])

pipeline.fit(X_train,y_train)

y_pred = pipeline.predict(X_test)
print(y_pred)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test,y_pred)
print("Accuracy :",accuracy)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print(cm)

from sklearn.metrics import classification_report , roc_auc_score

print(classification_report(y_test, y_pred))

# predict model

y_probability = pipeline.predict_proba(X_test)

print(y_probability)

# thersold
y_pred_05 = (y_probability >= 0.5).astype(int)
print(y_pred_05)

# cross validation
from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    pipeline,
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
    "model__C": [0.01, 0.1, 1, 10, 100]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)

print("Best CV AUC:", grid_search.best_score_)

best_model = grid_search.best_estimator_

from sklearn.metrics import roc_auc_score, classification_report

y_pred = best_model.predict(X_test)

y_probability = best_model.predict_proba(X_test)[:, 1]

print("Test AUC:", roc_auc_score(y_test, y_probability))

print(classification_report(y_test, y_pred))

# error analysis
import pandas as pd

y_pred = best_model.predict(X_test)

results = X_test.copy()

results["Actual_Churn"] = y_test
results["Predicted_Churn"] = y_pred

print(results.head(10))

wrong_predictions = results[
    results["Actual_Churn"] != results["Predicted_Churn"]
]

print(wrong_predictions)

false_negative = results[
    (results["Actual_Churn"] == 1) &
    (results["Predicted_Churn"] == 0)
]

print("False Negatives:")
print(false_negative)

false_positive = results[
    (results["Actual_Churn"] == 0) &
    (results["Predicted_Churn"] == 1)
]

print("False Positives:")
print(false_positive)

classifier = best_model.named_steps["model"]
feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()
coefficients = classifier.coef_[0]
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})
print(importance_df)

import joblib
joblib.dump(
    best_model,
    "Customer_churn_model.pkl"
)
print("model saved successfully")

loaded_model = joblib.load("customer_churn_model.pkl")

print("Model loaded successfully!")

prediction = loaded_model.predict(X_test)
print(prediction[:10])

# new customer prediction
new_customer = pd.DataFrame({
    "Age": [35],
    "Tenure": [8],
    "MonthlyCharges": [90],
    "SupportCalls": [4],
    "Contract": ["Month-to-month"],
    "InternetService": ["Fiber"]
})

prediction = loaded_model.predict(new_customer)

probability = loaded_model.predict_proba(new_customer)

print("Prediction:", prediction[0])
print("Churn Probability:", probability[0][1])