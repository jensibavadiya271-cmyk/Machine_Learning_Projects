import pandas as pd

df = pd.read_csv("E:\\MLProject\\Salary_prediction\\Dataset\\salary_prediction_dataset.csv")
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())

print(df.isnull().sum())
print(df.duplicated().sum())

numeric_columns = df.select_dtypes(include="number")
print(numeric_columns.columns)

categorical_columns = df.select_dtypes(include=["object","string"])
print(categorical_columns.columns)

cols = ["Age","Experience_Years","Skills_Score"]

for col in cols:
    df[col] = df[col].fillna(df[col].median())

print(df[cols])
print(df[cols].isnull().sum())

cols = ["Education","Job_Title","City","Company_Size"]

for col in cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print(df[cols])
print(df[cols].isnull().sum())

df = df.drop_duplicates()
print(df.duplicated().sum())

df = df.dropna(subset=["Salary_LPA"])
print(df["Salary_LPA"].isnull().sum())

# check incorrect values
print(df[df["Salary_LPA"] > 80])

# Outlier
Q1 = df["Salary_LPA"].quantile(0.25)
Q3 = df["Salary_LPA"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outlier = df[(df["Salary_LPA"] < lower) | (df["Salary_LPA"] > upper)]

print("Q1 :",Q1)
print("Q3 :",Q3)
print("Lower :",lower)
print("Upper :",upper)
print("IQR :",IQR)
print("Outlier :",outlier)
print(len(outlier))

# EDA
# Experience years
import matplotlib.pyplot as plt
plt.figure(figsize=(8,5))
plt.hist(df["Experience_Years"],bins=10)
plt.xlabel("Experience")
plt.ylabel("number of experience")
plt.title("Distribution of experience")
plt.show()

# experience vs salary
plt.figure(figsize=(8,5))
plt.scatter(df["Experience_Years"],df["Salary_LPA"])
plt.xlabel("Experience")
plt.ylabel("salary")
plt.title("Experience vs salary")
plt.show()

# Education vs salary
plt.figure(figsize=(8,5))
plt.bar(df["Education"],df["Salary_LPA"])
plt.xlabel("Education")
plt.ylabel("salary")
plt.title("Education vs salary")
plt.show()

# jobrole vs salary
plt.figure(figsize=(12,5))
plt.bar(df["Job_Title"],df["Salary_LPA"])
plt.xlabel("Job_Title")
plt.ylabel("salary")
plt.title("Job_Title vs salary")
plt.show()

# salary boxplot
plt.figure(figsize=(8, 5))

plt.boxplot(df["Salary_LPA"])

plt.title("Salary Outlier Detection")
plt.xlabel("Salary (LPA)")
plt.ylabel("Salary_LPA")

plt.grid(axis="x", linestyle="--", alpha=0.5)
plt.show()

# feature enginerring
df["Monthly_Salary"] = df["Salary_LPA"] / 12
print(df)

def experience_level(years):
    if years <= 2:
        return "Fresher"
    elif years <= 5:
        return "Junior"
    elif years <= 10:
        return "Mid"
    else:
        return "Senior"

df["Experience_Level"] = df["Experience_Years"].apply(
    experience_level
)
print(df)

# feature and target
X = df.drop(["Employee_ID","Salary_LPA","Monthly_Salary"],axis=1)
y = df["Salary_LPA"]

# encoding
X = pd.get_dummies(
    X,
    columns = ["Education", "Job_Title", "City",
             "Company_Size", "Experience_Level"],
    drop_first=True,
    dtype=int
)
print(X)

# Train - Test split
from sklearn.model_selection import train_test_split
X_train , X_test , y_train , y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)

# model
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import numpy as np

models = {
    "Linearregression" : LinearRegression(),
    "DecisionTree" : DecisionTreeRegressor(random_state=42),
    "RandomForest" : RandomForestRegressor(random_state=42)
}

result = []

for name,model in models.items():
    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test,y_pred)
    mse = mean_squared_error(y_test,y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test,y_pred)
    
    result.append({
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2
    })
    
result_df = pd.DataFrame(result)
print(result_df)

# salary for new employee
new_employee = pd.DataFrame({
    "Age" : [25],
    "Experience_Years" : [13],
    "Education" : ["Bachelor"],
    "Job_Title" : ["ML Engineer"],
    "City" : ["Surat"],
    "Company_Size" : ["Medium"],
    "Skills_Score" : [85.0]
    
})

new_employee["Experience_Level"] = new_employee[
    "Experience_Years"
].apply(experience_level)

new_employee_encoded = pd.get_dummies(
    new_employee,
    columns=[
        "Education",
        "Job_Title",
        "City",
        "Company_Size",
        "Experience_Level"
    ],
    drop_first=True,
    dtype=int
)

# Match training columns
new_employee_encoded = new_employee_encoded.reindex(
    columns=X_train.columns,
    fill_value=0
)

best_model = models["RandomForest"]

best_model.fit(X_train, y_train)

prediction = best_model.predict(new_employee_encoded)

print("predicted salary :", prediction[0])
