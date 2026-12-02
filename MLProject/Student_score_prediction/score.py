import pandas as pd

df = pd.read_csv("E:\\MLProject\\Student_score_prediction\\Dataset\\student_score_prediction_messy.csv")

print(df.head())
print(df.tail())
print(df.info())
print(df.describe())

print(df.isnull().sum())
print(df.duplicated())

numeric_columns = df.select_dtypes(include="number")
print(numeric_columns.columns)

categorical_columns = df.select_dtypes(include=["object","string"])
print(categorical_columns.columns)

cols = ["Study_Hours_Per_Day","Attendance_Percent","Previous_Score","Sleep_Hours"]

for col in cols:
    df[col] = df[col].fillna(df[col].median())

print(df[cols])
print(df[cols].isnull().sum())

cols = ["Internet_Access","Extracurricular"]

for col in cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print(df[cols])
print(df[cols].isnull().sum())

df = df.drop_duplicates()
print(df.duplicated().sum())

df = df.dropna(subset=["Final_Score"])
print(df["Final_Score"].isnull().sum())

# check incorrect values

print(df[df["Study_Hours_Per_Day"] > 24])
print(df[df["Attendance_Percent"] > 100])

print(df[df["Previous_Score"] > 100])

print(df[df["Sleep_Hours"] > 24])

print(df[df["Final_Score"] > 100])

numeric_cols = [
    "Study_Hours_Per_Day",
    "Attendance_Percent",
    "Previous_Score",
    "Sleep_Hours",
    "Final_Score"
]

for col in numeric_cols:
    print(col, df[df[col] < 0])

# outliers
Q1 = df["Previous_Score"].quantile(0.25)
Q3 = df["Previous_Score"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df["Previous_Score"] < lower) | (df["Previous_Score"] > upper)]

print("Q1 :",Q1)
print("Q3 :",Q3)
print("Lower :",lower)
print("Upper :",upper)
print("IQR :",IQR)
print("Outliers :",outliers)

# EDA
# study hours
import matplotlib.pyplot as plt
plt.figure(figsize=(8,5))

plt.hist(df["Study_Hours_Per_Day"],bins=10)
plt.xlabel("Study_hours")
plt.ylabel("number of hours")
plt.title("Study hours histogram")
plt.show()

# attandence
import matplotlib.pyplot as plt
plt.figure(figsize=(8,5))

plt.hist(df["Attendance_Percent"], bins=10)
plt.xlabel("Attendance Percentage")
plt.ylabel("Number of Students")
plt.title("Distribution of Student Attendance")
plt.show()

# sleep_hours histogram
plt.figure(figsize=(8,5))

plt.hist(df["Sleep_Hours"], bins=10)
plt.xlabel("sleep_hours")
plt.ylabel("frequency")
plt.title("Distribution of Sleep hours")
plt.show()

# previous_score vs final_score
plt.figure(figsize=(8,5))
plt.scatter(df["Previous_Score"],df["Final_Score"])
plt.xlabel("previous_Score")
plt.ylabel("final_score")
plt.title("previous_score vs final_score")
plt.show()

# Study hours vs score
plt.figure(figsize=(8,5))
plt.scatter(df["Study_Hours_Per_Day"],df["Final_Score"])
plt.xlabel("Score")
plt.ylabel("Study_hours")
plt.title("Score based on Study_hours")
plt.show()

# bar chart
avg_score = df.groupby("Internet_Access")["Final_Score"].mean()
plt.figure(figsize=(8,5))

plt.bar(avg_score.index, avg_score.values)
plt.xlabel("Internet access")
plt.ylabel("final_score")
plt.title("internet_access and final_score")
plt.show()

# feature and target
X = df.drop(["Final_Score","Student_ID","Name"],axis=1)
y = df["Final_Score"]

# encoding
X = pd.get_dummies(
      X,
      columns=['Internet_Access', 'Extracurricular'],
      drop_first=True,
      dtype=int
)
print(df)

# Train - Test split
from sklearn.model_selection import train_test_split
X_train , X_test , y_train , y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)

# algorithm
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import numpy as np

models = {
    "LinearRegression" : LinearRegression(),
    "Randomforest" : RandomForestRegressor(random_state=42),
    "DecisionTree" : DecisionTreeRegressor(random_state=42)
}

result = []

prediction = {}

for name,model in models.items():
    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)

    prediction[name] = y_pred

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

# predict for new student
new_student = pd.DataFrame({
    "Study_Hours_Per_Day" : [5],
    "Attendance_Percent" : [70.5],
    "Previous_Score" : [89],
    "Sleep_Hours" : [7],
    "Internet_Access_Yes" : [1],
    "Extracurricular_Yes" : [0]
})

best_model = models["Randomforest"]

best_model.fit(X_train, y_train)

prediction = best_model.predict(new_student)

print("New student score prediction:", prediction[0])
