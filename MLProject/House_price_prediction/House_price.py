import pandas as pd

df = pd.read_csv("E:\\MLProject\\House_price_prediction\\Dataset\\basic_house_price_dataset.csv")

print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
print(df.describe())

missing = df.isnull().sum()
print("Missing values:")
print(missing[missing>0])


numeric_cols = df.select_dtypes(include=["int64","float64"]).columns

print("Number of numerical columns:", len(numeric_cols))
print(numeric_cols)

categorical_cols = df.select_dtypes(include=["object"]).columns

print("Number of categorical columns:", len(categorical_cols))
print(categorical_cols)

# Area distribution
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.hist(df["Area_sqft"],bins=10)
plt.xlabel("Area (sqft)")
plt.ylabel("Number of houses")
plt.title("House area distribution")
plt.show()

# price distribution
plt.figure(figsize=(8, 5))

plt.hist(df['Price_INR'], bins=10)

plt.xlabel('Price (INR)')
plt.ylabel('Number of Houses')
plt.title('House Price Distribution')

plt.show()

# area vs price
plt.figure(figsize=(8, 5))

plt.scatter(df['Area_sqft'], df['Price_INR'])

plt.xlabel('Area (sqft)')
plt.ylabel('Price (INR)')
plt.title('Area vs House Price')

plt.show()

# price boxplot
plt.figure(figsize=(8, 5))

plt.boxplot(df['Price_INR'])

plt.title('House Price Outlier Detection')
plt.ylabel('Price (INR)')

plt.show()

# Feature and target
X = df.drop("Price_INR",axis=1)
y = df["Price_INR"]

# train - test split
from sklearn.model_selection import train_test_split

X_train ,X_test ,  y_train , y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)

# linear model
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train,y_train)

y_pred = model.predict(X_test)

# model evalution
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import numpy as np

mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test,y_pred)

print("MAE :",mae)
print("MSE :",mse)
print("RMSE :",rmse)
print("R2 :",r2)

# new price prediction
new_house = pd.DataFrame({
    "Area_sqft" : [2000],
    "Bedrooms" : [4],
    "Bathrooms" : [3],
    "House_Age" : [11],
    "Parking" : [1]
})

prediction = model.predict(new_house)
print("Predicted House price :",prediction[0])