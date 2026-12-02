import pandas as pd

df = pd.read_csv("E:\\MLProject\\Customer_segmentation\\Dataset\\Mall_Customers.csv")
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.info())
print(df.describe())
print(df.nunique())

df.columns = df.columns.str.strip()

numeric_columns = df.select_dtypes(include="number")
print(numeric_columns.columns)

categorical_columns = df.select_dtypes(include=["object","string"])
print(categorical_columns.columns)

print(df.isnull().sum())
print(df.duplicated().sum())

# # EDA
# # Age
# import matplotlib.pyplot as plt
# plt.figure(figsize=(8,5))
# plt.hist(df["Age"],bins=5)
# plt.xlabel("Age")
# plt.ylabel("Number of customer")
# plt.title("Age distribution")
# plt.show()

# # Gender
# import seaborn as sns
# plt.figure(figsize=(8,5))
# sns.countplot(y="Gender",data=df)
# plt.xlabel("Number of customer")
# plt.ylabel("gender")
# plt.title("Gender distribution")
# plt.show()

# # income
# plt.figure(figsize=(8,5))
# plt.hist(df["Annual Income (k$)"],bins=5)
# plt.xlabel("Income")
# plt.ylabel("Customer")
# plt.title("Income distribution")
# plt.show()

# # spending score
# plt.figure(figsize=(8,5))
# plt.hist(df["Spending Score (1-100)"],bins=5)
# plt.xlabel("score")
# plt.ylabel("Customer")
# plt.title("score distribution")
# plt.show()

# # average age
# import seaborn as sns
# import matplotlib.pyplot as plt

# average_age = df['Age'].mean()

# sns.histplot(data=df, x='Age', bins=15)

# plt.axvline(
#     average_age,
#     color='red',
#     linestyle='--',
#     label=f'Average Age: {average_age:.2f}'
# )

# plt.title("Age Distribution")
# plt.xlabel("Age")
# plt.ylabel("Count")
# plt.legend()
# plt.show()

# # average annual income
# import seaborn as sns
# import matplotlib.pyplot as plt

# average_age = df['Annual Income (k$)'].mean()

# sns.histplot(data=df, x="Annual Income (k$)", bins=15)

# plt.axvline(
#     average_age,
#     color='red',
#     linestyle='--',
#     label=f'Average income: {average_age:.2f}'
# )

# plt.title("income Distribution")
# plt.xlabel("income")
# plt.ylabel("Count")
# plt.legend()
# plt.show()

# # gender vs spending score
# sns.countplot(data=df, x='Gender')
# plt.title('Gender vs Spending Score')
# plt.show()

# # Income vs score
# plt.figure(figsize=(8,5))
# plt.scatter(df["Annual Income (k$)"],df["Spending Score (1-100)"])
# plt.xlabel("Annual Income")
# plt.ylabel("Spending Score")
# plt.title("Income vs score")
# plt.show()

# feature selection

X = df.drop(columns=["CustomerID","Gender","Age"])
print(X.columns)
print("Shape of X :",X.shape)

# scalling
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

X = df.drop(columns=["CustomerID","Gender","Age"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# elbow method
inerties = []

for k in range(1,11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    model.fit(X_scaled)
    inerties.append(model.inertia_)

# plt.plot(range(1,11),inerties,marker="o")
# plt.xlabel("Number of cluster")
# plt.ylabel("intertia")
# plt.title("Elbow method")
# plt.show()

# k-means
k_mean = KMeans(
     n_clusters=4,
    random_state=42,
    n_init=10
)
cluster = k_mean.fit_predict(X_scaled)

df["Cluster"] = cluster
print(df.head(5))

# silhouette score
score = silhouette_score(X_scaled,cluster)
print("Sihlouette score :",score)

centroids = k_mean.cluster_centers_

# plt.figure(figsize=(8,6))

# plt.scatter(
#     X_scaled[:,0],
#     X_scaled[:,1],
#     c = cluster,
#     s=100
# )
# plt.xlabel("Annual Income")
# plt.ylabel("Spending Score")
# plt.show()

# cluster analysis
cluster_summary = df.groupby("Cluster")[
    ["Annual Income (k$)", "Spending Score (1-100)"]
].mean()

print("Cluster summray :",cluster_summary)

cluster_name = {
     0: "Low Income - Low Spending",
    1: "High Income - Low Spending",
    2: "Middle Income - Moderate Spending",
    3: "High Income - High Spending"   
}

df["customer_segment"] = df["Cluster"].map(cluster_name)
print(df.head(5))

# PCA
pca = PCA(n_components=2)

x_pca = pca.fit_transform(X_scaled)

print("Original Shape :",X.shape)
print("PCA shape :",x_pca.shape)

# # scatter plot
# plt.scatter(x_pca[:, 0], x_pca[:, 1],
#               c=k_mean.labels_,
#               cmap="viridis")

# plt.xlabel("PC1")
# plt.ylabel("PC2")
# plt.title("PCA Visualization")
# plt.colorbar(label="Cluster")
# plt.show()

print(pca.explained_variance_ratio_)

# interpretation
df["Cluster"] = k_mean.labels_
print(df.head())

cluster_summary = df.groupby("Cluster").agg({
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "CustomerID": "count"
})

cluster_summary.rename(
    columns={"CustomerID": "Customer_Count"},
    inplace=True
)

print(cluster_summary)
cluster_name = {
        0 : "Budget customer",
        1 : "Careful spenders",
        2 : "Enthusiastic Shoppers",
        3 : "Premium Customers"
}
df["customer_segment"] = df["Cluster"].map(cluster_name)
print(df.head(5))

# save the model
import joblib

joblib.dump(
       model,
       "Kmeans_model.pkl"
)
print("Model saved successfully")

# load model
loaded_model = joblib.load("kmeans_model.pkl")
print("Model loaded successfully")

# new customer data
new_customers = pd.DataFrame({
    'Annual_Income': [15, 25, 45, 60, 80, 95, 110, 120],
    'Spending_Score': [20, 85, 45, 90, 15, 75, 30, 95]
})

new_customer_scaled = scaler.fit_transform(new_customers)
prediction = k_mean.predict(new_customer_scaled)
print(prediction)
