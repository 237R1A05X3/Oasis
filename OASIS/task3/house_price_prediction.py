import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

file_path = "Housing.csv"
df = pd.read_csv(file_path)

print("✅ Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:\n", df.head())

print("\nMissing Values Before Cleaning:\n", df.isnull().sum())
df = df.dropna()
print("\nMissing Values After Cleaning:\n", df.isnull().sum())

df = pd.get_dummies(df, drop_first=True)

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print("\nFeatures used:", list(X.columns))
print("Target variable:", y.name)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nData Split Done:")
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)

print("\n✅ Model Trained Successfully!")

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Performance:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()

plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred, color='blue')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
plt.show()

residuals = y_test - y_pred
plt.figure(figsize=(8,6))
sns.histplot(residuals, kde=True, color='orange')
plt.title("Residual Distribution")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.show()

sample_results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
}).head(10)

print("\n📌 Sample Predictions:\n", sample_results)
