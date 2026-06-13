import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
house_data = pd.read_csv('Housing.csv')

# Display first 5 rows
print("First 5 rows of dataset:")
print(house_data.head())

# Shape of dataset
print("\nShape of dataset:")
print(house_data.shape)

# Missing values
print("\nMissing values:")
print(house_data.isnull().sum())

# Features and target
X = house_data.drop('medv', axis=1)
Y = house_data['medv']

# Train-Test Split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=2)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Load Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, Y_train)

print("\nModel trained successfully!")

# Prediction
prediction = model.predict(X_test)

print("\nPredicted values:")
print(prediction)

# Accuracy
score = r2_score(Y_test, prediction)

print("\nR2 Score:", score)

# Plot Actual Price vs Predicted Price
plt.figure(figsize=(6, 6))
plt.scatter(Y_test, prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Price vs Predicted Price")
plt.show()