import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
car_data = pd.read_csv('car_data.csv')

# Display first 5 rows
print(car_data.head())
# Dataset shape
print("Shape of dataset:", car_data.shape)

# Dataset information
print(car_data.info())

# Statistical summary
print(car_data.describe())

# Missing values
print(car_data.isnull().sum())
# Encoding categorical columns
car_data.replace({'Fuel_Type':{'Petrol':0,'Diesel':1,'CNG':2}}, inplace=True)

car_data.replace({'Seller_Type':{'Dealer':0,'Individual':1}}, inplace=True)

car_data.replace({'Transmission':{'Manual':0,'Automatic':1}}, inplace=True)

print(car_data.head())
# Splitting data into X and Y

X = car_data.drop(['Car_Name', 'Selling_Price'], axis=1)
Y = car_data['Selling_Price']

print(X.head())
print(Y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.1, random_state=2)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
from sklearn.ensemble import RandomForestRegressor

# Loading the model
model = RandomForestRegressor()

# Training the model
model.fit(X_train, Y_train)

print("Model trained successfully!")
# Prediction on test data
prediction = model.predict(X_test)

print(prediction)
from sklearn.metrics import r2_score

score = r2_score(Y_test, prediction)

print("R2 Score:", score)
# Plotting Actual Price vs Predicted Price

plt.figure(figsize=(6,6))
plt.scatter(Y_test, prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Price vs Predicted Price")
plt.show()