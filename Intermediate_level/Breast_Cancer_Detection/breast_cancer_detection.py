from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
cancer_data = load_breast_cancer()

# Features and target
X = cancer_data.data
Y = cancer_data.target

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=2)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Create model
model = LogisticRegression(max_iter=10000)

# Train model
model.fit(X_train, Y_train)

print("\nModel trained successfully!")

# Prediction
prediction = model.predict(X_test)

# Accuracy
score = accuracy_score(Y_test, prediction)

print("\nAccuracy:", score * 100, "%")