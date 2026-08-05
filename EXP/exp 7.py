# Logistic Regression using a unique dataset

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

# Unique dataset
data = {
    "Age": [18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40],
    "Gym_Visits": [1, 2, 1, 3, 4, 3, 5, 4, 6, 5, 7, 6],
    "Bought_Bottle": [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

# Features and Target
X = df[["Age", "Gym_Visits"]]
y = df["Bought_Bottle"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Create Logistic Regression model
model = LogisticRegression()

# Train the model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Results
print("Predicted Values:", y_pred)
print("Actual Values   :", list(y_test))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy * 100, "%")
