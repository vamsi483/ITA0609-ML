import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X = np.array([
    [2, 60, 45],
    [3, 65, 50],
    [4, 70, 55],
    [5, 75, 60],
    [6, 80, 65],
    [7, 85, 70],
    [8, 90, 75],
    [9, 92, 80],
    [1, 50, 40],
    [3, 55, 48],
    [5, 68, 58],
    [7, 78, 72],
    [8, 88, 82],
    [4, 62, 52],
    [6, 74, 68]
])

y = np.array([
    0, 0, 0, 1, 1,
    1, 1, 1, 0, 0,
    1, 1, 1, 0, 1
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = MLPClassifier(
    hidden_layer_sizes=(5,),
    activation='relu',
    solver='adam',
    max_iter=2000,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Actual:", y_test)
print("Predicted:", y_pred)
print("Accuracy:", accuracy)

new_student = [[6, 82, 70]]
new_student = scaler.transform(new_student)

prediction = model.predict(new_student)

print("New Student Prediction:",
      "Pass" if prediction[0] == 1 else "Fail")
