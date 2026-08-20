import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix

iris = load_iris()

X = iris.data
y = iris.target

df = pd.DataFrame(
    X,
    columns=[
        'SepalLength',
        'SepalWidth',
        'PetalLength',
        'PetalWidth'
    ]
)

df['Target'] = y

# Setosa = 0, Other flowers = 1
df['Target'] = df['Target'].apply(
    lambda x: 0 if x == 0 else 1
)

X = df.drop('Target', axis=1)
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Perceptron(
    max_iter=1000,
    eta0=0.1,
    random_state=42
)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Actual:", y_test.values)
print("Predicted:", prediction)
print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, prediction))

plt.scatter(
    X_test[:, 2],
    X_test[:, 3],
    c=prediction
)

plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Perceptron Iris Classification")

plt.show()
