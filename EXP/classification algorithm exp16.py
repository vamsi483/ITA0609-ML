import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

data = {
    'StudyHours': [1,2,3,4,5,6,7,8,2,3,4,5,6,7,8,1,3,5,7,9],
    'Attendance': [55,60,65,70,75,80,85,90,58,68,72,78,83,88,95,50,64,76,91,96],
    'Assignments': [2,3,4,5,6,7,8,9,3,4,5,6,7,8,10,1,4,6,9,10],
    'PreviousScore': [45,50,55,60,65,70,75,80,48,56,62,68,73,78,85,40,52,67,82,90],
    'Result': [
        0,0,0,0,1,1,1,1,0,0,
        1,1,1,1,1,0,0,1,1,1
    ]
}

df = pd.DataFrame(data)

X = df.drop('Result', axis=1)
y = df['Result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(),
    'KNN': KNeighborsClassifier(n_neighbors=3),
    'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='linear'),
    'Naive Bayes': GaussianNB()
}

results = {}

for name, model in models.items():

    if name in ['Logistic Regression', 'KNN', 'SVM']:
        model.fit(X_train_scaled, y_train)
        prediction = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)
    results[name] = accuracy

print("Classification Algorithm Performance:\n")

for name, accuracy in results.items():
    print(name, ":", round(accuracy * 100, 2), "%")

plt.figure(figsize=(10, 5))
plt.bar(results.keys(), results.values())

plt.ylabel("Accuracy")
plt.xlabel("Classification Algorithm")
plt.title("Comparison of Classification Algorithms")
plt.xticks(rotation=30)
plt.ylim(0, 1.1)
plt.show()
