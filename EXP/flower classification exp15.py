import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

data = {
    'SepalLength': [5.1,4.9,5.0,5.4,5.7,6.3,6.4,6.0,6.7,6.3,5.8,5.7,7.0,6.5,6.9],
    'SepalWidth':  [3.5,3.0,3.4,3.7,4.0,3.3,3.2,3.0,3.1,2.9,2.7,2.8,3.2,3.0,3.1],
    'PetalLength': [1.4,1.4,1.5,1.5,1.2,6.0,5.3,4.8,5.6,5.6,4.1,4.1,4.7,5.2,5.1],
    'PetalWidth':  [0.2,0.2,0.2,0.2,0.2,2.5,2.3,1.8,2.4,1.8,1.0,1.3,1.4,2.0,2.3],
    'Species': [
        'Setosa','Setosa','Setosa','Setosa','Setosa',
        'Virginica','Virginica','Versicolor','Virginica','Virginica',
        'Versicolor','Versicolor','Versicolor','Virginica','Virginica'
    ]
}

df = pd.DataFrame(data)

X = df[['SepalLength','SepalWidth','PetalLength','PetalWidth']]
y = df['Species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predicted:", y_pred)
print("Actual:   ", y_test.values)
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
            xticklabels=model.classes_,
            yticklabels=model.classes_)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Iris - Naive Bayes Confusion Matrix")
plt.show()
