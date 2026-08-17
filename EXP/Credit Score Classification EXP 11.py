import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

data = {
    "Age": [22, 25, 29, 35, 40, 45, 50, 52, 28, 33, 38, 48],
    "Income": [25000, 30000, 35000, 50000, 60000, 70000, 80000, 90000,
               40000, 45000, 55000, 75000],
    "Loan": [200000, 180000, 150000, 120000, 100000, 90000, 70000, 60000,
             160000, 140000, 110000, 80000],
    "CreditScore": [550, 580, 600, 650, 680, 720, 760, 800, 620, 640, 690, 740]
}

df = pd.DataFrame(data)

X = df[["Age", "Income", "Loan"]]
y = pd.cut(df["CreditScore"],
           bins=[0, 600, 700, 850],
           labels=["Poor", "Average", "Good"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Predicted Credit Classes:")
print(prediction)
print("Accuracy:", accuracy_score(y_test, prediction))
