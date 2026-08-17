import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

data = {
    "Age": [1, 2, 3, 4, 5, 6, 2, 3, 7, 8, 4, 5, 1, 6, 7],
    "Mileage": [10000, 18000, 25000, 32000, 40000, 48000, 15000,
                28000, 55000, 65000, 35000, 42000, 8000, 50000, 60000],
    "Engine": [2.0, 1.8, 1.6, 2.0, 1.5, 1.4, 2.2, 1.8,
               1.6, 1.5, 2.0, 1.7, 2.2, 1.4, 1.6],
    "Horsepower": [150, 140, 120, 160, 110, 100, 180, 145,
                   125, 115, 155, 130, 190, 105, 120],
    "Price": [22000, 20000, 18000, 17500, 15000, 13000, 23000,
              18500, 12000, 10000, 17000, 14500, 25000, 11500, 10500]
}

df = pd.DataFrame(data)

X = df[["Age", "Mileage", "Engine", "Horsepower"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Actual Prices:")
print(y_test.values)

print("\nPredicted Prices:")
print(prediction)

print("\nMAE:", mean_absolute_error(y_test, prediction))
print("R2 Score:", r2_score(y_test, prediction))

new_car = [[2, 20000, 1.8, 145]]
print("\nPredicted Price:", model.predict(new_car)[0])
