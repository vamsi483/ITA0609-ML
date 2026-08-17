import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

data = {
    "Area": [850, 1000, 1200, 1400, 1600, 1800, 2000, 2200,
             1100, 1300, 1500, 1700, 1900, 2100, 2300],
    "Bedrooms": [2, 2, 3, 3, 3, 4, 4, 5, 2, 3, 3, 4, 4, 5, 5],
    "Bathrooms": [1, 2, 2, 2, 3, 3, 3, 4, 2, 2, 3, 3, 3, 4, 4],
    "Age": [20, 18, 15, 12, 10, 8, 5, 3, 16, 14, 11, 9, 7, 4, 2],
    "Price": [45, 52, 65, 75, 88, 105, 125, 150, 58, 70,
              82, 98, 115, 138, 160]
}

df = pd.DataFrame(data)

X = df[["Area", "Bedrooms", "Bathrooms", "Age"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Actual Prices:")
print(y_test.values)

print("\nPredicted Prices:")
print(prediction)

print("\nMAE:", mean_absolute_error(y_test, prediction))
print("R2 Score:", r2_score(y_test, prediction))

new_house = [[1500, 3, 2, 8]]
print("\nPredicted House Price:", model.predict(new_house)[0], "Lakhs")
