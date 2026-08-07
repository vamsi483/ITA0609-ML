import pandas as pd
from sklearn.linear_model import LinearRegression

# Unique dataset
data = {
    "Units_Consumed": [120, 150, 180, 210, 240, 270, 300, 330],
    "Electricity_Bill": [720, 900, 1080, 1260, 1440, 1620, 1800, 1980]
}

df = pd.DataFrame(data)

# Features (X) and Target (y)
X = df[["Units_Consumed"]]
y = df["Electricity_Bill"]

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Display equation
print("Slope (Coefficient):", model.coef_[0])
print("Intercept:", model.intercept_)

# Predict electricity bill for 250 units
units = 250
prediction = model.predict([[units]])

print(f"\nPredicted Electricity Bill for {units} units: ₹{prediction[0]:.2f}")
