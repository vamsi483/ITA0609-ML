import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# Unique dataset: Study Hours vs Exam Score
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).reshape(-1, 1)
y = np.array([42, 45, 51, 58, 67, 75, 82, 88, 91, 94, 96, 97])

# Linear Regression
linear_model = LinearRegression()
linear_model.fit(X, y)
y_linear = linear_model.predict(X)

# Polynomial Regression
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

poly_model = LinearRegression()
poly_model.fit(X_poly, y)
y_poly = poly_model.predict(X_poly)

# Evaluation
linear_mse = mean_squared_error(y, y_linear)
linear_r2 = r2_score(y, y_linear)

poly_mse = mean_squared_error(y, y_poly)
poly_r2 = r2_score(y, y_poly)

print("LINEAR REGRESSION")
print("Slope:", linear_model.coef_[0])
print("Intercept:", linear_model.intercept_)
print("MSE:", linear_mse)
print("R2 Score:", linear_r2)

print("\nPOLYNOMIAL REGRESSION")
print("MSE:", poly_mse)
print("R2 Score:", poly_r2)

# Smooth curve for polynomial regression
X_test = np.linspace(1, 12, 100).reshape(-1, 1)
X_test_poly = poly.transform(X_test)
y_test_poly = poly_model.predict(X_test_poly)

# Plot
plt.scatter(X, y, label="Actual Data")
plt.plot(X, y_linear, label="Linear Regression")
plt.plot(X_test, y_test_poly, label="Polynomial Regression")

plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Linear vs Polynomial Regression")
plt.legend()
plt.grid(True)
plt.show()
