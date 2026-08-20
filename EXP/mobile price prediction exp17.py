import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

data = {
    'RAM_GB': [4,6,8,8,12,12,16,4,6,8,12,16,8,12,16,6,8,12,16,4],
    'Storage_GB': [64,128,128,256,256,512,512,64,128,256,256,512,128,256,512,128,256,256,512,64],
    'Battery_mAh': [5000,5000,4500,5000,5000,5500,5000,6000,5000,4500,5100,5200,5000,4800,5000,4500,5000,5200,5500,5000],
    'Camera_MP': [12,48,50,64,50,108,200,16,48,50,64,108,50,64,200,48,50,108,200,12],
    'RefreshRate': [60,90,120,120,120,144,144,60,90,120,120,144,120,120,144,90,120,144,144,60],
    'FiveG': [0,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,0],
    'Price': [12000,16000,19000,22000,28000,42000,60000,11000,17000,24000,
              30000,48000,26000,33000,65000,18000,25000,45000,70000,13000]
}

df = pd.DataFrame(data)

X = df.drop('Price', axis=1)
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("Actual Prices:")
print(y_test.values)

print("\nPredicted Prices:")
print(prediction.round(2))

print("\nMean Absolute Error:",
      round(mean_absolute_error(y_test, prediction), 2))

print("R2 Score:",
      round(r2_score(y_test, prediction), 2))

plt.scatter(y_test, prediction)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Mobile Price Prediction")

plt.show()
