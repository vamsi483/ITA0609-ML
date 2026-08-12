import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Unique dataset
data = {
    "Income": ["Low", "Low", "Medium", "Medium", "High", "High", "Medium", "Low"],
    "Distance": ["Near", "Far", "Near", "Far", "Near", "Far", "Near", "Far"],
    "Parking": ["No", "No", "Yes", "Yes", "Yes", "No", "Yes", "No"],
    "Buy_Scooter": ["No", "No", "Yes", "No", "Yes", "Yes", "Yes", "No"]
}

df = pd.DataFrame(data)

# Encode categorical values
le = LabelEncoder()

X = df.iloc[:, :-1].apply(le.fit_transform)
y = LabelEncoder().fit_transform(df["Buy_Scooter"])

# Train ID3 Decision Tree
model = DecisionTreeClassifier(criterion="entropy", random_state=0)
model.fit(X, y)

# New sample
new_sample = pd.DataFrame({
    "Income": ["High"],
    "Distance": ["Near"],
    "Parking": ["Yes"]
})

# Encode new sample using same mappings
X_new = pd.DataFrame({
    "Income": [2],      # High
    "Distance": [1],    # Near
    "Parking": [1]      # Yes
})

prediction = model.predict(X_new)

if prediction[0] == 1:
    print("Prediction: Buy Scooter")
else:
    print("Prediction: Do Not Buy Scooter")
