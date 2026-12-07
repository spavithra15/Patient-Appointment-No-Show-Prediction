# Patient Appointment No-Show Prediction
# Domain: Healthcare
# Machine Learning Algorithm: Random Forest

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Create healthcare dataset
data = {
    "Patient_ID": range(1, 21),
    "Age": [25, 40, 35, 60, 22, 50, 30, 45, 55, 28,
            65, 32, 48, 20, 58, 42, 27, 62, 38, 33],
    "Waiting_Days": [1, 5, 2, 10, 0, 7, 3, 12, 4, 1,
                     15, 2, 8, 0, 6, 3, 1, 9, 5, 2],
    "Previous_Visits": [3, 1, 5, 2, 4, 1, 6, 2, 3, 5,
                        1, 4, 2, 6, 3, 2, 5, 1, 4, 3],
    "No_Show": [0, 1, 0, 1, 0, 1, 0, 1, 0, 0,
                1, 0, 1, 0, 1, 0, 0, 1, 0, 0]
}

df = pd.DataFrame(data)

print("Healthcare Dataset:")
print(df)

# 2. Select input features and target
X = df[["Age", "Waiting_Days", "Previous_Visits"]]
y = df["No_Show"]

# 3. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 5. Predict test results and calculate accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# 6. Predict attendance for a new patient
new_patient = pd.DataFrame({
    "Age": [30],
    "Waiting_Days": [12],
    "Previous_Visits": [1]
})

prediction = model.predict(new_patient)

if prediction[0] == 1:
    print("Prediction: Patient May Not Attend")
else:
    print("Prediction: Patient May Attend")

# 7. Add predictions and status to the dataset
df["Prediction"] = model.predict(X)
df["Status"] = df["Prediction"].map({
    0: "Attend",
    1: "No-Show"
})

print("\nFinal Prediction Dataset:")
print(df)

# 8. Save the dataset for Power BI
df.to_csv("patient_noshow.csv", index=False)
print("\nCSV File Created Successfully!")
