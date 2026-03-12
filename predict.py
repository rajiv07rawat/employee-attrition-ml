import joblib
import pandas as pd

print("Loading trained model...")

model = joblib.load("models/attrition_model.pkl")
features = joblib.load("models/model_features.pkl")

# example employee
sample_employee = {
    "Age": 35,
    "DailyRate": 800,
    "DistanceFromHome": 10,
    "MonthlyIncome": 5000,
    "TotalWorkingYears": 10,
    "YearsAtCompany": 5,
    "OverTime": 1
}

df = pd.DataFrame([sample_employee])

# ensure all training features exist
for col in features:
    if col not in df.columns:
        df[col] = 0

df = df[features]

prediction = model.predict(df)

if prediction[0] == 1:
    print("Employee likely to leave (Attrition Risk)")
else:
    print("Employee likely to stay")