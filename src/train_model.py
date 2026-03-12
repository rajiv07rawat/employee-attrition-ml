import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


def train_models(df):

    df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    X = df.drop("Attrition", axis=1)
    y = df["Attrition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(),
        "XGBoost": XGBClassifier()
    }

    trained_rf = None

    for name, model in models.items():

        print("\nTraining:", name)

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        print("Accuracy:", accuracy_score(y_test, preds))
        print(classification_report(y_test, preds))

        if name == "Random Forest":
            trained_rf = model

    # Feature Importance
    print("\nTop Features Driving Attrition:")

    importances = trained_rf.feature_importances_

    feat_imp = pd.Series(importances, index=X.columns)
    feat_imp = feat_imp.sort_values(ascending=False)

    print(feat_imp.head(10))
    
    joblib.dump(trained_rf, "models/attrition_model.pkl")
    joblib.dump(X.columns.tolist(), "models/model_features.pkl")

    print("\nModel saved to models/attrition_model.pkl")
    print("Feature list saved to models/model_features.pkl")