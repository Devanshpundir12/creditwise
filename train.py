"""
Trains the CreditWise loan-approval model, replicating the preprocessing
pipeline from the original notebook, and saves everything needed for
inference (imputers, encoders, scaler, feature order, model) to disk.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
)

df = pd.read_csv("loan_approval_data.csv")

# Drop ID column
df = df.drop("Applicant_ID", axis=1)

categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
numerical_cols = df.select_dtypes(include=["number"]).columns.tolist()

# Impute
num_imp = SimpleImputer(strategy="mean")
df[numerical_cols] = num_imp.fit_transform(df[numerical_cols])

cat_imp = SimpleImputer(strategy="most_frequent")
df[categorical_cols] = cat_imp.fit_transform(df[categorical_cols])

# Label encode Education_Level and target
le_edu = LabelEncoder()
df["Education_Level"] = le_edu.fit_transform(df["Education_Level"])

le_target = LabelEncoder()
df["Loan_Approved"] = le_target.fit_transform(df["Loan_Approved"])  # No=0, Yes=1

# One-hot encode remaining categoricals
ohe_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose",
            "Property_Area", "Gender", "Employer_Category"]

ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoded = ohe.fit_transform(df[ohe_cols])
encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(ohe_cols), index=df.index)
df = pd.concat([df.drop(columns=ohe_cols), encoded_df], axis=1)

# Feature engineering (final version used in the notebook)
df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
df["Credit_Score_sq"] = df["Credit_Score"] ** 2

X = df.drop(columns=["Loan_Approved", "Credit_Score", "DTI_Ratio"])
y = df["Loan_Approved"]

feature_columns = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print("Logistic Regression Model")
print("Precision: ", precision_score(y_test, y_pred))
print("Recall: ", recall_score(y_test, y_pred))
print("F1 score: ", f1_score(y_test, y_pred))
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("CM:\n", confusion_matrix(y_test, y_pred))

# Save every artifact needed for inference
artifacts = {
    "num_imp": num_imp,
    "cat_imp": cat_imp,
    "le_edu": le_edu,
    "le_target": le_target,
    "ohe": ohe,
    "ohe_cols": ohe_cols,
    "numerical_cols": numerical_cols,
    "categorical_cols": categorical_cols,
    "feature_columns": feature_columns,
    "scaler": scaler,
    "model": model,
}
joblib.dump(artifacts, "model_artifacts.joblib")
print("\nSaved model_artifacts.joblib")
