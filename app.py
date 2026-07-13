"""
CreditWise - Loan Approval Predictor
A small Flask app that serves a form, runs the trained Logistic Regression
model, and shows an Approved / Rejected result.
"""

import os
import pandas as pd
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

ARTIFACTS_PATH = os.path.join(os.path.dirname(__file__), "model_artifacts.joblib")
artifacts = joblib.load(ARTIFACTS_PATH)

le_edu = artifacts["le_edu"]
ohe = artifacts["ohe"]
ohe_cols = artifacts["ohe_cols"]
feature_columns = artifacts["feature_columns"]
scaler = artifacts["scaler"]
model = artifacts["model"]

EMPLOYMENT_STATUS_OPTIONS = ["Salaried", "Self-employed", "Contract", "Unemployed"]
MARITAL_STATUS_OPTIONS = ["Married", "Single"]
LOAN_PURPOSE_OPTIONS = ["Personal", "Car", "Business", "Home", "Education"]
PROPERTY_AREA_OPTIONS = ["Urban", "Semiurban", "Rural"]
EDUCATION_LEVEL_OPTIONS = ["Graduate", "Not Graduate"]
GENDER_OPTIONS = ["Male", "Female"]
EMPLOYER_CATEGORY_OPTIONS = ["Private", "Government", "MNC", "Business", "Unemployed"]

FORM_OPTIONS = {
    "Employment_Status": EMPLOYMENT_STATUS_OPTIONS,
    "Marital_Status": MARITAL_STATUS_OPTIONS,
    "Loan_Purpose": LOAN_PURPOSE_OPTIONS,
    "Property_Area": PROPERTY_AREA_OPTIONS,
    "Education_Level": EDUCATION_LEVEL_OPTIONS,
    "Gender": GENDER_OPTIONS,
    "Employer_Category": EMPLOYER_CATEGORY_OPTIONS,
}


def build_features(form):
    """Turn raw form input into the exact feature row the model expects."""
    row = {
        "Applicant_Income": float(form["Applicant_Income"]),
        "Coapplicant_Income": float(form["Coapplicant_Income"]),
        "Employment_Status": form["Employment_Status"],
        "Age": float(form["Age"]),
        "Marital_Status": form["Marital_Status"],
        "Dependents": float(form["Dependents"]),
        "Credit_Score": float(form["Credit_Score"]),
        "Existing_Loans": float(form["Existing_Loans"]),
        "DTI_Ratio": float(form["DTI_Ratio"]),
        "Savings": float(form["Savings"]),
        "Collateral_Value": float(form["Collateral_Value"]),
        "Loan_Amount": float(form["Loan_Amount"]),
        "Loan_Term": float(form["Loan_Term"]),
        "Loan_Purpose": form["Loan_Purpose"],
        "Property_Area": form["Property_Area"],
        "Education_Level": form["Education_Level"],
        "Gender": form["Gender"],
        "Employer_Category": form["Employer_Category"],
    }
    df = pd.DataFrame([row])

    # Label encode education
    df["Education_Level"] = le_edu.transform(df["Education_Level"])

    # One-hot encode
    encoded = ohe.transform(df[ohe_cols])
    encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(ohe_cols), index=df.index)
    df = pd.concat([df.drop(columns=ohe_cols), encoded_df], axis=1)

    # Feature engineering
    df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
    df["Credit_Score_sq"] = df["Credit_Score"] ** 2
    df = df.drop(columns=["Credit_Score", "DTI_Ratio"])

    # Match training column order exactly, filling any that never occurred with 0
    df = df.reindex(columns=feature_columns, fill_value=0)
    return df


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            X = build_features(request.form)
            X_scaled = scaler.transform(X)
            pred = model.predict(X_scaled)[0]
            proba = model.predict_proba(X_scaled)[0][1]
            result = "Approved" if pred == 1 else "Rejected"
            probability = round(proba * 100, 1)
        except Exception as exc:
            error = f"Couldn't process that input: {exc}"

    return render_template(
        "index.html",
        options=FORM_OPTIONS,
        result=result,
        probability=probability,
        error=error,
        form=request.form,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
