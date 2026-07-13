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
PROPERTY_AREA_OPTIONS =
