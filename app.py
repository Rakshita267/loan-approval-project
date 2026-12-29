"""Data input and prediction modules (Flask)."""
import json
import math
import os
import joblib
import pandas as pd
from flask import Flask, render_template, request

import train_model
from data_preprocessing import FEATURES

if not os.path.exists("models/model.joblib") or not os.path.exists("models/metrics.json"):
    train_model.main()

app = Flask(__name__)
model = joblib.load("models/model.joblib")
with open("models/metrics.json") as f:
    metrics = json.load(f)

CHOICES = {
    "Gender": ["Male", "Female"], "Married": ["Yes", "No"],
    "Dependents": ["0", "1", "2", "3+"], "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["No", "Yes"], "Property_Area": ["Urban", "Semiurban", "Rural"],
    "Credit_History": ["1", "0"],
}
# field: (label, minimum, maximum)
NUMBERS = {
    "ApplicantIncome": ("Applicant monthly income", 1, 1000000),
    "CoapplicantIncome": ("Co-applicant monthly income", 0, 1000000),
    "LoanAmount": ("Loan amount (in thousands)", 1, 10000),
    "Loan_Amount_Term": ("Loan term (months)", 12, 480),
}

def validate(form):
    row, errors = {}, []
    for name, options in CHOICES.items():
        if form.get(name) not in options:
            errors.append(f"Choose a valid value for {name.replace('_', ' ')}.")
        row[name] = form.get(name)
    for name, (label, low, high) in NUMBERS.items():
        try:
            value = float(form.get(name, ""))
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError
            row[name] = value
        except ValueError:
            errors.append(f"{label} must be a number from {low} to {high}.")
    if not errors:
        row["Credit_History"] = float(row["Credit_History"])
    return row, errors

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/apply", methods=["GET", "POST"])
def apply():
    result, errors = None, []
    if request.method == "POST":
        row, errors = validate(request.form)
        if not errors:
            result = int(model.predict(pd.DataFrame([row])[FEATURES])[0])
    return render_template("apply.html", choices=CHOICES, numbers=NUMBERS,
                           values=request.form, result=result, errors=errors)

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", m=metrics)

@app.route("/about")
def about():
    return render_template("about.html")

if __name__ == "__main__":
    app.run()
