"""Data processing and feature engineering modules."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CATEGORICAL = ["Gender", "Married", "Dependents", "Education",
               "Self_Employed", "Property_Area"]
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
           "Loan_Amount_Term", "Credit_History"]
FEATURES = CATEGORICAL + NUMERIC

def load_data(path="dataset/synthetic_loan_data.csv"):
    df = pd.read_csv(path, dtype={"Dependents": str})
    df = df.drop_duplicates().dropna(subset=["Loan_Status"])
    X = df[FEATURES]
    y = df["Loan_Status"].map({"Y": 1, "N": 0})
    return df, X, y

def add_features(X):
    X = X.copy()
    X["TotalIncome"] = X.ApplicantIncome + X.CoapplicantIncome
    X["EMI_to_Income"] = (X.LoanAmount * 1000 / X.Loan_Amount_Term) / X.TotalIncome
    return X.replace([np.inf, -np.inf], np.nan)

def build_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore",
                                                     sparse_output=False))])
    columns = ColumnTransformer([
        ("num", numeric, NUMERIC + ["TotalIncome", "EMI_to_Income"]),
        ("cat", categorical, CATEGORICAL)])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("columns", columns)])
