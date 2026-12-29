"""Creates a SYNTHETIC demo dataset. These are not real bank records."""
import numpy as np
import pandas as pd

def make_data(n=800, seed=42):
    r = np.random.default_rng(seed)
    pick = lambda values, p: r.choice(values, n, p=p)
    df = pd.DataFrame({
        "Loan_ID": [f"SYN{i:05d}" for i in range(n)],
        "Gender": pick(["Male", "Female"], [.7, .3]),
        "Married": pick(["Yes", "No"], [.65, .35]),
        "Dependents": pick(["0", "1", "2", "3+"], [.55, .18, .17, .10]),
        "Education": pick(["Graduate", "Not Graduate"], [.75, .25]),
        "Self_Employed": pick(["Yes", "No"], [.15, .85]),
        "ApplicantIncome": r.lognormal(8.45, .5, n).round(),
        "CoapplicantIncome": (r.lognormal(7.6, .5, n) * (r.random(n) > .4)).round(),
        "Loan_Amount_Term": pick([120, 180, 240, 300, 360], [.05, .1, .05, .05, .75]),
        "Credit_History": pick([1.0, 0.0], [.82, .18]),
        "Property_Area": pick(["Urban", "Semiurban", "Rural"], [.33, .38, .29]),
    })
    income = df.ApplicantIncome + df.CoapplicantIncome
    # LoanAmount is in thousands
    df["LoanAmount"] = (income * r.uniform(.01, .045, n)).round().clip(10)
    emi = df.LoanAmount * 1000 / df.Loan_Amount_Term
    score = (-1.2 + 3.0 * df.Credit_History - 7 * (emi / income - .1)
             + .3 * (df.Education == "Graduate") + r.logistic(0, .6, n))
    df["Loan_Status"] = np.where(score > 0, "Y", "N")
    for col in ["Gender", "Self_Employed", "LoanAmount", "Credit_History"]:
        df.loc[r.random(n) < .03, col] = np.nan
    return pd.concat([df, df.sample(10, random_state=seed)], ignore_index=True)

if __name__ == "__main__":
    make_data().to_csv("dataset/synthetic_loan_data.csv", index=False)
    print("Synthetic dataset saved.")
