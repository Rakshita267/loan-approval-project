# Loan Approval Prediction System using Machine Learning

Predicts Approved (1) or Rejected (0) from applicant details.
**The dataset is synthetic. This is not a real bank decision system.**

## Objectives
Demonstrate faster, consistent loan screening and compare five classifiers.

## Technologies
Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Flask, HTML, CSS, JavaScript.

## Method
1. Remove duplicates; split 80:20 (stratified).
2. Impute, encode and scale inside pipelines (no data leakage).
3. Add TotalIncome and EMI_to_Income features (EMI ignores interest).
4. Compare models and select by cross-validated F0.5, which favours precision because approving a risky loan is costly.

## Run
    python -m venv .venv
    .venv\Scripts\activate          (Windows; Linux/Codespaces: source .venv/bin/activate)
    pip install -r requirements.txt
    python train_model.py
    python app.py

Open http://127.0.0.1:5000

## Files
- generate_data.py: synthetic dataset
- data_preprocessing.py: cleaning and features
- train_model.py: charts, training, evaluation
- app.py: web application

## Screenshots
Create a `screenshots` folder, add your images and link them here.

## Testing
Try an empty field, a negative income, a good credit case and a poor credit case.
