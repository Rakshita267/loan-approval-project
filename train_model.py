"""EDA, model training, evaluation and reporting modules."""
import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             fbeta_score, make_scorer, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import build_preprocessor, load_data
from generate_data import make_data

DATA = "dataset/synthetic_loan_data.csv"

def save(name):
    plt.tight_layout()
    plt.savefig(f"static/plots/{name}.png", dpi=110)
    plt.close()

def explore(df):
    d = df.assign(Result=df.Loan_Status.map({"Y": "Approved", "N": "Rejected"}))
    sns.countplot(data=d, x="Result"); plt.title("Loan approval distribution"); save("distribution")
    sns.boxplot(data=d, x="Result", y="ApplicantIncome"); plt.title("Income vs approval"); save("income")
    for col, name in [("Credit_History", "credit"), ("Education", "education")]:
        sns.countplot(data=d, x=col, hue="Result"); plt.title(f"{col} vs approval"); save(name)
    plt.figure(figsize=(7, 5))
    corr = df.assign(Approved=df.Loan_Status.map({"Y": 1, "N": 0})).corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm"); plt.title("Correlation heatmap"); save("heatmap")

def main():
    for folder in ["dataset", "models", "static/plots"]:
        os.makedirs(folder, exist_ok=True)
    if not os.path.exists(DATA):
        make_data().to_csv(DATA, index=False)
    df, X, y = load_data(DATA)
    explore(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, stratify=y, random_state=42)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42),
        "Naive Bayes": GaussianNB(),
        "SVM": SVC(),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scorer = make_scorer(fbeta_score, beta=.5)  # precision matters more
    results, pipelines = {}, {}
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        cv_score = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scorer).mean()
        pred = pipe.fit(X_train, y_train).predict(X_test)
        results[name] = {
            "cv_f05": cv_score,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "matrix": confusion_matrix(y_test, pred).tolist()}
        pipelines[name] = pipe
        print(f"{name:20s} CV F0.5={cv_score:.3f} test F1={results[name]['f1']:.3f}")
    # Choose using training data only, so the test set stays unseen
    best = max(results, key=lambda n: results[n]["cv_f05"])
    joblib.dump(pipelines[best], "models/model.joblib")
    with open("models/metrics.json", "w") as f:
        json.dump({"best": best, "results": results}, f, indent=2)
    print("Selected:", best)

if __name__ == "__main__":
    main()
