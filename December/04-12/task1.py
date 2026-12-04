import pandas as pd
import numpy as np
from sklearn.model_selection import (StratifiedKFold, LeaveOneOut, cross_val_score)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("results_task1_26-11.csv")

data = data.dropna(subset = ["ratings"]).copy()
y = (data["ratings"] >= data["ratings"].median()).astype(int)
X = data.select_dtypes(include = "number").drop(columns = ["ratings", "yearly amount spent"], errors = "ignore")
X["Description_Length"] = data["description"].fillna("").str.len()
X = X.dropna(axis=1, how = "all")

model = make_pipeline(SimpleImputer(strategy = "median"), StandardScaler(), LogisticRegression(max_iter = 1000))
skf = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)
scores = cross_val_score(model, X, y, cv = skf, scoring = "accuracy")

print("Stratified K-Fold Scores:", scores)
print("Average Accuracy:", scores.mean())
print("Standard Deviation:", scores.std())

if len(data) <= 100:
    loo = LeaveOneOut()
    loo_scores = cross_val_score(model, X, y, cv = loo, scoring = "accuracy")

    print("\nLOOCV Accuracy:", loo_scores.mean())
else:
    print("\nLOOCV skipped: Dataset is too large for practical execution.")

print("\nPerformance Stability:")
print("Minimum Accuracy:", scores.min())
print("Maximum Accuracy:", scores.max())
print("Accuracy Variation:", scores.max() - scores.min())