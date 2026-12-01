import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, KFold

data = pd.read_csv("results_task1.csv")

target = "yearly amount spent"
X = data.select_dtypes(include = "number").drop(columns = [target, "ratings", "Text_Sentiment_Score", "Predicted_Spending"], errors = "ignore")
y = data[target]
valid = y.notna()
X = X.loc[valid]
y = y.loc[valid]
X = X.dropna(axis=1, how = "all")
X = SimpleImputer(strategy = "median").fit_transform(X)
X = StandardScaler().fit_transform(X)

alphas = [0.01, 0.1, 1, 10, 100]
cv = KFold(n_splits = 5, shuffle = True, random_state = 42)

for name, model in [("Lasso", Lasso(max_iter = 10000)), ("Ridge", Ridge())]:
    search = GridSearchCV(model, {"alpha": alphas}, cv = cv, scoring = "r2")
    search.fit(X, y)

    print(name)
    print("Best Alpha: ", search.best_params_["alpha"])
    print("Best R2: ", search.best_score_)

    coefficients = search.best_estimator_.coef_

    plt.figure()
    plt.bar(range(len(coefficients)), coefficients)
    plt.title(name + " Coefficient Distribution")
    plt.xlabel("Features")
    plt.ylabel("Coefficient Value")
    plt.show()

    print("Zero Coefficients: ", np.sum(coefficients == 0))