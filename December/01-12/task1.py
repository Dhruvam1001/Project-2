import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

data = pd.read_csv("results_task2_30-11.csv")

target = "yearly amount spent"
X = data.select_dtypes(include = "number").drop(columns = [target, "ratings", "Text_Sentiment_Score"], errors = "ignore")
y = data[target]
X = X.dropna(axis=1, how = "all")
valid = y.notna()
X = X.loc[valid]
y = y.loc[valid]

model = make_pipeline(
    SimpleImputer(strategy = "median"),
    SelectKBest(score_func = f_regression, k = min(10, X.shape[1])),
    PolynomialFeatures(degree = 2, interaction_only = True, include_bias = False), LinearRegression())
scores = cross_val_score(model, X, y, cv = 5, scoring = "r2")

print("Cross-validation R2 scores: ", scores)
print("Average R2 score: ", scores.mean())

model.fit(X, y)
predictions = model.predict(X)
data.loc[valid, "Predicted_Spending"] = predictions
data.to_csv("results_task1.csv", index = False)

print("Selected features: ")

selector = model.named_steps["selectkbest"]
print(X.columns[selector.get_support()].tolist())