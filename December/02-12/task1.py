import pandas as pd
from scipy.stats import randint
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from skopt import BayesSearchCV
from skopt.space import Integer, Categorical

data = pd.read_csv("results_task1_01-12.csv")

target = "yearly amount spent"
X = data.select_dtypes(include = "number").drop(columns = [target, "ratings", "Text_Sentiment_Score", "Predicted_Spending"], errors = "ignore")
y = data[target]
valid = y.notna()
X = X.loc[valid].dropna(axis=1, how = "all")
y = y.loc[valid]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

pipeline = make_pipeline(SimpleImputer(strategy = "median"), RandomForestRegressor(random_state = 42))
grid = GridSearchCV(
    pipeline,
    {
        "randomforestregressor__n_estimators": [100, 200],
        "randomforestregressor__max_depth": [10, 20, None]
    }, cv = 5, scoring = "r2", n_jobs = -1)
random = RandomizedSearchCV(
    pipeline,
    {
        "randomforestregressor__n_estimators": randint(100, 301),
        "randomforestregressor__max_depth": [10, 20, 30, None],
        "randomforestregressor__min_samples_split": randint(2, 10)
    }, n_iter = 10, cv = 5, scoring = "r2", random_state = 42, n_jobs = -1)
bayes = BayesSearchCV(
    pipeline,
    {
        "randomforestregressor__n_estimators": Integer(100, 300),
        "randomforestregressor__max_depth": Categorical([10, 20, 30, None]),
        "randomforestregressor__min_samples_split": Integer(2, 10)
    }, n_iter = 10, cv = 5, scoring = "r2", random_state = 42, n_jobs = -1)
searches = {"GridSearch": grid, "RandomizedSearch": random, "Bayesian": bayes}
best_score = -float("inf")
best_model = None

for name, search in searches.items():
    search.fit(X_train, y_train)

    print(name)
    print("Best CV R2:", search.best_score_)
    print("Best Parameters:", search.best_params_)

    if search.best_score_ > best_score:
        best_score = search.best_score_
        best_model = search.best_estimator_

predictions = best_model.predict(X_test)

print("Final Test R2: ", r2_score(y_test, predictions))

data.loc[X_test.index, "Predicted_Spending"] = predictions
data.to_csv("results_task1.csv", index = False)