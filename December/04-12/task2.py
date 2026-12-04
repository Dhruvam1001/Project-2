import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

data = pd.read_csv("results_task1_26-11.csv")

data = data.dropna(subset = ["ratings"]).copy()
y = (data["ratings"] >= data["ratings"].median()).astype(int)
X = data.select_dtypes(include = "number").drop(columns = ["ratings", "yearly amount spent"], errors = "ignore")
X["Description_Length"] = data["description"].fillna("").str.len()
X = X.dropna(axis=1, how = "all")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

model = make_pipeline(
    SimpleImputer(strategy = "median"),
    GradientBoostingClassifier(n_iter_no_change = 5, validation_fraction = 0.1, tol = 0.001, random_state = 42))

params = {
    "gradientboostingclassifier__learning_rate": [0.01, 0.1, 0.2],
    "gradientboostingclassifier__max_depth": [2, 3, 5],
    "gradientboostingclassifier__subsample": [0.7, 0.9, 1.0]
}
search = GridSearchCV(model, params, cv = 5, scoring = "f1", n_jobs = -1)
search.fit(X_train, y_train)
predictions = search.predict(X_test)

print("Best Parameters:", search.best_params_)
print("Best CV F1 Score:", search.best_score_)
print("Test Accuracy:", accuracy_score(y_test, predictions))
print("Test F1 Score:", f1_score(y_test, predictions))
print("Early Stopping Iterations:", search.best_estimator_.named_steps["gradientboostingclassifier"].n_estimators_)