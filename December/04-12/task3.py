import pandas as pd
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from skopt import BayesSearchCV
from skopt.space import Integer, Real
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

data = pd.read_csv("results_task1_26-11.csv")

data = data.dropna(subset = ["ratings"]).copy()
y = (data["ratings"] >= data["ratings"].median()).astype(int)
X = data.select_dtypes(include = "number").drop(columns = ["ratings", "yearly amount spent"], errors = "ignore")
X["Description_Length"] = data["description"].fillna("").str.len()
X = X.dropna(axis=1, how = "all")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

model = make_pipeline(SimpleImputer(strategy = "median"), XGBClassifier(eval_metric = "logloss", random_state = 42))
search = BayesSearchCV(model,
    {
        "xgbclassifier__n_estimators": Integer(50, 200),
        "xgbclassifier__max_depth": Integer(2, 8),
        "xgbclassifier__learning_rate": Real(0.01, 0.3),
        "xgbclassifier__subsample": Real(0.6, 1.0)
    }, n_iter = 10, cv = 5, scoring = "f1", random_state = 42, n_jobs = -1)
search.fit(X_train, y_train)
best_model = search.best_estimator_
predictions = best_model.predict(X_test)

print("Best Parameters:", search.best_params_)
print("Accuracy:", accuracy_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions))

X_sample = pd.DataFrame(best_model.named_steps["simpleimputer"].transform(X_test.iloc[:100]), columns = X.columns)
xgb = best_model.named_steps["xgbclassifier"]
explainer = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_sample)

shap.summary_plot(shap_values, X_sample, show = False)
plt.show()

interaction_values = explainer.shap_interaction_values(X_sample)

if isinstance(interaction_values, list):
    interaction_values = interaction_values[1]

if len(interaction_values.shape) == 4:
    interaction_values = interaction_values[:, :, :, 1]

shap.summary_plot(interaction_values, X_sample, max_display = 10, show = False)
plt.show()