import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

data = pd.read_csv("results_task1_26-11.csv")

data = data.dropna(subset = ["ratings"]).copy()
y = (data["ratings"] >= data["ratings"].median()).astype(int)
X = data.select_dtypes(include = "number").drop(columns = ["ratings", "yearly amount spent"], errors = "ignore")
X["Description_Length"] = data["description"].fillna("").str.len()
X = X.dropna(axis=1, how = "all")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

imputer = SimpleImputer(strategy = "median")
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns = X.columns)
X_test = pd.DataFrame(imputer.transform(X_test), columns = X.columns)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter = 1000))
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

rf = RandomizedSearchCV(RandomForestClassifier(random_state = 42),
    {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5, 10]
    }, n_iter = 10, cv = 5, scoring = "f1", random_state = 42, n_jobs = -1)

rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("Logistic Regression")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print("F1 Score:", f1_score(y_test, lr_pred))
print("\nRandom Forest")
print("Best Parameters:", rf.best_params_)
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("F1 Score:", f1_score(y_test, rf_pred))

importance = pd.Series(rf.best_estimator_.feature_importances_, index = X.columns).sort_values(ascending = False)

print("\nFeature Importance:")
print(importance)

explainer = shap.TreeExplainer(rf.best_estimator_)
shap_values = explainer.shap_values(X_test.iloc[:100])

if isinstance(shap_values, list):
    shap_values = shap_values[1]
elif len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]
    
shap.summary_plot(shap_values, X_test.iloc[:100])
plt.show()