import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

data = pd.read_csv("results_task1_26-11.csv")

data = data.dropna(subset = ["ratings"]).copy()
y = (data["ratings"] >= data["ratings"].median()).astype(int)
X = data.select_dtypes(include = "number").drop(columns = ["ratings", "yearly amount spent"], errors = "ignore")
X = X.dropna(axis=1, how = "all")

if X.shape[1] < 2:
    raise ValueError("At least two numeric features are required.")

X = X.iloc[:, :2]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

pipeline = make_pipeline(SimpleImputer(strategy = "median"), StandardScaler(), SVC())
params = {
    "svc__kernel": ["linear", "poly", "rbf"],
    "svc__C": [0.1, 1, 10],
    "svc__gamma": ["scale", "auto"],
    "svc__degree": [2, 3]
}
search = GridSearchCV(pipeline, params, cv = 5, scoring = "f1", n_jobs = -1)
search.fit(X_train, y_train)
model = search.best_estimator_
predictions = model.predict(X_test)

print("Best Parameters:", search.best_params_)
print("Accuracy:", accuracy_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions))

for kernel in ["linear", "poly", "rbf"]:
    print("\nKernel:", kernel)
    print("Best CV F1:", max(search.cv_results_["mean_test_score"][i]
        for i, p in enumerate(search.cv_results_["params"])
        if p["svc__kernel"] == kernel))

imputer = model.named_steps["simpleimputer"]
scaler = model.named_steps["standardscaler"]
X_scaled = scaler.transform(imputer.transform(X))
x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
grid = np.c_[xx.ravel(), yy.ravel()]
Z = model.named_steps["svc"].predict(grid).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha = 0.3)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c = y, edgecolors = "black")
plt.title("SVM Decision Boundary - " + search.best_params_["svc__kernel"])
plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.show()