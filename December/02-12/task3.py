import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import make_pipeline

data = pd.read_csv("results_task1_26-11.csv")

data = data.dropna(subset = ["ratings"]).copy()
threshold = data["ratings"].median()
data["Recommended"] = (data["ratings"] >= threshold).astype(int)

X = data.select_dtypes(include = "number").drop(
    columns = [
        "ratings", "Recommended", "yearly amount spent",
        "Predicted_Spending", "Error", "Absolute_Error",
        "Lower_Interval", "Upper_Interval"], errors = "ignore")
X["Rating_Category"] = data["ratings"].apply(lambda x: 1 if x >= threshold else 0)
X["Description_Length"] = data["description"].fillna("").str.len()
y = data["Recommended"]
X = X.dropna(axis=1, how = "all")
X = SimpleImputer(strategy = "median").fit_transform(X)
X = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)
X_train, y_train = SMOTE(random_state = 42).fit_resample(X_train, y_train)

model = LogisticRegression(l1_ratio=1.0, solver = "liblinear", C = 1)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))
print("Model Coefficients:")
print(model.coef_)