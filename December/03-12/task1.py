import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    cohen_kappa_score, matthews_corrcoef, roc_auc_score,
    precision_recall_curve, roc_curve)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline

data = pd.read_csv("results_task1_26-11.csv")

data = data.dropna(subset = ["ratings"]).copy()
threshold = data["ratings"].median()
y = (data["ratings"] >= threshold).astype(int)
X = data.select_dtypes(include = "number").drop(columns = ["ratings", "yearly amount spent"], errors = "ignore")
X["Description_Length"] = data["description"].fillna("").str.len()
X = X.dropna(axis=1, how = "all")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

model = make_pipeline(SimpleImputer(strategy = "median"), StandardScaler(), SMOTE(random_state = 42), LogisticRegression(max_iter = 1000))
model.fit(X_train, y_train)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions))
print("Cohen Kappa:", cohen_kappa_score(y_test, predictions))
print("MCC:", matthews_corrcoef(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, probabilities))

precision, recall, _ = precision_recall_curve(y_test, probabilities)

plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()

fpr, tpr, _ = roc_curve(y_test, probabilities)

plt.plot(fpr, tpr, label = "Logistic Regression")
plt.plot([0, 1], [0, 1], linestyle = "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-AUC Curve")
plt.legend()
plt.show()