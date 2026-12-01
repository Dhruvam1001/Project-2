import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_validate

data = pd.read_csv("results_task1.csv")

target = "yearly amount spent"
X = data.select_dtypes(include = "number").drop(columns = [target, "ratings", "Text_Sentiment_Score", "Predicted_Spending"], errors = "ignore")
y = data[target]
valid = y.notna()
X = X.loc[valid]
y = y.loc[valid]
X = X.dropna(axis=1, how = "all")

model = make_pipeline(
    SimpleImputer(strategy = "median"),
    SelectKBest(f_regression, k = min(10, X.shape[1])),
    PolynomialFeatures(degree = 2, interaction_only = True, include_bias = False), 
    LinearRegression())
cv = KFold(n_splits = 5, shuffle = True, random_state = 42)
scores = cross_validate(model, X, y, cv = cv, scoring = ["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])

print("RMSE: ", -scores["test_neg_root_mean_squared_error"].mean())
print("MAE: ", -scores["test_neg_mean_absolute_error"].mean())
print("R2: ", scores["test_r2"].mean())

model.fit(X, y)
predictions = model.predict(X)
residuals = y - predictions

plt.scatter(predictions, residuals)
plt.axhline(0, color = "red")
plt.xlabel("Predicted Spending")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

plt.scatter(predictions, np.abs(residuals))
plt.xlabel("Predicted Spending")
plt.ylabel("Absolute Residuals")
plt.title("Heteroscedasticity Check")
plt.show()

bp = sm.stats.het_breuschpagan(residuals, sm.add_constant(predictions))

print("Breusch-Pagan p-value: ", bp[1])

if bp[1] < 0.05:
    print("Possible heteroscedasticity detected")
else:
    print("No significant heteroscedasticity detected")