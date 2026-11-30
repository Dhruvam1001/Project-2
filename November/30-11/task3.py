import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

data = pd.read_csv("results_task2.csv")

X = data.select_dtypes(include = "number").drop(columns = ["ratings", "Text_Sentiment_Score"], errors = "ignore")
y = data["Quantile_Sentiment"]
X = X.dropna(axis=1, how = "all")
X = pd.DataFrame(SimpleImputer(strategy = "median").fit_transform(X), columns = X.columns)

tree = DecisionTreeClassifier(random_state = 42)
forest = RandomForestClassifier(n_estimators = 100, random_state = 42)
tree.fit(X, y)
forest.fit(X, y)

importance = pd.DataFrame({"Feature": X.columns, "Decision_Tree": tree.feature_importances_, "Random_Forest": forest.feature_importances_})
importance["Tree_Rank"] = importance["Decision_Tree"].rank(ascending = False)
importance["Forest_Rank"] = importance["Random_Forest"].rank(ascending = False)
importance.to_csv("task3_importance.csv", index = False)
importance.set_index("Feature")[["Decision_Tree", "Random_Forest"]].plot(kind = "bar", figsize = (10, 5))

plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

explainer = shap.TreeExplainer(forest)
shap_values = explainer.shap_values(X.sample(min(100, len(X)), random_state = 42))

shap.summary_plot(shap_values, X.sample(min(100, len(X)), random_state = 42), show = False)
plt.savefig("shap_summary.png", bbox_inches = "tight")
plt.show()

rfe = RFE(estimator = RandomForestClassifier(n_estimators = 100, random_state = 42), n_features_to_select = max(1, X.shape[1] // 2))
rfe.fit(X, y)
rfe_results = pd.DataFrame({"Feature": X.columns, "Selected": rfe.support_, "RFE_Rank": rfe.ranking_})
rfe_results.to_csv("task3_rfe.csv", index = False)

print("Selected RFE Features: ")
print(rfe_results[rfe_results["Selected"]]["Feature"].tolist())