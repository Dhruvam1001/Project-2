import pandas as pd
import numpy as np
from textblob import TextBlob
from sklearn.model_selection import cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("results_task1_26-11.csv")
data = data.dropna(subset = ["ratings"]).copy()

q1 = data["ratings"].quantile(0.33)
q2 = data["ratings"].quantile(0.67)
mean = data["ratings"].mean()
std = data["ratings"].std()
data["Quantile_Sentiment"] = pd.cut(data["ratings"], bins = [-np.inf, q1, q2, np.inf], labels = ["Negative", "Neutral", "Positive"])
data["Statistical_Sentiment"] = np.where(data["ratings"] < mean - std, "Negative", np.where(data["ratings"] > mean + std, "Positive", "Neutral"))
data["Text_Sentiment_Score"] = data["description"].fillna("").apply(lambda x: TextBlob(str(x)).sentiment.polarity)
data["Text_Sentiment"] = np.where(data["Text_Sentiment_Score"] < -0.05, "Negative", np.where(data["Text_Sentiment_Score"] > 0.05, "Positive", "Neutral"))

print("Quantile validation: ", (data["Quantile_Sentiment"] == data["Text_Sentiment"]).mean())
print("Statistical validation: ", (data["Statistical_Sentiment"] == data["Text_Sentiment"]).mean())

features = data.select_dtypes(include = "number").drop(columns = ["ratings", "Text_Sentiment_Score"], errors = "ignore")
schemes = ["Quantile_Sentiment", "Statistical_Sentiment"]

for target in schemes:
    y = data[target]
    if y.nunique() < 2:
        print(target, "Not enough categories for prediction")
        continue

    for model in [LogisticRegression(max_iter = 1000), RandomForestClassifier(random_state = 42)]:
        pipeline = make_pipeline(SimpleImputer(strategy = "median"), StandardScaler(), model)
        scores = cross_val_score(pipeline, features, y, cv = 5, scoring = "accuracy")
        print(target, type(model).__name__, "Accuracy: ", round(scores.mean(), 3))

data.to_csv("results_task2.csv", index = False)