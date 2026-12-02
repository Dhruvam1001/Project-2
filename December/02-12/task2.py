import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

data = pd.read_csv("results_task1.csv")
data = data.dropna(subset = ["yearly amount spent", "Predicted_Spending"]).copy()
data["Error"] = data["yearly amount spent"] - data["Predicted_Spending"]
data["Absolute_Error"] = data["Error"].abs()
error_std = data["Error"].std()
data["Lower"] = data["Predicted_Spending"] - 1.96 * error_std
data["Upper"] = data["Predicted_Spending"] + 1.96 * error_std

fig = px.scatter(data, 
    x = "yearly amount spent", y = "Predicted_Spending",
    color = "Absolute_Error", color_continuous_scale = "Viridis",
    hover_data = ["Error", "Lower", "Upper"],
    title = "Actual vs Predicted Spending")

minimum = min(data["yearly amount spent"].min(), data["Predicted_Spending"].min())
maximum = max(data["yearly amount spent"].max(), data["Predicted_Spending"].max())

fig.add_trace(go.Scatter(x = [minimum, maximum], y = [minimum, maximum], mode = "lines", name = "Perfect Prediction"))
fig.add_trace(go.Scatter(x = data["yearly amount spent"], y = data["Upper"], mode = "markers", marker = dict(size = 0), showlegend = False))
fig.add_trace(go.Scatter(x = data["yearly amount spent"], y = data["Lower"], mode = "markers", marker = dict(size = 0), fill = "tonexty", fillcolor = "rgba(100,100,100,0.15)", name = "Approx. 95% Prediction Interval"))
fig.show()

print("Mean Residual:", data["Error"].mean())
print("Mean Absolute Error:", data["Absolute_Error"].mean())
print("Residual Standard Deviation:", error_std)

if data["Error"].mean() > 0:
    print("Model generally underpredicts spending")
elif data["Error"].mean() < 0:
    print("Model generally overpredicts spending")
else:
    print("No average prediction bias detected")