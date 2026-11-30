import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("results_task1_26-11.csv")

cat_cols = data.select_dtypes(include = "object").columns.tolist()
cat_cols = [col for col in cat_cols if col not in ["description", "productname"]]
encoded = pd.get_dummies(data[cat_cols], dtype = int)

if encoded.shape[1] > 1:
    selector = VarianceThreshold(threshold = 0.01)
    selected = selector.fit_transform(encoded)

    if selected.shape[1] > 1:
        scaled = StandardScaler().fit_transform(selected)
        pca = PCA(n_components = 0.95)
        reduced = pca.fit_transform(scaled)
        result = pd.DataFrame(reduced, columns = [f"PCA_{i+1}" for i in range(reduced.shape[1])])

        print("Original features: ", encoded.shape[1])
        print("Selected features: ", selected.shape[1])
        print("PCA components: ", reduced.shape[1])
        print("Variance retained: ", round(pca.explained_variance_ratio_.sum(), 3))

    else:
        result = pd.DataFrame(selected)

else:
    result = encoded

other = data.drop(columns = cat_cols + ["description", "productname"], errors = "ignore").reset_index(drop = True)
final_data = pd.concat([other, result.reset_index(drop = True)], axis=1)
final_data.to_csv("results_task1.csv", index = False)

print("Dimensionality reduction completed!")
print("Final dataset shape: ", final_data.shape)