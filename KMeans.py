import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("customer.csv")
print(df.columns.tolist())

X = df[["Monthly_Income", "Visits_Per_Month",
        "Avg_Bill", "Items_Per_visit"]]

X_scaled = StandardScaler().fit_transform(X)

model = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X_scaled)

print(df)

for cluster, group in df.groupby("Cluster"):
    plt.scatter(group["Monthly_Income"], group["Avg_Bill"],
                label=f"Cluster {cluster}")

plt.xlabel("Monthly Income")
plt.ylabel("Average Bill")
plt.title("Supermarket Customer Clustering")
plt.legend()
plt.show()