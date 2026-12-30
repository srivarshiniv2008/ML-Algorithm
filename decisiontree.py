import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

df = pd.read_csv("rain.csv")
X = df[["Humidity", "Wind speed"]]
y = df["Rain"]

model = DecisionTreeClassifier(max_depth=1, random_state=42)
model.fit(X, y)
h = float(input("Enter humidity (%): "))
w = float(input("Enter wind speed (km/h): "))
new = pd.DataFrame([[h, w]], columns=X.columns)
print("Predicted rain type:", model.predict(new)[0])
plt.figure(figsize=(8, 4))
plot_tree(model, feature_names=X.columns, filled=True, fontsize=10)
plt.show()
