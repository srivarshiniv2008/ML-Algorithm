import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree

df = pd.read_csv("laptop.csv")
X = df[["RAM", "Storage", "Battery", "Processor"]]
y = df["Category"]

model = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42)
model.fit(X, y)

ram = int(input("Enter RAM: "))
storage = int(input("Enter storage: "))
battery = int(input("Enter battery: "))
processor = int(input("Enter processor score: "))

new = pd.DataFrame([[ram, storage, battery, processor]], columns=X.columns)
print("Predicted category:", model.predict(new)[0])

plt.figure(figsize=(10, 5))
plot_tree(model.estimators_[0], feature_names=X.columns,
          class_names=model.classes_, filled=True, rounded=True)
plt.tight_layout()
plt.show()