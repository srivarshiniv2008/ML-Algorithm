import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

df = pd.read_csv("cricket.csv")

X = pd.get_dummies(df[["Weather", "Temperature"]])
y = df["Cricket"]

model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X, y)

weather = input("Enter Weather (Sunny/Rainy/Cloudy): ")
temperature = input("Enter Temperature (Hot/Mild/Cool): ")

new_day = pd.DataFrame({
    "Weather": [weather],
    "Temperature": [temperature]
})
new_day = pd.get_dummies(new_day)

new_day = new_day.reindex(columns=X.columns, fill_value=0)

prediction = model.predict(new_day)[0]

if prediction == 1:
    print("Prediction: Play Cricket")
else:
    print("Prediction: Do Not Play Cricket")
plt.figure(figsize=(8, 5))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Do Not Play", "Play"],
    filled=True
)
plt.show()
