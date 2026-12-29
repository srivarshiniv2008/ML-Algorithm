import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.inspection import DecisionBoundaryDisplay

df = pd.read_csv("fruit.csv")

X = df[["Weight", "Colour"]]
y = df["Fruit"]

model = make_pipeline(StandardScaler(), SVC(kernel="linear"))
model.fit(X, y)

w = float(input("Enter weight: "))
c = float(input("Enter colour score: "))
new = pd.DataFrame([[w, c]], columns=X.columns)
print("Predicted fruit:", model.predict(new)[0])

ax = plt.subplot()
DecisionBoundaryDisplay.from_estimator(
    model, X, response_method="predict", ax=ax, alpha=0.3
)
for fruit, group in df.groupby("Fruit"):
    ax.scatter(group["Weight"], group["Colour"], label=fruit)

ax.set_xlabel("Weight")
ax.set_ylabel("Colour")
ax.set_title("SVM - Fruit Prediction")
ax.legend()
plt.show()