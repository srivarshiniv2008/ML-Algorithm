import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("fruit.csv")

X = df[["Weight(gram)", "Diameter(cm)", "Sweetness"]]
y = df["Fruit"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", round(accuracy * 100, 2), "%")

new_fruit = pd.DataFrame({
    "Weight(gram)": [140],
    "Diameter(cm)": [6.5],
    "Sweetness": [8]
})

prediction = model.predict(new_fruit)
print("Predicted Fruit:", prediction[0])
import matplotlib.pyplot as plt

# Predict test data
y_pred = model.predict(X_test)

# Create graph
plt.figure(figsize=(9, 6))

# Actual test data
plt.scatter(
    X_test["Weight(gram)"],
    X_test["Sweetness"],
    color='blue',
    s=100,
    label='Actual Test Data'
)

# Predicted test data
plt.scatter(
    X_test["Weight(gram)"],
    X_test["Sweetness"],
    color='red',
    marker='x',
    s=100,
    label='Predicted Test Data'
)

# User entered fruit
plt.scatter(
    new_fruit["Weight(gram)"],
    new_fruit["Sweetness"],
    color='green',
    marker='*',
    s=300,
    label='User Prediction'
)

# Display predicted fruit name
plt.annotate(
    f'Predicted: {prediction[0]}',
    (new_fruit["Weight(gram)"].iloc[0],
     new_fruit["Sweetness"].iloc[0]),
    xytext=(10, 15),
    textcoords='offset points'
)

plt.xlabel("Weight (gram)")
plt.ylabel("Sweetness")
plt.title("Random Forest - Fruit Classification")
plt.legend()
plt.grid()
plt.show()