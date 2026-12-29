import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
df = pd.read_csv("diabetes.csv")
df.columns = df.columns.str.strip()
print(df.columns.tolist())
X = df[["Glucose level", "BMI", "Age", "Blood Pressure"]]
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = SVC(kernel="linear", probability=True)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("\n--- Diabetes Prediction ---")
glucose = float(input("Enter Glucose Level: "))
bmi = float(input("Enter BMI: "))
age = int(input("Enter Age: "))
bp = float(input("Enter Blood Pressure: "))
new_person = pd.DataFrame({
    "Glucose level": [glucose],
    "BMI": [bmi],
    "Age": [age],
    "Blood Pressure": [bp]
})
new_person_scaled = scaler.transform(new_person)
prediction = model.predict(new_person_scaled)[0]
if prediction == 1:
    print("Prediction: Diabetes")
else:
    print("Prediction: Non-Diabetes")
plt.figure(figsize=(8, 5))
plt.scatter(
    df["Glucose level"],
    df["BMI"],
    c=y,
    cmap="coolwarm",
    s=100,
    label="Dataset"
)

plt.scatter(
    glucose, bmi,
    color="green",
    marker="*",
    s=250,
    label="User Input"
)

plt.xlabel("Glucose Level")
plt.ylabel("BMI")
plt.title("SVM - Diabetes Prediction")
plt.legend()
plt.grid()
plt.show()