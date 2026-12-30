import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('employee.csv')
X = df[['Year of experience']]
y = df['Resigned']

model = LogisticRegression()
model.fit(X, y)

experience = float(input("Enter years of experience: "))
new_employee = pd.DataFrame({
    'Year of experience': [experience]
})
probability = model.predict_proba(new_employee)[0][1]
print("Resignation Probability:", round(probability * 100, 2), "%")
threshold = 0.40
if probability >= threshold:
    print("Prediction: Employee may Resign")
else:
    print("Prediction: Employee may Not Resign")
experience_range = np.linspace(0, 7, 100)
experience_df = pd.DataFrame({
    'Year of experience': experience_range
})
probabilities = model.predict_proba(experience_df)[:, 1]

plt.scatter(X['Year of experience'], y,
            color='blue', label='Actual Data')
plt.plot(experience_range, probabilities,
         color='red', label='Prediction Curve')
plt.scatter(experience, probability,
            color='green', s=150, label='User Prediction')

plt.xlabel("Years of Experience")
plt.ylabel("Probability of Resignation")
plt.title("Employee Resignation - Logistic Regression")
plt.legend()
plt.grid()
plt.show()
