import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
df = pd.read_csv("units.csv")
X = df[["Units"]]
Y = df["Bill_Amount"]
model = LinearRegression()
model.fit(X, Y)
units = float(input("Enter electricity units: "))
predicted_bill = model.predict([[units]])
print("Predicted Electricity Bill: ₹", predicted_bill[0])

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.scatter(X['Units'], Y, color='blue', label='Actual Data')
plt.plot(X['Units'], model.predict(X), color='red', label='Prediction Line')
plt.scatter(units, predicted_bill[0],
            color='green', s=150, label='User Prediction')
plt.annotate(
    f'Units: {units}\nBill: ₹{predicted_bill[0]:.2f}',
    (units, predicted_bill[0]),
    xytext=(10, 15),
    textcoords='offset points'
)
plt.xlabel("Electricity Units")
plt.ylabel("Electricity Bill (₹)")
plt.title("Electricity Bill Prediction")
plt.legend()
plt.grid()
plt.show()
