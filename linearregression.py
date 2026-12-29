import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
df = pd.read_csv("dataset.csv")
print(df.columns.tolist())
X = df[["Distance_Km"]]
y = df["Fuel_litres"]
model = LinearRegression()
model.fit(X, y)
prediction = model.predict(pd.DataFrame({"Distance_Km": [60]}))
print("60 km-ku fuel:", round(prediction[0], 2), "litres")
plt.scatter(X["Distance_Km"], y, color="blue", label="Actual fuel")
plt.plot(X["Distance_Km"], model.predict(X), color="red", label="Regression line")
plt.xlabel("Distance (km)")
plt.ylabel("Fuel used (litres)")
plt.legend()
plt.grid(True)
plt.show()