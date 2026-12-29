import pandas as pd
from sklearn.linear_model import LogisticRegression
df = pd.read_csv("minutes.csv")
df.columns = df.columns.str.strip()
X = df[["Minutes"]]
y = df["Purchased"]
model = LogisticRegression()
model.fit(X, y)
minutes = float(input("Enter minutes spent: "))
new_data = pd.DataFrame({"Minutes": [minutes]})
prediction = model.predict(new_data)
if prediction[0] == 1:
    print("Customer will purchase")
else:
    print("Customer will not purchase")