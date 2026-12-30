import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("book.csv")

X = df[["Pages", "Chapters"]]
y = df["Genre"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

new_book = pd.DataFrame([[200, 14]], columns=["Pages", "Chapters"])
prediction = model.predict(scaler.transform(new_book))
print("Predicted Genre:", prediction[0])
for genre, group in df.groupby("Genre"):
    plt.scatter(group["Pages"], group["Chapters"], label=genre)

plt.xlabel("Pages")
plt.ylabel("Chapters")
plt.title("KNN Book Genre Classification")
plt.legend()
plt.show()
