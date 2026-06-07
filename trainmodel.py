import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv("login_dataset.csv")

X = df.drop("fake_login", axis=1)
y = df["fake_login"]

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model Saved Successfully")
