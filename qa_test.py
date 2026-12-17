# QA test for predict.py. Put this file in the same folder, then run: python qa_test.py
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score

model = joblib.load("student_model.pkl")
df = pd.read_csv("StudentsPerformance.csv")
X = df.drop(columns="math score")
y = df["math score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pred = model.predict(X_test)
error = np.abs(y_test - pred)

print("--- RESULTS ---")
print("Test R2:", round(model.score(X_test, y_test), 3))
print("Train R2:", round(model.score(X_train, y_train), 3))
print("Mean absolute error:", round(error.mean(), 2))
print("Root mean squared error:", round(np.sqrt((error ** 2).mean()), 2))
print("Baseline error:", round(np.abs(y_test - y_train.mean()).mean(), 2))
print("Within 5 points (%):", round((error <= 5).mean() * 100))
print("Within 10 points (%):", round((error <= 10).mean() * 100))
print("Largest error:", round(error.max(), 1))
print("5-fold R2:", cross_val_score(model, X, y, cv=5).round(3))

print("\n--- ACTUAL vs PREDICTED ---")
for actual, guess in list(zip(y_test, pred))[:5]:
    print(actual, round(guess, 2))

print("\n--- INVALID INPUTS ---")
student = X_test.iloc[0].to_dict()
tests = {
    "normal": {},
    "typo": {"gender": "Femal"},
    "capital S": {"lunch": "Standard"},
    "150": {"reading score": 150, "writing score": 150},
    "-10": {"reading score": -10, "writing score": -10},
    "0": {"reading score": 0, "writing score": 0},
    "abc": {"reading score": "abc"},
    "empty": {"reading score": None},
}
for name, change in tests.items():
    try:
        result = model.predict(pd.DataFrame([{**student, **change}]))[0]
        print(name, "->", round(result, 2))
    except Exception as e:
        print(name, "->", type(e).__name__)