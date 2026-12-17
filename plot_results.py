import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

model = joblib.load("student_model.pkl")
df = pd.read_csv("StudentsPerformance.csv")
X = df.drop(columns="math score")
y = df["math score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pred = model.predict(X_test)

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
a.scatter(y_test, pred, s=8)
a.plot([0, 100], [0, 100], "--")
a.set_title("Predicted vs. actual (200 test students)")
a.set_xlabel("Actual math score")
a.set_ylabel("Predicted math score")
b.hist(y_test - pred, bins=20)
b.axvline(0, linestyle="--")
b.set_title("Distribution of errors")
b.set_xlabel("Prediction error (actual - predicted)")
b.set_ylabel("Students")
plt.tight_layout()
plt.savefig("results_plot.png", dpi=150)
plt.show()