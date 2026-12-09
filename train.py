"""
train.py - Trains a model that predicts a student's MATH SCORE.

Dataset : Students Performance in Exams (Kaggle) -> StudentsPerformance.csv
Model   : Linear Regression (with one-hot encoding for the text columns)
Output  : student_model.pkl (the saved, trained model)

How to run:
    pip install pandas scikit-learn joblib
    python train.py
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_FILE = "StudentsPerformance.csv"
MODEL_FILE = "student_model.pkl"
TARGET = "math score"

# 1. Load the dataset
df = pd.read_csv(DATA_FILE)
print(f"Loaded {len(df)} rows and {df.shape[1]} columns")

# 2. Split into features (X) and the value we want to predict (y)
X = df.drop(columns=[TARGET])
y = df[TARGET]

# 3. Text columns must be turned into numbers (one-hot encoding)
categorical_cols = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]
numeric_cols = ["reading score", "writing score"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ]
)

# 4. Combine preprocessing + model in one pipeline so they are saved together
model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("regressor", LinearRegression()),
    ]
)

# 5. Train/test split: 80% to learn from, 20% to check how well it learned
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train the model
model.fit(X_train, y_train)

# 7. Evaluate on the unseen 20%
predictions = model.predict(X_test)
print(f"R2 score            : {r2_score(y_test, predictions):.3f}")
print(f"Mean absolute error : {mean_absolute_error(y_test, predictions):.2f} points")

# 8. Save the trained model to a file
joblib.dump(model, MODEL_FILE)
print(f"Model saved as {MODEL_FILE}")
