from pathlib import Path
import joblib
import pandas as pd

# Automatically looks for the .pkl model in the same folder as predict.py
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "student_model.pkl"  # Change "model.pkl" if your file has a different name


def load_saved_model(model_path: Path):
    """Loads the trained model from the .pkl file."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at: {model_path}\n"
            "Make sure your .pkl file is inside the same folder as predict.py."
        )
    return joblib.load(model_path)


def predict_math_score(model, student_data: dict) -> float:
    """Predicts a student's math score from a dictionary of input features."""
    input_df = pd.DataFrame([student_data])
    prediction = model.predict(input_df)
    return float(prediction[0])


if __name__ == "__main__":
    model = load_saved_model(MODEL_PATH)

    # New student inputs to test (edit values as needed to run different test cases)
    test_students = [
        {
            "gender": "female",
            "race/ethnicity": "group C",
            "parental level of education": "some college",
            "lunch": "standard",
            "test preparation course": "completed",
            "reading score": 78,
            "writing score": 75,
        },
        {
            "gender": "male",
            "race/ethnicity": "group D",
            "parental level of education": "bachelor's degree",
            "lunch": "standard",
            "test preparation course": "none",
            "reading score": 90,
            "writing score": 88,
        },
        {
            "gender": "female",
            "race/ethnicity": "group B",
            "parental level of education": "high school",
            "lunch": "free/reduced",
            "test preparation course": "none",
            "reading score": 55,
            "writing score": 58,
        },
    ]

    for i, student in enumerate(test_students, start=1):
        predicted_score = predict_math_score(model, student)
        print(f"Test Case {i} -> Predicted Math Score: {predicted_score:.2f}")