# student-performance-ml

A simple machine learning project that predicts a student's **math score** from background information and their reading and writing scores. It uses Linear Regression on the Kaggle "Students Performance in Exams" dataset.

## Repository Structure

| File | Description |
|------|-------------|
| `StudentsPerformance.csv` | Dataset (1,000 students, 8 columns) |
| `train.py` | Trains the model and saves it as `student_model.pkl` |
| `predict.py` | Loads the saved model and prints predictions for three sample students |
| `student_model.pkl` | Trained model (scikit-learn pipeline saved with joblib) |
| `qa_test.py` | Quality checks: accuracy, cross-validation and invalid-input tests |
| `plot_results.py` | Creates `results_plot.png` (predicted vs actual) |
| `results_plot.png` | Plot used in the report |
| `Student_Performance_ML_Report.pdf` | Narrative report: dataset, model, training results |

## Dataset

Columns: `gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`, `reading score`, `writing score`, and the target `math score`. There are no missing values.

## Requirements

- Python 3.8 or higher
- pandas, scikit-learn, joblib (matplotlib is only needed for `plot_results.py`)

```bash
python -m pip install pandas scikit-learn joblib matplotlib
```

## Usage

Run these from inside the project folder.

```bash
python train.py      # trains the model, prints R2 and error, saves student_model.pkl
python predict.py    # prints predicted math scores for three sample students
python qa_test.py    # optional: extra accuracy and invalid-input checks
```

`student_model.pkl` is already included, so training is optional. To predict for other students, edit the `test_students` list inside `predict.py`. Each student needs all seven input fields, spelled exactly as they appear in the dataset (for example `"lunch": "standard"`).

## Results

On 200 unseen test students: R2 = 0.880 and mean absolute error = 4.21 points. See the report for details.

## Notes

- Use the same scikit-learn version for training and predicting, otherwise you may see an `InconsistentVersionWarning`. Re-running `train.py` creates a fresh model for your own version.
- `predict.py` does not validate input, so typos or scores outside 0-100 still return a number. Only load `.pkl` files from sources you trust.
