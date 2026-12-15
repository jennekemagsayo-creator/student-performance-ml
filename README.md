# student-performance-ml

A simple machine learning project that predicts student academic performance from demographic and background information. The project trains a model on the Students Performance dataset, saves it to disk, and provides a script to make predictions on new student data.

## Repository Structure

| File | Description |
|------|-------------|
| `StudentsPerformance.csv` | Dataset containing student attributes and exam scores |
| `train.py` | Loads the dataset, trains the model, and saves it as `student_model.pkl` |
| `predict.py` | Loads the saved model and predicts performance for new input |
| `student_model.pkl` | Pre-trained model (serialized with pickle) |
| `README.md` | Project documentation |

## Dataset

`StudentsPerformance.csv` contains information about students and their exam results. Typical columns include:

- `gender`
- `race/ethnicity`
- `parental level of education`
- `lunch`
- `test preparation course`
- `math score`
- `reading score`
- `writing score`

## Requirements

- Python 3.8 or higher
- pandas
- numpy
- scikit-learn

Install the dependencies with:

```bash
pip install pandas numpy scikit-learn
```

## Getting Started

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/student-performance-ml.git
   cd student-performance-ml
   ```

2. **Install the dependencies**

   ```bash
   pip install pandas numpy scikit-learn
   ```

## Usage

### Train the model

Run the training script to read `StudentsPerformance.csv`, train the model, and save it as `student_model.pkl`:

```bash
python train.py
```

> A trained `student_model.pkl` is already included, so you can skip this step unless you want to retrain the model (for example, after changing the dataset or the model settings).

### Make predictions

Run the prediction script to load `student_model.pkl` and predict the performance of a student:

```bash
python predict.py
```

Follow the prompts, or edit the sample input inside `predict.py`, to try different student values.

## How It Works

1. `train.py` reads and preprocesses the data (encoding categorical features such as gender, lunch, and test preparation course).
2. The data is split into training and testing sets, and a model is trained on the training set.
3. The trained model is saved to `student_model.pkl`.
4. `predict.py` loads the saved model and applies it to new input to generate a prediction.

## Notes

- Use the same scikit-learn version for training and predicting, since pickle files can break between versions.
- Only load `.pkl` files from sources you trust.

## Contributing

Contributions, issues, and feature requests are welcome. Feel free to fork the repository and open a pull request.

## License

This project is open for educational use. Add a license of your choice (for example, MIT) if you plan to share it more widely.
