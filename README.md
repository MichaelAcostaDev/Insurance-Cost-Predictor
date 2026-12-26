# 🧑‍⚕️ Insurance Cost Predictor

A Machine Learning web application that predicts health insurance costs using a trained regression model built with Python and Flask.

---

## 👀 Overview

Insurance Cost Predictor estimates an individual's insurance premium based on personal information such as age, BMI, smoking status, number of children, sex, and region.

The project demonstrates a complete Machine Learning workflow, from data preprocessing and model training to deploying an interactive web application.

Instead of remaining as a Jupyter Notebook, the trained model is integrated into an **end-to-end machine learning portfolio project** built with Flask and a responsive user interface.

---

## 📌 Features

- Machine Learning regression model
- Flask backend
- Responsive modern interface
- English and Spanish support
- Real-time predictions
- Input validation
- CSV prediction logging
- Pre-trained model (.joblib)
- Docker support
- Reproducible model evaluation

---

## ✅ Tech Stack

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- Joblib
- HTML5
- CSS3
- JavaScript
- Docker

---

---

## 🤖 Machine Learning

The model was trained using the Insurance dataset with features including:

- Age
- Sex
- BMI
- Children
- Smoker
- Region

Target:

- Insurance Charges

The trained model is serialized with Joblib and loaded by the Flask application to provide instant predictions.

### Model evaluation

The linear regression model is evaluated with:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² (Coefficient of Determination)
- A reproducible 80/20 train-test split
- 5-fold shuffled cross-validation
- A `DummyRegressor` mean baseline

During startup, the service calculates training, test, cross-validation, and baseline metrics. The final serialized model is then fitted on the complete dataset for predictions. This keeps holdout results separate from the final production fit and avoids reporting training R² as generalization performance.

| Model                              |      MAE |      RMSE |      R² |
| ---------------------------------- | -------: | --------: | ------: |
| Mean baseline                      | 9,595.46 | 12,894.49 | -0.0174 |
| Linear regression (train)          | 4,076.28 |  6,042.10 |  0.7425 |
| Linear regression (test)           | 4,310.53 |  5,984.89 |  0.7808 |
| Linear regression (5-fold CV mean) | 4,193.46 |  6,066.29 |  0.7487 |

The 5-fold cross-validation metrics include the mean MAE, RMSE, and R² across folds. The preprocessing pipeline uses `ColumnTransformer` and `OneHotEncoder` for `sex`, `smoker`, and `region`, while preserving `age`, `bmi`, and `children` as numerical features.

## Interface

![Insurance Cost Predictor interface](docs/interface.png)

---

## 🚀 Getting Started

Clone the repository

```bash
git clone https://github.com/MichaelAcostaDev/Insurance-Cost-Predictor.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Then open:

```
http://localhost:8000
```

---

## 🧑‍💻 Author

Michael Acosta - MichaelAcostaDev

If you found this project useful, consider giving it a ⭐ on GitHub.
