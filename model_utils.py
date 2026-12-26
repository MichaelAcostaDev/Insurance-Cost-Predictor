from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class InsuranceModelService:
    def __init__(self, data_path: Optional[str] = None, model_path: Optional[str] = None, storage_path: Optional[str] = None) -> None:
        base_dir = Path(__file__).resolve().parent
        self.data_path = Path(data_path or base_dir / "insurance.csv")
        self.model_path = Path(model_path or base_dir / "model.joblib")
        self.storage_path = Path(storage_path).resolve() if storage_path else None
        self.model: Optional[Pipeline] = None
        self.evaluation: Dict[str, Any] = {}
        self._initialize()

    def _initialize(self) -> None:
        self._load_or_train_model()
        if self.storage_path:
            self._ensure_storage_file()

    def _load_or_train_model(self) -> None:
        if self.model_path.exists():
            import joblib

            try:
                self.model = joblib.load(self.model_path)
                return
            except Exception:
                self.model = None

        self.model = self._train_model()
        import joblib

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(self.model, self.model_path)
        except OSError:
            pass

    def _train_model(self) -> Pipeline:
        df = pd.read_csv(self.data_path, on_bad_lines="skip", engine="python")
        if df.empty:
            raise ValueError("El dataset no contiene filas válidas para entrenar el modelo.")

        df = self._prepare_dataframe(df)

        x = df.drop(columns="charges")
        y = df["charges"]
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42,
        )

        model = self._build_pipeline()
        model.fit(x_train, y_train)
        self.evaluation = self.evaluate_model(model, x_train, y_train, x_test, y_test)

        model.fit(x, y)
        return model

    @staticmethod
    def _build_pipeline() -> Pipeline:
        numerical_features = ["age", "bmi", "children"]
        categorical_features = ["sex", "smoker", "region"]
        preprocessor = ColumnTransformer(
            transformers=[
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
                ("numerical", "passthrough", numerical_features),
            ]
        )
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", LinearRegression()),
            ]
        )

    def evaluate_model(
        self,
        model: Pipeline,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, Any]:
        train_predictions = model.predict(x_train)
        test_predictions = model.predict(x_test)

        baseline = DummyRegressor(strategy="mean")
        baseline.fit(x_train, y_train)
        baseline_predictions = baseline.predict(x_test)

        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_validate(
            self._build_pipeline(),
            pd.concat([x_train, x_test], axis=0),
            pd.concat([y_train, y_test], axis=0),
            cv=cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
        )

        return {
            "train": self._metrics(y_train, train_predictions),
            "test": self._metrics(y_test, test_predictions),
            "baseline": self._metrics(y_test, baseline_predictions),
            "cross_validation": {
                "folds": 5,
                "mae_mean": float(-cv_scores["test_mae"].mean()),
                "mae_std": float(cv_scores["test_mae"].std()),
                "rmse_mean": float(-cv_scores["test_rmse"].mean()),
                "rmse_std": float(cv_scores["test_rmse"].std()),
                "r2_mean": float(cv_scores["test_r2"].mean()),
                "r2_std": float(cv_scores["test_r2"].std()),
            },
        }

    @staticmethod
    def _metrics(y_true: pd.Series, predictions: pd.Series | Any) -> Dict[str, float]:
        return {
            "mae": float(mean_absolute_error(y_true, predictions)),
            "rmse": float(mean_squared_error(y_true, predictions) ** 0.5),
            "r2": float(r2_score(y_true, predictions)),
        }

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        expected_columns = {"age", "sex", "bmi", "children", "smoker", "region", "charges"}
        if not expected_columns.issubset(df.columns):
            missing = expected_columns.difference(df.columns)
            raise ValueError(f"Missing required columns in dataset: {sorted(missing)}")

        return df.copy()

    def _ensure_storage_file(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_path.exists():
            self.storage_path.write_text("age,sex,bmi,children,smoker,region,charges\n", encoding="utf-8")

    def predict(self, payload: Dict[str, Any]) -> float:
        if self.model is None:
            raise RuntimeError("The model has not been trained yet.")

        encoded_features = self._encode_features(payload)
        if encoded_features.shape[1] != 6:
            raise ValueError("Invalid feature set for prediction.")

        prediction = self.model.predict(encoded_features)[0]
        return max(float(prediction), 0.0)

    def append_prediction(self, payload: Dict[str, Any], prediction: float) -> None:
        if not self.storage_path:
            return

        row = {
            "age": self._format_integer(payload.get("age")),
            "sex": self._decode_sex(payload.get("sex")),
            "bmi": self._format_numeric(payload.get("bmi")),
            "children": self._format_integer(payload.get("children")),
            "smoker": self._decode_smoker(payload.get("smoker")),
            "region": self._decode_region(payload.get("region")),
            "charges": self._format_charge(prediction),
        }

        with self.storage_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["age", "sex", "bmi", "children", "smoker", "region", "charges"])
            if self.storage_path.stat().st_size == 0:
                writer.writeheader()
            writer.writerow(row)

    def _encode_features(self, payload: Dict[str, Any]) -> pd.DataFrame:
        data = {
            "age": [self._parse_float(payload.get("age"), default=0.0)],
            "sex": [self._decode_sex(payload.get("sex"))],
            "bmi": [self._parse_float(payload.get("bmi"), default=0.0)],
            "children": [self._parse_int(payload.get("children"), default=0)],
            "smoker": [self._decode_smoker(payload.get("smoker"))],
            "region": [self._decode_region(payload.get("region"))],
        }
        return pd.DataFrame(data)[["age", "sex", "bmi", "children", "smoker", "region"]]

    def _encode_sex(self, value: Any) -> int:
        mapping = {
            "male": 0,
            "female": 1,
            "mujer": 1,
            "hombre": 0,
            "0": 0,
            "1": 1,
        }
        return mapping.get(str(value).strip().lower(), 0)

    def _encode_smoker(self, value: Any) -> int:
        mapping = {
            "yes": 1,
            "no": 0,
            "sí": 1,
            "si": 1,
            "s": 1,
            "n": 0,
            "1": 1,
            "0": 0,
        }
        return mapping.get(str(value).strip().lower(), 0)

    def _encode_region(self, value: Any) -> int:
        mapping = {
            "southeast": 0,
            "southwest": 1,
            "northeast": 2,
            "northwest": 3,
            "sureste": 0,
            "suroeste": 1,
            "noreste": 2,
            "noroeste": 3,
        }
        return mapping.get(str(value).strip().lower(), 0)

    def _decode_sex(self, value: Any) -> str:
        mapping = {
            "0": "male",
            "1": "female",
            "male": "male",
            "female": "female",
            "hombre": "male",
            "mujer": "female",
        }
        return mapping.get(str(value).strip().lower(), "male")

    def _decode_smoker(self, value: Any) -> str:
        mapping = {
            "0": "no",
            "1": "yes",
            "no": "no",
            "yes": "yes",
            "n": "no",
            "s": "yes",
            "si": "yes",
            "sí": "yes",
        }
        return mapping.get(str(value).strip().lower(), "no")

    def _decode_region(self, value: Any) -> str:
        mapping = {
            "0": "southeast",
            "1": "southwest",
            "2": "northeast",
            "3": "northwest",
            "southeast": "southeast",
            "southwest": "southwest",
            "northeast": "northeast",
            "northwest": "northwest",
            "sureste": "southeast",
            "suroeste": "southwest",
            "noreste": "northeast",
            "noroeste": "northwest",
        }
        return mapping.get(str(value).strip().lower(), "southeast")

    def _format_integer(self, value: Any) -> str:
        if value in (None, ""):
            return ""
        return str(int(float(value)))

    def _format_numeric(self, value: Any) -> str:
        if value in (None, ""):
            return ""
        numeric = float(value)
        return str(int(numeric)) if numeric.is_integer() else format(numeric, ".15g")

    def _parse_int(self, value: Any, default: int = 0) -> int:
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default

    def _parse_float(self, value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _format_charge(self, value: float) -> str:
        return f"{value:.2f}" if value != 0 else "0.00"
