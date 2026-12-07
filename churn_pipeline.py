"""Загрузка данных, предобработка и оценка классификации оттока."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "01 Паспорт и данные" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CONFIG_PATH = ROOT / "04 Модели и эксперименты" / "model_config.json"
SEED = 42
ID = "customerID"
TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
REQUIRED = [ID, *NUMERIC, *CATEGORICAL, TARGET]
ADD_ONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
]
METRICS = {
    "accuracy": accuracy_score,
    "precision": lambda y, pred: precision_score(y, pred, zero_division=0),
    "recall": lambda y, pred: recall_score(y, pred, zero_division=0),
    "f1": lambda y, pred: f1_score(y, pred, zero_division=0),
}


def load_data(path=DATA_PATH):
    """Прочитать CSV, нормализовать пустые ячейки и проверить схему."""
    frame = pd.read_csv(path, dtype="object", keep_default_na=False)
    missing = [col for col in REQUIRED if col not in frame]
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {', '.join(missing)}")
    frame = frame.loc[:, [col for col in frame if col in REQUIRED]].copy()
    for col in frame.columns:
        frame[col] = frame[col].str.strip().replace("", np.nan)

    for col in NUMERIC:
        original = frame[col]
        values = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & (~np.isfinite(values) | values.lt(0))
        if invalid.any():
            raise ValueError(f"{col}: ожидалось неотрицательное конечное число")
        if col == "tenure" and values.dropna().mod(1).ne(0).any():
            raise ValueError("tenure: ожидалось целое число месяцев")
        frame[col] = values

    if not frame[TARGET].isin(["Yes", "No"]).all():
        raise ValueError("Churn: допустимы только Yes и No")
    if frame[ID].isna().any():
        raise ValueError("customerID: пустой идентификатор")
    senior = frame["SeniorCitizen"].dropna()
    if not senior.isin(["0", "1"]).all():
        raise ValueError("SeniorCitizen: допустимы только 0 и 1")
    return frame


def consistency_flags(frame):
    """Найти противоречия между подключением и описанием услуг."""
    no_phone = frame["PhoneService"].eq("No")
    no_internet = frame["InternetService"].eq("No")
    flags = {
        "MultipleLines": frame["MultipleLines"].notna()
        & (frame["MultipleLines"].eq("No phone service") != no_phone)
        & frame["PhoneService"].notna()
    }
    for col in ADD_ONS:
        flags[col] = frame[col].notna() & frame["InternetService"].notna() & (
            frame[col].eq("No internet service") != no_internet
        )
    return pd.DataFrame(flags, index=frame.index)


def clean_data(frame):
    """Убрать точные повторы и восстановить начисления при нулевом стаже."""
    cleaned = frame.drop_duplicates().copy()
    if cleaned[ID].duplicated().any():
        raise ValueError("customerID: остались разные записи об одном клиенте")
    violations = consistency_flags(cleaned).any()
    if violations.any():
        raise ValueError(f"Противоречия в услугах: {', '.join(violations[violations].index)}")
    zero_charges = cleaned["tenure"].eq(0) & cleaned["TotalCharges"].isna()
    cleaned.loc[zero_charges, "TotalCharges"] = 0.0
    return cleaned


def split_data(frame, test_size=0.2):
    features = frame[NUMERIC + CATEGORICAL]
    target = frame[TARGET].map({"No": 0, "Yes": 1})
    return train_test_split(
        features, target, test_size=test_size, stratify=target, random_state=SEED
    )


def make_preprocessor(scale=True):
    numeric_steps = [("fill", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("number", Pipeline(numeric_steps), NUMERIC),
        ("category", categorical, CATEGORICAL),
    ])


def make_model(algorithm, value=None):
    if algorithm == "baseline":
        estimator = DummyClassifier(strategy="most_frequent")
    elif algorithm == "logreg":
        estimator = LogisticRegression(C=value, max_iter=1500, random_state=SEED)
    elif algorithm == "forest":
        estimator = RandomForestClassifier(
            max_depth=value, n_estimators=100, random_state=SEED, n_jobs=1
        )
    elif algorithm == "boosting":
        estimator = GradientBoostingClassifier(
            learning_rate=value, n_estimators=100, random_state=SEED
        )
    else:
        raise ValueError(f"Неизвестный алгоритм: {algorithm}")
    return Pipeline([
        ("prepare", make_preprocessor(scale=algorithm == "logreg")),
        ("model", estimator),
    ])


def predict_labels(model, features, threshold=0.5):
    return (model.predict_proba(features)[:, 1] >= threshold).astype(int)


def score_predictions(target, predictions):
    return {name: float(metric(target, predictions)) for name, metric in METRICS.items()}


def run_pipeline(path, algorithm, value, threshold=0.5):
    frame = clean_data(load_data(path))
    x_train, x_test, y_train, y_test = split_data(frame)
    model = make_model(algorithm, value).fit(x_train, y_train)
    predicted = pd.Series(
        predict_labels(model, x_test, threshold), index=x_test.index, name="prediction"
    )
    return predicted, score_predictions(y_test, predicted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=DATA_PATH)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = json.load(file)
    predicted, metrics = run_pipeline(args.data, **config)
    print(json.dumps({"test_predictions": len(predicted), "metrics": metrics}, indent=2))
