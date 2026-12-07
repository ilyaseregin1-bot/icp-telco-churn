from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn_pipeline import (
    CATEGORICAL, ID, NUMERIC, REQUIRED, TARGET, clean_data, load_data,
    make_model, make_preprocessor, predict_labels, run_pipeline, score_predictions,
    split_data,
)


FIXTURE = Path(__file__).parent / "fixtures" / "telco_sample.csv"


def test_loads_known_rows():
    data = load_data(FIXTURE)
    assert len(data) == 64
    assert set(data.columns) == set(REQUIRED)
    assert data.loc[0, ID] == "7590-VHVEG"
    assert data.loc[0, "MonthlyCharges"] == pytest.approx(29.85)
    assert data.loc[2, TARGET] == "Yes"


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.csv"):
        load_data(tmp_path / "missing.csv")


@pytest.mark.parametrize("column,bad_value", [
    ("Contract", None),
    ("TotalCharges", "unknown"),
    ("Churn", "Maybe"),
])
def test_bad_input_reports_column(tmp_path, column, bad_value):
    raw = pd.read_csv(FIXTURE, dtype=object)
    if bad_value is None:
        raw = raw.drop(columns=column)
    else:
        raw.loc[0, column] = bad_value
    path = tmp_path / "invalid.csv"
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match=column):
        load_data(path)


def test_cleaning_removes_duplicates_and_sets_zero_charges():
    raw = load_data(FIXTURE)
    raw.loc[0, ["tenure", "TotalCharges"]] = [0, np.nan]
    with_duplicate = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    cleaned = clean_data(with_duplicate)
    assert len(cleaned) == len(raw)
    assert cleaned.loc[0, "TotalCharges"] == 0


def test_median_uses_training_rows_only():
    train = load_data(FIXTURE).loc[:2, NUMERIC + CATEGORICAL].copy()
    train["TotalCharges"] = [2.0, 4.0, 6.0]
    validation = train.copy()
    validation["TotalCharges"] = [np.nan, 10_000.0, 20_000.0]
    prep = make_preprocessor(scale=False).fit(train)
    index = list(prep.get_feature_names_out()).index("number__TotalCharges")
    assert prep.transform(validation)[0, index] == pytest.approx(4.0)


def test_one_hot_handles_unseen_category():
    train = load_data(FIXTURE).loc[:2, NUMERIC + CATEGORICAL]
    validation = train.copy()
    validation["Contract"] = ["One year", "Never seen", "Month-to-month"]
    prep = make_preprocessor().fit(train)
    indexes = [
        i for i, name in enumerate(prep.get_feature_names_out())
        if name.startswith("category__Contract_")
    ]
    assert len(indexes) == 2
    assert prep.transform(validation)[:, indexes].sum(axis=1).tolist() == [1, 0, 1]


def test_splits_preserve_rows_and_labels():
    frame = clean_data(load_data(FIXTURE))
    x_train, x_test, y_train, y_test = split_data(frame)
    assert set(x_train.index).isdisjoint(x_test.index)
    assert set(x_train.index) | set(x_test.index) == set(frame.index)
    expected = frame[TARGET].map({"No": 0, "Yes": 1})
    for features, labels in [(x_train, y_train), (x_test, y_test)]:
        pd.testing.assert_series_equal(labels, expected.loc[features.index])


def test_fit_and_predict_produces_valid_labels():
    frame = clean_data(load_data(FIXTURE))
    x_train, x_test, y_train, _ = split_data(frame)
    model = make_model("logreg", 1.0).fit(x_train, y_train)
    predictions = predict_labels(model, x_test)
    assert len(predictions) == len(x_test)
    assert set(predictions) <= {0, 1}


def test_f1_with_known_result():
    scores = score_predictions([0, 1, 1, 0], [0, 1, 0, 0])
    assert scores == pytest.approx(
        {"f1": 2 / 3, "precision": 1.0, "recall": 0.5, "accuracy": 0.75}
    )


def test_pipeline_from_csv_to_final_metrics():
    predictions, scores = run_pipeline(FIXTURE, "logreg", 1.0, threshold=0.4)
    frame = clean_data(load_data(FIXTURE))
    _, x_test, _, y_test = split_data(frame)
    assert len(predictions) == 13
    assert predictions.index.equals(x_test.index)
    assert 0 <= scores["f1"] <= 1
    assert scores["f1"] == pytest.approx(score_predictions(y_test, predictions)["f1"])
