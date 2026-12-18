import pytest

from fraud_detection.data.split import check_split, temporal_split
from fraud_detection.data.validate import validate
from fraud_detection.schema import ALL_COLUMNS


def test_synthetic_data_matches_schema(raw_df):
    assert list(raw_df.columns) == ALL_COLUMNS
    report = validate(raw_df)
    assert report["valid"], report["errors"]


def test_validation_catches_missing_column(raw_df):
    report = validate(raw_df.drop(columns=["income"]))
    assert not report["valid"]
    assert any("income" in e for e in report["errors"])


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("name_email_similarity", 3.0),  # hors bornes
        ("income", None),  # NaN
        ("fraud_bool", 2),  # cible non binaire
        ("month", 8),  # mois hors plage
    ],
)
def test_validation_catches_bad_value(raw_df, column, value):
    df = raw_df.copy()
    df.loc[0, column] = value
    report = validate(df)
    assert not report["valid"]
    assert any(column in e for e in report["errors"])


def test_validation_catches_absent_month(raw_df):
    report = validate(raw_df[raw_df["month"] != 3])
    assert not report["valid"]
    assert any("mois absents : [3]" in e for e in report["errors"])


def test_validation_rejects_empty_file(raw_df):
    assert not validate(raw_df.head(0))["valid"]


def test_validation_warns_on_unknown_category(raw_df):
    df = raw_df.copy()
    df.loc[0, "device_os"] = "android"
    report = validate(df)
    assert report["valid"]
    assert any("device_os" in w for w in report["warnings"])


def test_split_covers_all_rows_in_time_order(raw_df, splits, params):
    for name, part in splits.items():
        assert set(part["month"].unique()) == set(params["split"][f"{name}_months"])
    assert sum(len(part) for part in splits.values()) == len(raw_df)
    assert splits["train"]["month"].max() < splits["valid"]["month"].min()
    assert splits["valid"]["month"].max() < splits["test"]["month"].min()


@pytest.mark.parametrize(
    "split",
    [
        {"train_months": [0, 1, 5], "valid_months": [5], "test_months": [6, 7]},  # chevauchement
        {"train_months": [2, 3], "valid_months": [1], "test_months": [6, 7]},  # futur avant passé
        {"train_months": [], "valid_months": [5], "test_months": [6, 7]},  # jeu vide
    ],
)
def test_split_rejects_leaky_or_empty_config(split):
    with pytest.raises(ValueError):
        check_split(split)


def test_split_rejects_absent_month(raw_df, params):
    with pytest.raises(ValueError, match="mois absents"):
        temporal_split(raw_df[raw_df["month"] != 6], params["split"])
