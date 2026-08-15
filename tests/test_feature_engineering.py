# tests/test_feature_engineering.py — data validation test
import pandas as pd

from src.feature_engineering import ChurnFeatureEngineer


def test_no_missing_values_after_transform():
    df = pd.read_csv("notebooks/Credit_Card_Churn.csv")
    fe = ChurnFeatureEngineer()
    transformed = fe.fit_transform(df)
    assert transformed.isnull().sum().sum() == 0


def test_categorical_columns_encoded():
    df = pd.read_csv("notebooks/Credit_Card_Churn.csv")
    fe = ChurnFeatureEngineer()
    transformed = fe.fit_transform(df)
    assert transformed["Gender"].dtype in ["int32", "int64"]
