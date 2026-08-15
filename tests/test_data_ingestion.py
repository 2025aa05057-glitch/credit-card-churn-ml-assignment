# tests/test_data_ingestion.py
import pytest

from src.data_ingestion import ChurnDataLoader


def test_load_valid_file():
    loader = ChurnDataLoader("notebooks/Credit_Card_Churn.csv")
    df = loader.load()
    assert df.shape[0] > 0
    assert "Attrition_Flag" in df.columns


def test_load_missing_file():
    loader = ChurnDataLoader("nonexistent.csv")
    with pytest.raises(FileNotFoundError):
        loader.load()
