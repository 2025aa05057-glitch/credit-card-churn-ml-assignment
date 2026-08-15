import pytest
from sklearn.linear_model import LogisticRegression
from src.inference import ChurnPredictor
import numpy as np
import pickle
import os

@pytest.fixture
def trained_model_fixture(tmp_path):
    # Train a small dummy model and save it, so ChurnPredictor can load it
    X = np.random.rand(50, 14)
    y = np.random.randint(0, 2, 50)
    model = LogisticRegression(max_iter=500)
    model.fit(X, y)

    model_path = tmp_path / "dummy_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    return ChurnPredictor(str(model_path))