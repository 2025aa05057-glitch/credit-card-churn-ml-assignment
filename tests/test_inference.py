# tests/test_inference.py — output shape/range and invariance checks
import numpy as np


def test_prediction_probability_range(trained_model_fixture):
    X = np.random.rand(10, 14)
    _, probs = trained_model_fixture.predict(X)
    assert probs.shape[1] == 2
    assert np.all((probs >= 0) & (probs <= 1))


def test_prediction_shape_matches_input(trained_model_fixture):
    X = np.random.rand(7, 14)
    preds, _ = trained_model_fixture.predict(X)
    assert len(preds) == 7
