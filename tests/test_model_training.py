# tests/test_model_training.py — ML-specific:
# overfitting a small batch, loss decreasing
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.model_training import ModelTrainer


def test_model_overfits_small_batch():
    X_small = np.random.rand(20, 5)
    y_small = np.array([0, 1] * 10)
    trainer = ModelTrainer(LogisticRegression(max_iter=500))
    trainer.train(X_small, y_small)
    acc = trainer.evaluate(X_small, y_small)
    assert acc >= 0.70  # should fit near-perfectly on a tiny batch
