# src/model_training.py
import logging
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

logger = logging.getLogger(__name__)


class ModelTrainer:
    def __init__(self, model=None):
        self.model = model or LogisticRegression(max_iter=1000)

    def train(self, X_train, y_train):
        logger.info(f"Training {self.model.__class__.__name__}")
        self.model.fit(X_train, y_train)
        logger.info("Training complete")
        return self.model

    def evaluate(self, X_test, y_test):
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        logger.info(f"Evaluation accuracy: {acc:.4f}")
        return acc

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"Model saved to {path}")
