# tests/test_integration.py — integration test across the pipeline
from sklearn.model_selection import train_test_split

from src.data_ingestion import ChurnDataLoader
from src.feature_engineering import ChurnFeatureEngineer
from src.model_training import ModelTrainer


def test_end_to_end_pipeline():
    df = ChurnDataLoader("notebooks/Credit_Card_Churn.csv").load()
    fe = ChurnFeatureEngineer()
    processed = fe.fit_transform(df)
    X = processed.drop("Attrition_Flag", axis=1)
    y = processed["Attrition_Flag"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    trainer = ModelTrainer()
    trainer.train(X_train, y_train)
    acc = trainer.evaluate(X_test, y_test)
    assert acc > 0.5
