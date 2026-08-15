# src/feature_engineering.py
import logging

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


class ChurnFeatureEngineer:
    def __init__(self):
        self.target_encoder = LabelEncoder()
        self.feature_encoders = {}
        self.scaler = StandardScaler()
        self.categorical_columns = [
            "Gender",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
        ]

    def fit_transform(self, df: pd.DataFrame):
        data = df.copy()
        if "CLIENTNUM" in data.columns:
            data = data.drop("CLIENTNUM", axis=1)

        if "Attrition_Flag" not in data.columns:
            logger.warning("Attrition_Flag column missing from input data")

        data["Attrition_Flag"] = self.target_encoder.fit_transform(
            data["Attrition_Flag"]
        )

        for col in self.categorical_columns:
            if col in data.columns:
                le = LabelEncoder()
                data[col] = le.fit_transform(data[col].astype(str))
                self.feature_encoders[col] = le

        logger.info("Feature engineering complete")
        return data
