# src/data_ingestion.py
import logging

import pandas as pd

logger = logging.getLogger(__name__)


class ChurnDataLoader:
    def __init__(self, filepath: str):
        self.filepath = filepath

    def load(self) -> pd.DataFrame:
        logger.info(f"Loading data from {self.filepath}")
        try:
            df = pd.read_csv(self.filepath)
            logger.info(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
            return df
        except FileNotFoundError as e:
            logger.error(f"File not found: {self.filepath}")
            raise e
