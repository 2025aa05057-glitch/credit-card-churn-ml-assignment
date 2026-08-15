import logging
import pickle

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.inference import ChurnPredictor

with open("model/preprocessing_components.pkl", "rb") as f:
    preprocessing_components = pickle.load(f)
feature_encoders = preprocessing_components["feature_encoders"]

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Credit Card Churn Prediction API")
predictor = ChurnPredictor("model/random_forest_model.pkl")


class ChurnRequest(BaseModel):
    Customer_Age: int
    Gender: str
    Dependent_count: int
    Education_Level: str
    Marital_Status: str
    Income_Category: str
    Card_Category: str
    Months_on_book: int
    Total_Relationship_Count: int
    Months_Inactive_12_mon: int
    Contacts_Count_12_mon: int
    Credit_Limit: float
    Total_Revolving_Bal: float
    Avg_Open_To_Buy: float
    Total_Amt_Chng_Q4_Q1: float
    Total_Trans_Amt: int
    Total_Trans_Ct: int
    Total_Ct_Chng_Q4_Q1: float
    Avg_Utilization_Ratio: float


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict_churn(request: ChurnRequest):
    try:
        data = request.dict()
        # Encode categorical fields the same
        # way they were encoded during training
        data["Gender"] = feature_encoders["Gender"].transform(
                [data["Gender"]])[0]
        data["Education_Level"] = feature_encoders["Education_Level"].transform(
            [data["Education_Level"]])[0]
        data["Marital_Status"] = feature_encoders["Marital_Status"].transform(
            [data["Marital_Status"]])[0]
        data["Income_Category"] = feature_encoders["Income_Category"].transform(
            [data["Income_Category"]])[0]
        data["Card_Category"] = feature_encoders["Card_Category"].transform(
            [data["Card_Category"]])[0]

        # Ensure the feature order matches
        # exactly what the model was trained on
        feature_order = [
            "Customer_Age",
            "Gender",
            "Dependent_count",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
            "Months_on_book",
            "Total_Relationship_Count",
            "Months_Inactive_12_mon",
            "Contacts_Count_12_mon",
            "Credit_Limit",
            "Total_Revolving_Bal",
            "Avg_Open_To_Buy",
            "Total_Amt_Chng_Q4_Q1",
            "Total_Trans_Amt",
            "Total_Trans_Ct",
            "Total_Ct_Chng_Q4_Q1",
            "Avg_Utilization_Ratio",
        ]

        features = [[data[col] for col in feature_order]]
        pred, prob = predictor.predict(features)
        return {
            "prediction": "Attrited Customer" if pred[0] == 1 else "Existing Customer",
            "churn_probability": float(prob[0][1]),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
