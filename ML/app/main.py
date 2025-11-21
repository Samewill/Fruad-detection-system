from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
from app.model import load_model
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Fraud Detection API", version="1.0.0")

# Load model data
try:
    model_data = load_model()
    model = model_data['model']
    label_encoders = model_data['label_encoders']
    feature_columns = model_data['feature_columns']
    logger.info("Model and encoders loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None
    label_encoders = {}
    feature_columns = []

class FraudSample(BaseModel):
    Month: str
    WeekOfMonth: int
    DayOfWeek: str
    Make: str
    AccidentArea: str
    DayOfWeekClaimed: str
    MonthClaimed: str
    WeekOfMonthClaimed: int
    Sex: str
    MaritalStatus: str
    Age: int
    Fault: str
    PolicyType: str
    VehicleCategory: str
    VehiclePrice: str
    Deductible: int
    DriverRating: int
    Days_Policy_Accident: str
    Days_Policy_Claim: str
    PastNumberOfClaims: str
    AgeOfVehicle: str
    AgeOfPolicyHolder: str
    PoliceReportFiled: str
    WitnessPresent: str
    AgentType: str
    NumberOfSuppliments: str
    AddressChange_Claim: str
    NumberOfCars: str
    Year: int
    BasePolicy: str

def preprocess_input(input_dict, label_encoders, feature_columns):
    """Convert input data to model-ready format"""
    input_df = pd.DataFrame([input_dict])
    
    # Ensure we have all expected columns in the right order
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0  
    
    # Reorder columns to match training data
    input_df = input_df[feature_columns]
    
    # Apply label encoding to categorical columns
    for column, encoder in label_encoders.items():
        if column in input_df.columns:
            input_df[column] = input_df[column].apply(
                lambda x: encoder.transform([x])[0] if x in encoder.classes_ else 0
            )
    
    return input_df

@app.post("/predict")
async def predict(sample: FraudSample):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to dictionary
        input_dict = sample.dict()
        
        # Preprocess the input
        X = preprocess_input(input_dict, label_encoders, feature_columns)
        
        # Make prediction
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0]
        
        return {
            "FraudFound_P": int(prediction),
            "prediction": "Fraud" if prediction == 1 else "Not Fraud",
            "probability_fraud": float(probability[1]),
            "probability_not_fraud": float(probability[0]),
            "confidence": float(probability[1] if prediction == 1 else probability[0])
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None
    }

@app.get("/")
async def root():
    return {"message": "Fraud Detection API", "version": "1.0.0"}

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    main()