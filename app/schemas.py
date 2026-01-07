# app/schemas.py
from pydantic import BaseModel
from typing import List
import numpy as np

# Input schema for /predict
class DiabetesInput(BaseModel):
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

    
# Single model prediction result
class SinglePrediction(BaseModel):
    prediction: int          # 0 or 1
    result: str              # "Diabetic" or "Not Diabetic"
    confidence: float        # probability of predicted class

# NEW: Response schema for BOTH models
class DualPredictionResponse(BaseModel):
    random_forest: SinglePrediction
    logistic_regression: SinglePrediction