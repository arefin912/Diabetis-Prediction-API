# app/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import DiabetesInput, DualPredictionResponse, SinglePrediction
import joblib
import numpy as np

# Load the model once at startup
model_rf = joblib.load("model/diabetes_model_rf.joblib")
model_lr = joblib.load("model/diabetes_model_lr.joblib")


# Diabetes class names for readability
class_names = ['Not_Diabetic', 'Diabetic']


# Create FastAPI app
app = FastAPI(
    title="Diabetes Predictor API",
    description="API for predicting diabetes using FastAPI",
    version="1.0"
)

# Enable CORS so the frontend can access this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "OK"}

@app.get("/info")
def model_info():
    return {
        "models_available": ["Random Forest", "Logistic Regression"],
        "classes": class_names
    }


@app.post("/predict", response_model=DualPredictionResponse)
def predict_diabetes(data: DiabetesInput):
    # Convert input to 2D array for sklearn
    features = np.array([[data.Pregnancies, data.Glucose, data.BloodPressure,
                         data.SkinThickness, data.Insulin, data.BMI,
                         data.DiabetesPedigreeFunction, data.Age]])

    # Random Forest Prediction
    pred_rf = int(model_rf.predict(features)[0])
    prob_rf = model_rf.predict_proba(features)[0]
    confidence_rf = float(np.max(prob_rf))
    result_rf = class_names[pred_rf]

    # Logistic Regression Prediction
    pred_lr = int(model_lr.predict(features)[0])
    prob_lr = model_lr.predict_proba(features)[0]
    confidence_lr = float(np.max(prob_lr))
    result_lr = class_names[pred_lr]

    return DualPredictionResponse(
        random_forest=SinglePrediction(
            prediction=pred_rf,
            result=result_rf,
            confidence=round(confidence_rf, 4)
        ),
        logistic_regression=SinglePrediction(
            prediction=pred_lr,
            result=result_lr,
            confidence=round(confidence_lr, 4)
        )
    )