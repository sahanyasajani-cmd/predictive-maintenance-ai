
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import joblib
import pandas as pd
from database.history import initialize_database, save_prediction
# Project paths
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "rul_model_capped_125.joblib"

# Load trained model
saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
features = saved_model["features"]
ANOMALY_MODEL_PATH = ROOT / "models" / "anomaly_model.joblib"

anomaly_saved = joblib.load(ANOMALY_MODEL_PATH)

anomaly_model = anomaly_saved["model"]
anomaly_scaler = anomaly_saved["scaler"]
anomaly_features = anomaly_saved["features"]

# API application
app = FastAPI(
    title="Predictive Maintenance AI",
    description="ML-based Engine Health Monitoring System",
    version="1.0.0"
)
initialize_database()

# Input structure for RUL prediction
class RULRequest(BaseModel):
    cycle: float
    setting_1: float
    setting_2: float
    setting_3: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_17: float
    sensor_20: float
    sensor_21: float

class MaintenanceRiskRequest(RULRequest):
    anomaly_percentage: float
@app.get("/")
def home():
    return {
        "project": "Predictive Maintenance AI",
        "status": "Online",
        "message": "API is running successfully"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.get("/model-info")
def model_info():
    return {
        "model": "HistGradientBoostingRegressor",
        "features": features,
        "feature_count": len(features)
    }



@app.post("/predict-rul")
def predict_rul(request: RULRequest):

    input_data = request.model_dump()

    # Arrange input features in the correct order
    input_df = pd.DataFrame(
        [[input_data[feature] for feature in features]],
        columns=features
    )

    # Predict remaining useful life
    prediction = model.predict(input_df)[0]

    predicted_rul = max(0.0, float(prediction))

    # Save prediction to SQLite database
    history_id = save_prediction(
        prediction_type="RUL",
        predicted_rul=predicted_rul
    )

    return {
        "predicted_RUL_cycles": round(predicted_rul, 2),
        "model": "Capped HistGradientBoostingRegressor",
        "history_id": history_id,
        "status": "Prediction successful"
    }



@app.post("/maintenance-risk")
def predict_maintenance_risk(request: MaintenanceRiskRequest):

    input_data = request.model_dump()

    # Predict Remaining Useful Life
    input_df = pd.DataFrame(
        [[input_data[feature] for feature in features]],
        columns=features
    )

    prediction = model.predict(input_df)[0]
    predicted_rul = max(0.0, float(prediction))

    # Get anomaly percentage
    anomaly_percentage = input_data["anomaly_percentage"]

    # Classify maintenance risk
    if predicted_rul <= 15 or anomaly_percentage >= 10:
        risk = "Critical"
        recommendation = "Immediate inspection recommended."

    elif predicted_rul <= 30 or anomaly_percentage >= 7:
        risk = "High"
        recommendation = "Schedule maintenance soon."

    elif predicted_rul <= 60 or anomaly_percentage >= 5:
        risk = "Medium"
        recommendation = "Increase monitoring frequency."

    else:
        risk = "Low"
        recommendation = "Continue routine monitoring."

    # Explain the risk
    if predicted_rul <= 15:
        explanation = "Very low predicted RUL (15 cycles or less)."
    elif predicted_rul <= 30:
        explanation = "Low predicted RUL (30 cycles or less)."
    elif predicted_rul <= 60:
        explanation = "Moderately low predicted RUL (60 cycles or less)."
    elif anomaly_percentage >= 10:
        explanation = "High sensor anomaly rate (10% or more)."
    elif anomaly_percentage >= 7:
        explanation = "Elevated sensor anomaly rate."
    elif anomaly_percentage >= 5:
        explanation = "Moderate sensor anomaly rate."
    else:
        explanation = "No elevated maintenance risk indicators."

    # Save maintenance assessment to SQLite
    history_id = save_prediction(
        prediction_type="Maintenance Risk",
        predicted_rul=predicted_rul,
        anomaly_percentage=anomaly_percentage,
        maintenance_risk=risk,
        recommendation=recommendation,
        risk_explanation=explanation
    )

    return {
        "predicted_RUL_cycles": round(predicted_rul, 2),
        "anomaly_percentage": round(anomaly_percentage, 2),
        "maintenance_risk": risk,
        "recommendation": recommendation,
        "risk_explanation": explanation,
        "history_id": history_id,
        "status": "Maintenance risk assessment successful"
    }

@app.post("/predict-anomaly")
def predict_anomaly(request: RULRequest):

    input_data = request.model_dump()

    # Extract the 15 sensor features
    input_df = pd.DataFrame(
        [[input_data[feature] for feature in anomaly_features]],
        columns=anomaly_features
    )

    # Scale sensor readings
    scaled_data = anomaly_scaler.transform(input_df)

    # Detect anomalies
    prediction = anomaly_model.predict(scaled_data)[0]

    # Calculate anomaly score
    anomaly_score = -anomaly_model.decision_function(scaled_data)[0]

    if prediction == -1:
        result = "Anomalous"
        message = "Unusual sensor behaviour detected."
    else:
        result = "Normal"
        message = "No unusual sensor behaviour detected."

    # Save result in prediction history        # Save result in prediction history
    history_id = save_prediction(
        prediction_type="Anomaly Detection",
        anomaly_result=result,
        anomaly_score=float(anomaly_score),
        risk_explanation=message
    )
    return {
        "anomaly_result": result,
        "anomaly_score": round(float(anomaly_score), 4),
        "message": message,
        "history_id": history_id,
        "status": "Anomaly detection successful"
    }