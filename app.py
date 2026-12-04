from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, load_scaler, predict_one

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

app = FastAPI(title="Churn Prediction API")

# Chargés une seule fois, au démarrage
model = load_model(MODEL_PATH)
scaler = load_scaler(SCALER_PATH)


class Features(BaseModel):
    CreditScore: int = Field(..., description="Score de crédit")
    Gender: int = Field(..., ge=0, le=1, description="0 = Female, 1 = Male")
    Age: int = Field(..., description="Âge du client")
    Tenure: int = Field(..., description="Ancienneté (années)")
    Balance: float = Field(..., description="Solde du compte")
    NumOfProducts: int = Field(..., description="Nombre de produits")
    HasCrCard: int = Field(..., ge=0, le=1, description="Carte de crédit (0/1)")
    IsActiveMember: int = Field(..., ge=0, le=1, description="Membre actif (0/1)")
    EstimatedSalary: float = Field(..., description="Salaire estimé")


@app.post("/predict")
def predict_route(features: Features):
    """Prédit si le client va quitter la banque (1) ou non (0)."""
    try:
        result = predict_one(model, scaler, features.model_dump())
        return {"prediction": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")
