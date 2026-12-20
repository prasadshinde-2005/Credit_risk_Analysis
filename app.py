from fastapi import FastAPI
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

from src.Predicting_model import load_model, predict_credit_risk


# Store trained model
ml_model = {}


# Load model during application startup
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading champion model...")

    ml_model["model"] = load_model()

    print("Model loaded successfully")

    yield

    ml_model.clear()


# Initialize FastAPI
app = FastAPI(
    title="Credit Risk Analysis API",
    description="Credit default risk prediction using XGBoost",
    version="1.0",
    lifespan=lifespan
)


# Input validation
class CustomerData(BaseModel):

    person_age: int = Field(ge=18, le=100)
    person_income: float = Field(gt=0)
    person_home_ownership: str
    person_emp_length: float = Field(ge=0, lt=100)
    loan_intent: str
    loan_grade: str
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float = Field(ge=0)
    loan_percent_income: float = Field(ge=0)
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int = Field(ge=0)


# Home endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to Credit Risk Analysis System"
    }


# Health check endpoint
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": "model" in ml_model
    }


# Prediction endpoint
@app.post("/predict")
def predict(customer: CustomerData):

    # Convert input into dictionary
    input_data = customer.model_dump()

    # Get trained model
    model = ml_model["model"]

    # Make prediction
    result = predict_credit_risk(model, input_data)

    return result