from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

from src.predicting_model import load_model, predict_credit_risk


# Dictionary to store trained model
ml_model = {}


# Application lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Downloading champion model from DagsHub...")

    # Load model only once
    ml_model["model"] = load_model()

    print("Champion model loaded successfully")

    try:
        yield

    finally:

        # Clear model during server shutdown
        ml_model.clear()

        print("Model removed from memory")


# Initialize FastAPI
app = FastAPI(
    title="Meridian Credit Risk Analysis",
    description="Credit risk prediction using XGBoost",
    version="1.0",
    lifespan=lifespan
)


# Mount static files
app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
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


# Welcome page
@app.get("/")
def home():

    return FileResponse("static/welcome.html")


# Prediction dashboard
@app.get("/assessment")
def assessment():

    return FileResponse("static/index.html")


# Health check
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

    # Fetch existing model from memory
    model = ml_model["model"]

    # Generate prediction
    result = predict_credit_risk(model, input_data)

    return result