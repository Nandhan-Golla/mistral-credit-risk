import os
import joblib
import pandas as pd
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))
from models.model_utils import TabularRiskNet

app = FastAPI(title="Titan Risk Engine API", version="11.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For production, restrict this to frontend domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to hold models
PREPROCESSOR = None
MODEL = None
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SingleTransactionInput(BaseModel):
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float
    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str
    Property_Area: str

@app.on_event("startup")
async def load_models():
    global PREPROCESSOR, MODEL
    base_dir = os.path.dirname(__file__)
    
    preprocessor_path = os.path.join(base_dir, 'models', 'preprocessor.pkl')
    model_path = os.path.join(base_dir, 'models', 'credit_risk_model.pt')
    
    # Load Scikit-Learn Preprocessor
    print(f"Loading preprocessor from {preprocessor_path}...")
    PREPROCESSOR = joblib.load(preprocessor_path)
    
    # Initialize TabularRiskNet dynamically
    # To find input_dim, we can mock a row
    mock_df = pd.DataFrame([{
        'ApplicantIncome': 0, 'CoapplicantIncome': 0, 'LoanAmount': 0, 
        'Loan_Amount_Term': 0, 'Credit_History': 1.0, 'Gender': 'Male', 
        'Married': 'No', 'Dependents': '0', 'Education': 'Graduate', 
        'Self_Employed': 'No', 'Property_Area': 'Urban'
    }])
    x_mock = PREPROCESSOR.transform(mock_df)
    input_dim = x_mock.shape[1]
    
    # Load PyTorch Weights
    print(f"Loading PyTorch Titan Model (input_dim: {input_dim}) into {DEVICE}...")
    MODEL = TabularRiskNet(input_dim).to(DEVICE)
    MODEL.load_state_dict(torch.load(model_path, map_location=DEVICE))
    MODEL.eval()
    print("Models loaded successfully.")

def process_and_predict(df: pd.DataFrame) -> List[dict]:
    # Ensure no Loan_ID is passed to the preprocessor
    loan_ids = []
    if 'Loan_ID' in df.columns:
        loan_ids = df['Loan_ID'].tolist()
        df_for_model = df.drop(columns=['Loan_ID'])
    else:
        loan_ids = [f"TXN_{i}" for i in range(len(df))]
        df_for_model = df.copy()

    try:
        x_processed = PREPROCESSOR.transform(df_for_model)
    except Exception as e:
        raise ValueError(f"Preprocessing failed. Ensure all columns exactly match training data. Error: {str(e)}")
        
    x_tensor = torch.tensor(x_processed, dtype=torch.float32).to(DEVICE)
    
    with torch.no_grad():
        outputs = MODEL(x_tensor)
        probs = torch.sigmoid(outputs).cpu().numpy().squeeze()
        
    if len(df) == 1:
        probs = [float(probs)]
    else:
        probs = probs.tolist()
        
    results = []
    for lid, p in zip(loan_ids, probs):
        results.append({
            "loan_id": str(lid),
            "risk_score": p,
            "prediction": "Reject (High Risk)" if p > 0.5 else "Approve (Low Risk)",
            "risk_level": "Critical" if p > 0.8 else ("Moderate" if p > 0.5 else ("Low" if p > 0.2 else "Safe"))
        })
        
    return results

@app.post("/predict/single")
async def predict_single(transaction: SingleTransactionInput):
    df = pd.DataFrame([transaction.dict()])
    try:
        result = process_and_predict(df)
        return {"status": "success", "data": result[0]}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        return {"status": "error", "message": "Only CSV files are supported."}
    
    try:
        df = pd.read_csv(file.file)
        results = process_and_predict(df)
        
        # Calculate summary statistics
        total = len(results)
        approved = sum(1 for r in results if r['risk_score'] <= 0.5)
        rejected = total - approved
        
        return {
            "status": "success", 
            "summary": {
                "total_processed": total,
                "total_approved": approved,
                "total_rejected": rejected,
                "approval_rate": round(approved / total * 100, 2) if total > 0 else 0
            },
            "data": results
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "Titan Risk Engine API is running."}
