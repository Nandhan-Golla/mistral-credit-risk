import pandas as pd
import numpy as np
import torch
import joblib
from torch.utils.data import DataLoader
from model_utils import CreditRiskDataset, TabularRiskNet

def test_model():
    print("Loading test data...")
    df_test = pd.read_csv('test.csv')
    test_ids = df_test['Loan_ID']
    df_test = df_test.drop('Loan_ID', axis=1)
    
    preprocessor = joblib.load('preprocessor.pkl')
    X_processed = preprocessor.transform(df_test)
    
    input_dim = X_processed.shape[1]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model = TabularRiskNet(input_dim).to(device)
    model.load_state_dict(torch.load('credit_risk_model.pt', map_location=device))
    model.eval()
    
    test_dataset = CreditRiskDataset(X_processed)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    test_probs = []
    with torch.no_grad():
        for X_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            probs = torch.sigmoid(outputs).cpu().numpy().squeeze()
            test_probs.extend(probs if len(probs.shape) > 0 else [probs])
            
    df_out = pd.DataFrame({
        'Loan_ID': test_ids,
        'Risk_Score': test_probs,
        'Loan_Status_Prediction': ['N' if p > 0.5 else 'Y' for p in test_probs]
    })
    
    df_out.to_csv('predictions_test.csv', index=False)
    print("Saved predictions to predictions_test.csv")

if __name__ == "__main__":
    test_model()
