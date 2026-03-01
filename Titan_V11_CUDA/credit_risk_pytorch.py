import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import shap
import os
import matplotlib.pyplot as plt
import joblib

class CreditRiskDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1) if y is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]

class TabularRiskNet(nn.Module):
    def __init__(self, input_dim):
        super(TabularRiskNet, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        return self.mlp(x)

def load_and_preprocess_data(train_path, test_path):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    # Target: Predict Risk (Loan_Status == 'N')
    if 'Loan_Status' in df_train.columns:
        df_train['Risk_Flag'] = (df_train['Loan_Status'] == 'N').astype(int)
        y = df_train['Risk_Flag'].values
        df_train = df_train.drop(['Loan_Status', 'Risk_Flag'], axis=1)
    else:
        y = None
        
    train_ids = df_train['Loan_ID']
    test_ids = df_test['Loan_ID']
    
    df_train = df_train.drop('Loan_ID', axis=1)
    df_test = df_test.drop('Loan_ID', axis=1)
    
    numeric_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
        
    X_train_processed = preprocessor.fit_transform(df_train)
    X_test_processed = preprocessor.transform(df_test)
    
    # Get feature names for SHAP
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
    feature_names = numeric_features + list(cat_feature_names)
    
    return X_train_processed, y, X_test_processed, test_ids, feature_names, preprocessor

def train_model(X_train, y_train, input_dim):
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    
    train_dataset = CreditRiskDataset(X_tr, y_tr)
    val_dataset = CreditRiskDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TabularRiskNet(input_dim).to(device)
    
    # Handle class imbalance explicitly
    num_pos = np.sum(y_tr == 1)
    num_neg = np.sum(y_tr == 0)
    pos_weight = torch.tensor([num_neg / (num_pos + 1e-8)], dtype=torch.float32).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # Changed from verbose=True
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
    
    epochs = 100
    best_auc = 0.0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # Validation
        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                probs = torch.sigmoid(outputs).cpu().numpy()
                val_preds.extend(probs)
                val_targets.extend(y_batch.cpu().numpy())
                
        val_preds = np.array(val_preds)
        val_targets = np.array(val_targets)
        val_auc = roc_auc_score(val_targets, val_preds)
        val_acc = accuracy_score(val_targets, (val_preds > 0.5).astype(int))
        
        scheduler.step(val_auc)
        
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), 'credit_risk_model.pt')
            
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss/len(train_loader):.4f} | Val AUC: {val_auc:.4f} | Val Acc: {val_acc:.4f}")
            
    print(f"Training Complete. Best Validation ROC-AUC: {best_auc:.4f}")
    
    model.load_state_dict(torch.load('credit_risk_model.pt'))
    return model, device

def generate_shap_explanations(model, X_train, feature_names, device):
    print("Generating SHAP feature importance...")
    model.eval()
    
    # Convert numpy to tensor
    X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    
    # We take a background sample to compute expected values
    background = X_tensor[:100]
    
    explainer = shap.DeepExplainer(model, background)
    
    # We sample up to 200 instances for shap values to speed up computation
    sample_idx = np.random.choice(X_train.shape[0], min(200, X_train.shape[0]), replace=False)
    test_sample = X_tensor[sample_idx]
    
    shap_values = explainer.shap_values(test_sample)
    
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
        
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_train[sample_idx], feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig("shap_summary.png", dpi=300)
    plt.close()
    print("Saved SHAP summary plot to shap_summary.png")

def main():
    train_path = 'train.csv'
    test_path = 'test.csv'
    
    print("Loading and preprocessing data...")
    X_train, y_train, X_test, test_ids, feature_names, preprocessor = load_and_preprocess_data(train_path, test_path)
    
    input_dim = X_train.shape[1]
    print(f"Processed input dimension: {input_dim}")
    
    print("Training PyTorch Model...")
    model, device = train_model(X_train, y_train, input_dim)
    
    joblib.dump(preprocessor, 'preprocessor.pkl')
    
    generate_shap_explanations(model, X_train, feature_names, device)
    
    print("Running Inference on Test Set...")
    model.eval()
    test_dataset = CreditRiskDataset(X_test)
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
    main()
