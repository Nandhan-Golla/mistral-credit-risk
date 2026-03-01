import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, classification_report
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from model_utils import CreditRiskDataset, TabularRiskNet, get_preprocessor

def train_model():
    print("Loading data...")
    df_train = pd.read_csv('train.csv')
    
    if 'Loan_Status' in df_train.columns:
        df_train['Risk_Flag'] = (df_train['Loan_Status'] == 'N').astype(int)
        y = df_train['Risk_Flag'].values
        df_train = df_train.drop(['Loan_Status', 'Risk_Flag'], axis=1)
    else:
        raise ValueError("Loan_Status column not found in train.csv")
        
    df_train = df_train.drop('Loan_ID', axis=1)
    
    preprocessor, numeric_features, categorical_features = get_preprocessor()
    X_processed = preprocessor.fit_transform(df_train)
    
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
    feature_names = numeric_features + list(cat_feature_names)
    
    input_dim = X_processed.shape[1]
    
    X_tr, X_val, y_tr, y_val = train_test_split(X_processed, y, test_size=0.2, random_state=42, stratify=y)
    
    train_dataset = CreditRiskDataset(X_tr, y_tr)
    val_dataset = CreditRiskDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model = TabularRiskNet(input_dim).to(device)
    
    num_pos = np.sum(y_tr == 1)
    num_neg = np.sum(y_tr == 0)
    pos_weight = torch.tensor([num_neg / (num_pos + 1e-8)], dtype=torch.float32).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
    
    epochs = 100
    best_auc = 0.0
    
    best_val_preds = None
    best_val_targets = None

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
            
        model.eval()
        val_preds = []
        val_targets_list = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                probs = torch.sigmoid(outputs).cpu().numpy()
                val_preds.extend(probs)
                val_targets_list.extend(y_batch.cpu().numpy())
                
        val_preds = np.array(val_preds)
        val_targets_list = np.array(val_targets_list)
        val_auc = roc_auc_score(val_targets_list, val_preds)
        val_acc = accuracy_score(val_targets_list, (val_preds > 0.5).astype(int))
        
        scheduler.step(val_auc)
        
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), 'credit_risk_model.pt')
            best_val_preds = val_preds
            best_val_targets = val_targets_list
            
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss/len(train_loader):.4f} | Val AUC: {val_auc:.4f} | Val Acc: {val_acc:.4f}")
            
    print(f"Training Complete. Best Validation ROC-AUC: {best_auc:.4f}")
    
    joblib.dump(preprocessor, 'preprocessor.pkl')
    # Load best model for explainability
    model.load_state_dict(torch.load('credit_risk_model.pt', map_location=device))
    
    print("Generating Evaluation Metrics & Confusion Matrix...")
    best_val_preds_binary = (best_val_preds > 0.5).astype(int)
    conf_matrix = confusion_matrix(best_val_targets, best_val_preds_binary)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted Label (1: Reject, 0: Approve)')
    plt.ylabel('True Label (1: Reject, 0: Approve)')
    plt.title('Validation Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.close()
    
    report = classification_report(best_val_targets, best_val_preds_binary)
    with open('metrics_report.txt', 'w') as f:
        f.write("Validation Classification Report\n")
        f.write("="*32 + "\n")
        f.write(report)
        f.write(f"\nBest Validation ROC-AUC: {best_auc:.4f}\n")
    print("Saved evaluation metrics.")

    print("Generating SHAP feature importance...")
    model.eval()
    X_tensor = torch.tensor(X_processed, dtype=torch.float32).to(device)
    background = X_tensor[:100]
    
    explainer = shap.DeepExplainer(model, background)
    sample_idx = np.random.choice(X_processed.shape[0], min(200, X_processed.shape[0]), replace=False)
    test_sample = X_tensor[sample_idx]
    
    shap_values = explainer.shap_values(test_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
        
    shap_importance = np.abs(shap_values).mean(axis=0).flatten()
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance Score': shap_importance
    })
    
    importance_df = importance_df.sort_values(by='Importance Score', ascending=False)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance Score', y='Feature', data=importance_df, palette='viridis')
    plt.title('Top Feature Importance (Average across Folds / Samples)')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
    plt.close()
    print("Saved SHAP-based feature importance bar plot as feature_importance.png")

if __name__ == "__main__":
    train_model()
