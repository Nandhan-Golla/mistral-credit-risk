import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

class TabularDataOrchestrator:
    def __init__(self):
        self.numeric_features = [
            'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
            'TotalIncome', 'Loan_to_Income_Ratio', 'EMI_Approx', 
            'Log_ApplicantIncome', 'Log_CoapplicantIncome', 'Log_LoanAmount', 'Log_TotalIncome'
        ]
        self.categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
        
        # Build the transformation engine
        self.preprocessor = ColumnTransformer(transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), self.numeric_features),
            ('cat', Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='missing')), 
                             ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), self.categorical_features)
        ])
        self.is_fitted = False # State tracker to prevent shape shift

    def process_csv(self, csv_path, is_training=True):
        df = pd.read_csv(csv_path)
        
        # Feature Engineering: Classical Financial Ratios
        df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome'].fillna(0)
        df['LoanAmount_Term'] = df['Loan_Amount_Term'].fillna(360)
        df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
        df['Loan_to_Income_Ratio'] = df['LoanAmount'] * 1000 / (df['TotalIncome'] + 1e-5)
        df['EMI_Approx'] = df['LoanAmount'] * 1000 / (df['LoanAmount_Term'] + 1e-5)
        
        # Log Transforms for extreme skewness
        import numpy as np
        for col in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'TotalIncome']:
            df[f'Log_{col}'] = np.log1p(df[col] + 1)
        
        # Extract features (X)
        X_raw = df.drop(columns=['Loan_Status', 'Loan_ID'], errors='ignore')
        
        if is_training:
            X_processed = self.preprocessor.fit_transform(X_raw)
            self.is_fitted = True
        else:
            X_processed = self.preprocessor.transform(X_raw) # Ensures exactly 24 features
            
        x_tensor = torch.tensor(X_processed, dtype=torch.float32)

        # Knowledge Graph Construction (KNN based on Euclidean distance of normalized features)
        from sklearn.neighbors import NearestNeighbors
        k = min(10, len(X_processed)) # Connect to 10 nearest neighbors
        nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(X_processed)
        distances, indices = nbrs.kneighbors(X_processed)
        
        # Build COO graph format for PyTorch Geometric
        sources = []
        targets = []
        edge_weights = []
        for i in range(len(indices)):
            for j in range(1, k): # Skip self-loop (distance 0)
                sources.append(i)
                targets.append(indices[i][j])
                # Convert distance to similarity metric for attention tracking
                sim = 1.0 / (1.0 + distances[i][j])
                edge_weights.append([sim])
                
        edge_index = torch.tensor([sources, targets], dtype=torch.long)
        edge_attr = torch.tensor(edge_weights, dtype=torch.float32)

        # Extract labels (y)
        if 'Loan_Status' in df.columns:
            y_raw = df['Loan_Status'].map({'Y': 1, 'N': 0}).fillna(0).values
            y_tensor = torch.tensor(y_raw, dtype=torch.float32).view(-1, 1)
        else:
            y_tensor = torch.zeros((len(df), 1))
            
        return x_tensor, y_tensor, edge_index, edge_attr

    def process_from_cpp(self, df_from_cpp):
        # Separate features, ignoring target and IDs
        X_raw = df_from_cpp.drop(columns=['Loan_Status', 'Loan_ID'], errors='ignore')
        X_processed = self.preprocessor.fit_transform(X_raw)
        return torch.tensor(X_processed, dtype=torch.float32)